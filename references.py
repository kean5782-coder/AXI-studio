# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Локальные эталонные снимки и их привязки к компонентам платы."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import math
from pathlib import PureWindowsPath
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image

from cad import IDENTITY, compose, inverse, xy
from imaging import auto_register, capture_detail
from inspection import encode_image, load_image, reference_image
from order_inspection import IMAGE_TYPES
from series_training import capture_name


def frame_key(name):
    name = PureWindowsPath(name).name.strip().lstrip('!')
    p = PureWindowsPath(name)
    return (p.stem if p.suffix.lower() in IMAGE_TYPES | {'.webp'} else name).casefold()


def photo_index(files):
    by_name = defaultdict(list)
    for name, path in files:
        by_name[frame_key(name)].append((name, path))
    return by_name


def read_photo(key, by_name, levels=None):
    matches = by_name.get(key, ())
    if len(matches) != 1:
        return dict(name=key, error='Нет снимка' if not matches else 'Несколько одноимённых снимков')
    name, path = matches[0]
    try:
        image, measured = load_image(path)
        if levels and measured['kind'] == levels['kind'] == 'high' and measured != levels:
            image, measured = load_image(path, levels)
        return dict(name=PureWindowsPath(name).name, image=encode_image(image), size=list(image.size), levels=measured)
    except (OSError, ValueError, Image.DecompressionBombError, SyntaxError):
        return dict(name=key, error='Не удалось прочитать снимок')


def load_references(files):
    by_name = photo_index(files)
    return {key: dict(read_photo(key, by_name), positions=[]) for key in by_name}


def sharpness_profile(frame):
    return bool(frame.get('auto_capture')) and frame['name'].startswith(capture_name(frame)+' (резкость ')


def prepare_replacement(reference_set, frames, files):
    by_name = photo_index(files)
    originals = reference_set.get('photos', {})
    levels = {key: p.get('levels') for key, p in originals.items()}
    keys = {}
    for i, frame in enumerate(frames):
        source = capture_name(frame)
        # A separate sharpness profile was trained on its own independent sample.
        if sharpness_profile(frame):
            continue
        key = frame.get('reference_key') or frame_key(frame['name'])
        if key not in by_name and not frame.get('reference_key'):
            key = frame_key(source)
        keys[i] = key
        levels[key] = frame['levels']
    loaded = {key: read_photo(key, by_name, old_levels) for key, old_levels in levels.items()}
    errors = [f"{key} — {loaded[key]['error']}" for key in dict.fromkeys(keys.values()) if 'error' in loaded[key]]
    if errors:
        raise ValueError('Не удалось заменить совмещённые кадры. Прежняя плата сохранена.\n'+'\n'.join(errors))
    if not any('image' in photo for photo in loaded.values()):
        raise ValueError('В источнике нет читаемых снимков с именами кадров программы.')
    replacements = {}
    for i, key in keys.items():
        photo = loaded[key]
        frame = frames[i]
        if frame['image'] == photo['image']:
            registration = IDENTITY
        else:
            old, new = (reference_image(p, original=True) for p in (frame, photo))
            try:
                registration = IDENTITY if old == new else auto_register(old, new)[0]
            except ValueError:
                registration = None
        replacements[i] = (photo, registration)
    photos = {k: dict(loaded[k], positions=p['positions']) for k,p in originals.items()}
    return photos, replacements


def replace_frame(frame, photo, registration, origin):
    matrix = compose(registration, frame['matrix'])
    replacement = dict(frame, image=photo['image'], size=photo['size'], levels=photo['levels'], matrix=matrix,
                       anchors=[(p, xy(registration, q)) for p,q in frame['anchors']], reference_board=origin)
    if frame.get('examples') and tuple(registration) != IDENTITY:
        backwards = inverse(registration)
        replacement['examples'] = [dict(e, registration=compose(e['registration'], backwards))
                                   for e in frame['examples']]
    if frame.get('auto_capture'):
        replacement['auto_capture'] = dict(frame['auto_capture'], detail=capture_detail(reference_image(photo, original=True)))
    return replacement


def crop_box(size, bounds):
    w, h = size
    l, t, r, b = bounds or (0, 0, 1, 1)
    return math.floor(l*w), math.floor(t*h), math.ceil(r*w), math.ceil(b*h)


def map_underlay(view, board, photos, cache, selected, prefix='', hidden_prefix=''):
    canvas = Image.new('RGB', (view.winfo_width(), view.winfo_height()), view.cget('bg'))
    overlays = []
    for key, photo in photos.items():
        if 'image' not in photo:
            continue
        for p in photo['positions']:
            ref = p['ref']
            if hidden_prefix and ref.startswith(hidden_prefix) or not ref.startswith(prefix):
                continue
            ref = ref[len(prefix):]
            if ref in board.parts:
                overlays.append((ref == selected, ref, key, photo, p))
    for _, ref, key, photo, pos in sorted(overlays, key=lambda row: row[0]):
        x, y = view.screen(board.center(ref))
        pins = board.parts[ref]['pins']
        span = 5.
        if pins:
            bounds = [board.pads[k].bounds for k in pins]
            span = max(max(b[2] for b in bounds)-min(b[0] for b in bounds),
                       max(b[3] for b in bounds)-min(b[1] for b in bounds), .5) * 1.2
        size = max(3, span * view.scale)
        if not (-size <= x <= canvas.width+size and -size <= y <= canvas.height+size):
            continue
        crop = crop_box(photo['size'], pos['bounds'])
        if (key, crop) not in cache:
            raw = reference_image(photo, original=True)
            for item in photo['positions']:
                rect = crop_box(photo['size'], item['bounds'])
                thumb = raw.crop(rect)
                thumb.thumbnail((192,192))
                cache[key, rect] = thumb
        thumb = cache[key, crop]
        # Sample only visible pixels, even at the maximum CAD zoom.
        scale = max(thumb.size) / size
        c, s = view.cos*scale, view.sin*scale
        radius = size * .72 + 1
        left, top = max(0, math.floor(x-radius)), max(0, math.floor(y-radius))
        right, bottom = min(canvas.width, math.ceil(x+radius)), min(canvas.height, math.ceil(y+radius))
        if left >= right or top >= bottom:
            continue
        dx, dy = left-x, top-y
        transform = (c, -s, thumb.width/2+c*dx-s*dy, s, c, thumb.height/2+s*dx+c*dy)
        tile = thumb.convert('LA').transform((right-left, bottom-top), Image.Transform.AFFINE,
                                             transform, Image.Resampling.BILINEAR)
        canvas.paste(tile.getchannel('L'), (left, top), tile.getchannel('A').point(lambda a: a//2))
    return canvas


def waiting(parent, title, action):
    """Keep Tk painting during image loading and PNG encoding."""
    dialog = tk.Toplevel(parent)
    dialog.title('Эталоны')
    dialog.transient(parent)
    ttk.Label(dialog, text=title, padding=18).pack()
    dialog.protocol('WM_DELETE_WINDOW', lambda: None)
    dialog.grab_set()
    # Release closed Tk dialogs on the UI thread before starting the worker.
    gc.collect()
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(action)
        def poll():
            if work.done():
                dialog.destroy()
            else:
                dialog.after(75, poll)
        dialog.after(1, poll)
        parent.wait_window(dialog)
        return work.result()


class ReferenceEditor(simpledialog.Dialog):
    def __init__(self, parent, reference_set, parts, selected):
        self.photos = reference_set['photos']
        self.positions = {key: list(photo['positions']) for key, photo in self.photos.items()}
        self.parts, self.selected = parts, selected
        super().__init__(parent, 'Привязки эталонов · ' + reference_set['source'])

    def body(self, parent):
        ttk.Label(parent, text='Эталонный кадр').pack(anchor='w')
        self.frame_box = ttk.Combobox(parent, state='readonly', values=list(self.photos), width=48)
        self.frame_box.pack(fill='x')
        initial = next((k for k, rows in self.positions.items()
                        if self.selected and any(p['ref'] == self.selected for p in rows)), next(iter(self.photos)))
        self.frame_box.set(initial)
        self.frame_box.bind('<<ComboboxSelected>>', lambda _: self.refresh())
        self.hint = ttk.Label(parent, wraplength=460)
        self.hint.pack(anchor='w')
        self.rows = tk.Listbox(parent, width=58, height=10, exportselection=False)
        self.rows.pack(fill='both', expand=True)
        ttk.Label(parent, text='Позиция на карте PnP').pack(anchor='w')
        self.ref = ttk.Combobox(parent, values=sorted(self.parts))
        self.ref.pack(fill='x')
        self.ref.set(self.selected)
        actions = ttk.Frame(parent)
        actions.pack(fill='x', pady=4)
        for label, mode in [('Добавить позицию','add'), ('Заменить выбранную','replace'), ('Убрать выбранную','remove')]:
            ttk.Button(actions, text=label, command=lambda m=mode: self.edit(m)).pack(side='left')
        self.refresh()
        return self.frame_box

    def refresh(self):
        key = self.frame_box.get()
        self.hint.configure(text=self.photos[key].get('error', self.photos[key]['name']))
        self.rows.delete(0, 'end')
        for p in self.positions[key]:
            self.rows.insert('end', p['refdes']+'   →   '+(p['ref'] or 'Выберите позицию PnP'))

    def edit(self, mode):
        rows = self.positions[self.frame_box.get()]
        selected = self.rows.curselection()
        if mode != 'add' and not selected:
            return
        if mode == 'remove':
            rows.pop(selected[0])
        else:
            ref = self.ref.get().strip()
            if ref not in self.parts:
                messagebox.showinfo('Позиция', 'Укажите позицию из PnP.', parent=self)
                return
            if any(p['ref'] == ref for i, p in enumerate(rows) if mode == 'add' or i != selected[0]):
                messagebox.showinfo('Позиция', 'Эта позиция уже привязана к кадру.', parent=self)
                return
            if mode == 'add':
                rows.append(dict(refdes=self.parts[ref].get('ref', ref), ref=ref, bounds=None))
            else:
                rows[selected[0]] = dict(rows[selected[0]], ref=ref, refdes=self.parts[ref].get('ref', ref))
        self.refresh()

    def apply(self):
        self.result = self.positions
