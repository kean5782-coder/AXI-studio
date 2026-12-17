# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Рабочее поле карты, диалог колонок и ручная регистрация изображений."""

import math
import re
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageDraw, ImageTk
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, box

from cad import (BOTH, BOTTOM_PIN, FIELDS, IDENTITY, PNP_SIDES, SEPARATORS, SIDES, UNITS, compose, initial_columns, inverse,
                 parse_pnp, photo_interior, polygons, similarity, split_rows, xy)
from imaging import NEUTRAL, TONE_LIMITS, adjust_photo, checked_tone
from contacts import METRICS, TITLES, paste_setting
from gerber_view import MaskOutlines

BG = "#111b24"
PAD = "#e8bc72"
PNP = "#5edcb7"
BOUND = "#78b9ee"
BOTTOM_PAD = "#d2a2ed"
BOTTOM_BOUND = "#b88de3"
SELECT = "#ff914e"
MUTED = "#a7b7c4"
SKIPPED_COLOR = "#777777"


class SortableTable(ttk.Treeview):
    def __init__(self, parent, **options):
        super().__init__(parent, **options)
        self.sort_column = None
        self.descending = False
        for column in self['columns']:
            self.heading(column, command=lambda key=column: self.sort_by(key))

    def sort_by(self, column):
        if self.sort_column is not None:
            self.heading(self.sort_column, text=self.column_title)
        self.descending = self.sort_column == column and not self.descending
        self.sort_column = column
        self.column_title = self.heading(column, 'text')
        arrow = '▼' if self.descending else '▲'
        self.heading(column, text=f'{self.column_title} {arrow}')
        self.refresh_sort()
        selected = self.selection()
        if selected:
            self.see(selected[0])

    def refresh_sort(self):
        if self.sort_column is None:
            return
        values, missing = [], []
        for iid in self.get_children():
            value = self.set(iid, self.sort_column).strip()
            if value in ('', '—'):
                missing.append(iid)
                continue
            try:
                key = (0, float(value.removesuffix('%').strip().replace(',', '.')))
            except ValueError:
                key = (1, [int(p) if p.isdecimal() else p for p in re.split(r'(\d+)', value.casefold())])
            values.append((key, iid))
        values.sort(key=lambda pair: pair[0], reverse=self.descending)
        self.set_children('', *(iid for _, iid in values), *missing)


def measurement_tile(photo, bounds=None, paths=(), *, cavities=(), differences=()):
    """Crop the actual measurement, keeping all overlays in sample pixel coordinates."""
    if not bounds:
        return photo
    x, y, right, bottom = bounds
    if right <= x or bottom <= y:
        return photo
    margin = max(16, max(right-x, bottom-y)//2)
    l, t = max(0, x-margin), max(0, y-margin)
    r, b = min(photo.width, right+margin), min(photo.height, bottom+margin)
    if r <= l or b <= t:
        return photo
    tile = photo.crop((l,t,r,b)).convert('RGB')
    draw = ImageDraw.Draw(tile)
    draw.rectangle((x-l,y-t,right-l,bottom-t), outline='#ff984f')
    for outlines, color in ((paths, '#29ebd7'), (cavities, '#ff72b7'), (differences, '#ff6253')):
        for path in outlines:
            if len(path) > 1:
                draw.line([(px-l,py-t) for px,py in [*path,path[0]]], fill=color)
            elif path:
                draw.point((path[0][0]-l,path[0][1]-t), fill=color)
    return tile


def show_live_photo(canvas, photo):
    w, h = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
    scale = min(w/photo.width, h/photo.height)
    tile = photo.resize((max(1,round(photo.width*scale)), max(1,round(photo.height*scale))), Image.Resampling.BILINEAR)
    image = ImageTk.PhotoImage(tile, master=canvas)
    canvas.delete('all')
    canvas.create_image(w/2, h/2, image=image)
    return image


def metric_text(row):
    title = f"{row['ref']} · площадка {row['index']} · {row['status']}"
    if row.get('reasons'):
        title += " — " + ', '.join(row['reasons'])
    if row.get('paste_fit_error'):
        level, method = paste_setting(row['rule'])
        label = 'порогу границы припоя' if method == 'edge' else 'порогу'
        title += f"\n{row['paste_fit_error']} Замер по текущему {label} {level}."
    details = [f"{TITLES[k]} {row[k]:.1f}%" for k in METRICS if row.get(k) is not None
               and (k != 'roundness' or row['rule']['bga'])]
    if row.get('connected'):
        details.append("Связь с "+', '.join(row['connected']))
    if row.get('void_level') is not None and 'void_contrast' in row['rule']:
        details.append(f"Порог пустот по образцам {row['void_level']:.1f}")
    if row.get('void_count') is not None:
        details.append(f"Число пустот {row['void_count']}")
    if row.get('roi_difference') is not None:
        details.append(f"Средняя разница яркости {row['roi_difference']:.1f}")
    if row.get('example_name'):
        details.append(f"Лучший образец «{row['example_name']}» из {row['example_count']}")
    if row.get('example_total', 0) > row.get('example_count', 0):
        details.append(f"Доступно сравнений {row['example_count']} из {row['example_total']}")
    if row.get('example_stale'):
        details.append(f"Повторно обучите контуры после правки · {row['example_stale']}")
    if row['area'] is not None and row['ref_area'] is not None:
        details.append(f"Тёмная площадь {row['ref_area']:.1f} → {row['area']:.1f}%")
        details.append(f"Яркость {row['ref_gray']:.1f} → {row['gray']:.1f}")
    return title + ('\n'+' · '.join(details) if details else '')


def draw_measurement(view, row, *, show_observed=True):
    for kind, color in [('observed', '#26efe9'), ('cavities', '#ff72b7'), ('differences', '#ff6253')]:
        if kind == 'observed' and not show_observed:
            continue
        for path in row.get(kind, ()):
            pts = [view.screen(p) for p in path]
            if len(pts) > 1:
                view.create_line(*pts, pts[0], fill=color, width=2)
            elif pts:
                x, y = pts[0]
                view.create_oval(x-2, y-2, x+2, y+2, outline=color, width=2)


def button(parent, label, command):
    return ttk.Button(parent, text=label, command=command)


def group(parent, text):
    frame = ttk.LabelFrame(parent, text=text, padding=(8, 5))
    frame.pack(fill='x', padx=8, pady=3)
    return frame


def buttons(parent, items):
    for c, (label, command) in enumerate(items):
        button(parent, label, command).grid(row=0, column=c, sticky='ew', padx=2, pady=2)
        parent.columnconfigure(c, weight=1)


class Viewport(tk.Canvas):
    def __init__(self, parent, draw, up=False, **kwargs):
        super().__init__(parent, bg=BG, highlightthickness=0, width=200, height=180,
                         takefocus=True, **kwargs)
        self.draw = draw
        self.sign = -1 if up else 1
        self.scale = 1
        self.ox = self.oy = 0
        self.angle, self.cos, self.sin = 0., 1., 0.
        self.pending = None
        self.fit_bounds = None
        self.image_tk = None
        self.live_pan = False
        self.crosshair = None
        self.pointer = None
        self.bind('<Configure>', lambda e: self.resize())
        self.bind('<MouseWheel>', self.wheel)
        for n in (2, 3):
            self.bind(f'<ButtonPress-{n}>', self.pan_start)
            self.bind(f'<B{n}-Motion>', self.pan)
            self.bind(f'<ButtonRelease-{n}>', lambda e: self.refresh())

    def refresh(self):
        if not self.pending:
            self.pending = self.after_idle(self.paint)

    def paint(self):
        self.pending = None
        self.delete('all')
        self.draw(self)
        self.draw_crosshair()

    def track_pointer(self, event):
        self.pointer = (event.x, event.y) if event.type != tk.EventType.Leave else None
        self.draw_crosshair()

    def draw_crosshair(self):
        self.delete('crosshair')
        if self.crosshair is None or not self.crosshair.get() or self.pointer is None:
            return
        x, y = self.pointer
        w, h = self.winfo_width(), self.winfo_height()
        lines = [(0, y, w, y), (x, 0, x, h)]
        for offset in range(-100, 101, 10):
            tick = 6 if offset % 50 == 0 else 3
            lines.extend([(x+offset, y-tick, x+offset, y+tick), (x-tick, y+offset, x+tick, y+offset)])
        for color, width in (('#24313b', 3), ('#ffdf65', 1)):
            for line in lines:
                self.create_line(*line, fill=color, width=width, tags='crosshair')

    def world(self, x, y):
        u,v = (x-self.ox)/self.scale, (y-self.oy)/(self.sign*self.scale)
        return self.cos*u+self.sin*v, -self.sin*u+self.cos*v

    def screen(self, point):
        x, y = point
        return (self.ox+(self.cos*x-self.sin*y)*self.scale,
                self.oy+self.sign*(self.sin*x+self.cos*y)*self.scale)

    def rotate_view(self, angle):
        w,h = self.winfo_width()/2, self.winfo_height()/2
        center = self.world(w,h)
        self.angle = angle % 360
        self.cos, self.sin = math.cos(math.radians(self.angle)), math.sin(math.radians(self.angle))
        x,y = self.screen(center)
        self.ox += w-x
        self.oy += h-y
        self.resize()

    def selection_box(self, x0, y0, x1, y1):
        if not self.angle:
            return box(*self.world(x0,y0), *self.world(x1,y1))
        return Polygon([self.world(x0,y0),self.world(x1,y0),self.world(x1,y1),self.world(x0,y1)])

    def visible(self):
        return self.selection_box(0, 0, self.winfo_width(), self.winfo_height())

    def fit(self, bounds):
        self.fit_bounds = bounds
        self.resize()

    def resize(self):
        w, h = self.winfo_width(), self.winfo_height()
        if self.fit_bounds is not None and min(w, h) > 44:
            x0, y0, x1, y1 = self.fit_bounds
            dx,dy = x1-x0,y1-y0
            self.scale = min((w-44)/max(.1,abs(self.cos)*dx+abs(self.sin)*dy),
                             (h-44)/max(.1,abs(self.sin)*dx+abs(self.cos)*dy))
            self.ox = (w-self.scale*(self.cos*(x0+x1)-self.sin*(y0+y1)))/2
            self.oy = (h-self.sign*self.scale*(self.sin*(x0+x1)+self.cos*(y0+y1)))/2
        self.refresh()

    def wheel(self, e):
        self.focus_set()
        self.fit_bounds = None
        x, y = self.world(e.x, e.y)
        self.scale = min(2e5, max(.005, self.scale * (1.30 if e.delta > 0 else 1/1.30)))
        sx,sy = self.screen((x,y))
        self.ox += e.x-sx
        self.oy += e.y-sy
        self.refresh()

    def pan_start(self, e):
        self.drag_at = e.x, e.y

    def pan(self, e):
        self.fit_bounds = None
        dx, dy = e.x-self.drag_at[0], e.y-self.drag_at[1]
        self.ox += dx
        self.oy += dy
        self.move('all', dx, dy)
        if self.crosshair is not None:
            self.track_pointer(e)
        self.drag_at = e.x, e.y
        if self.live_pan and self.pending is None:
            self.pending = self.after(16, self.paint)

    def raster(self, image, resample=Image.Resampling.BILINEAR, *, image_matrix=IDENTITY):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 2 or h < 2:
            return
        z = 1/self.scale
        a, b, d, e, x, y = compose(image_matrix, (z, 0, 0, z, -self.ox*z, -self.oy*z))
        tile = image.transform((w, h), Image.Transform.AFFINE, (a, b, x, d, e, y),
                               resample=resample, fillcolor=20)
        self.image_tk = ImageTk.PhotoImage(tile, master=self)
        self.create_image(0, 0, anchor='nw', image=self.image_tk)

    def outline(self, geom, color, matrix=IDENTITY, width=1, dash=(), tags=()):
        for poly in polygons(geom):
            for ring in [poly.exterior, *poly.interiors]:
                coords = [self.screen(xy(matrix, pt)) for pt in ring.coords]
                self.create_line(*coords, fill=color, width=width, dash=dash, tags=tags)

    def mark(self, point, number):
        x, y = self.screen(point)
        self.create_oval(x-5, y-5, x+5, y+5, outline='#ffe34a', width=2)
        self.create_text(x+7, y-6, anchor='sw', text=str(number), fill='#ffe34a',
                         font=('Segoe UI', 11, 'bold'))


def crosshair_switch(parent, views):
    enabled = tk.BooleanVar(parent, False)
    def toggle():
        for view in views:
            view.draw_crosshair()
    for view in views:
        view.crosshair = enabled
        for event in ('<Motion>', '<Leave>'):
            view.bind(event, view.track_pointer, add='+')
    return ttk.Checkbutton(parent, text='Перекрестие', variable=enabled, command=toggle)


def pad_closeup(geom):
    left, top, right, bottom = geom.bounds
    margin = max(10, right-left, bottom-top)
    return left-margin, top-margin, right+margin, bottom+margin


class ReferenceDialog(tk.Toplevel):
    def __init__(self, parent, frame, reference, sample, sample_name, sample_matrix, *, pad=None, label=''):
        super().__init__(parent)
        self.transient(parent.winfo_toplevel())
        self.title('Сравнение с эталоном' + (f' · {label}' if label else ''))
        self.geometry(f'{min(1200,self.winfo_screenwidth()-60)}x{min(720,self.winfo_screenheight()-90)}')
        aligned = sample is not None and sample_matrix is not None
        to_reference = compose(frame['matrix'], inverse(sample_matrix)) if aligned else IDENTITY
        images = [(f'Эталон программы · {frame["name"]}', reference, to_reference)]
        if sample is not None:
            images.append((f'Проверяемый снимок · {sample_name}', sample, IDENTITY))
        self.views = []
        self.rowconfigure(0, weight=1)
        for i, (title, photo, matrix) in enumerate(images):
            self.columnconfigure(i, weight=1, uniform='photos')
            pane = ttk.LabelFrame(self, text=title)
            pane.grid(row=0, column=i, sticky='nsew', padx=3, pady=3)
            view = Viewport(pane, lambda v, img=photo, m=matrix: v.raster(img, image_matrix=m))
            view.pack(fill='both', expand=True)
            self.views.append(view)
        def fit(full=False):
            for view, (_, photo, _) in zip(self.views, images):
                bounds = (0, 0, *(sample.size if aligned else photo.size))
                view.fit(pad_closeup(pad) if aligned and pad is not None and not full else bounds)

        bar = ttk.Frame(self, padding=4)
        bar.grid(row=1, column=0, columnspan=len(images), sticky='ew')
        if aligned:
            for view, peer in zip(self.views, reversed(self.views)):
                def sync(event, peer=peer):
                    src = event.widget
                    peer.fit_bounds = None
                    peer.scale, peer.ox, peer.oy = src.scale, src.ox, src.oy
                    peer.refresh()
                for event in ('<MouseWheel>', '<B2-Motion>', '<B3-Motion>'):
                    view.bind(event, sync, add='+')
        elif sample is not None:
            ttk.Label(bar, text='Кадры не совмещены').pack(side='left', padx=4)
        if pad is not None and aligned:
            button(bar, 'К площадке', fit).pack(side='left')
        button(bar, 'Весь кадр', lambda: fit(full=True)).pack(side='left')
        button(bar, 'Закрыть', self.destroy).pack(side='right')
        self.bind('<Escape>', lambda _: self.destroy())
        fit()
        self.grab_set()


class ToneDialog(tk.Toplevel):
    def __init__(self, parent, source, comparison, tone, *, sample=False, registration=None, common=None, fit=None):
        super().__init__(parent)
        self.transient(parent)
        self.title('Параметры проверочного снимка' if sample else 'Параметры эталона')
        self.geometry(f'{min(940,self.winfo_screenwidth()-70)}x{min(620,self.winfo_screenheight()-90)}')
        self.result = None
        self.common, self.fit = common, fit
        self.left = comparison.copy()
        self.left.thumbnail((850,700), Image.Resampling.LANCZOS)
        if registration is not None:
            a,b,d,e,dx,dy = registration
            sx,sy = comparison.width/self.left.width, comparison.height/self.left.height
            self.source = source.transform(self.left.size, Image.Transform.AFFINE,
                                           (a*sx,b*sy,dx,d*sx,e*sy,dy), Image.Resampling.BILINEAR)
        else:
            self.source = source.copy()
            self.source.thumbnail((850,700), Image.Resampling.LANCZOS)
        self.right = self.source
        panes = ttk.Frame(self)
        panes.pack(fill='both', expand=True)
        for i, label in enumerate(('Эталон' if sample else 'Исходный эталон', 'Предпросмотр')):
            pane = ttk.LabelFrame(panes, text=label)
            pane.grid(row=0,column=i,sticky='nsew',padx=4)
            panes.columnconfigure(i, weight=1, uniform='pictures')
            view = Viewport(pane, lambda v, i=i: v.raster(self.right if i else self.left))
            view.pack(fill='both', expand=True)
            view.fit((0,0,*(self.source if i else self.left).size))
            if i:
                self.preview = view
        panes.rowconfigure(0,weight=1)
        controls = ttk.Frame(self, padding=(10,6))
        controls.pack(fill='x')
        controls.columnconfigure(1, weight=1)
        self.vars, self.labels = {}, {}
        for i,(key,title) in enumerate((('brightness','Яркость'),('contrast','Контраст'),('gamma','Гамма'))):
            self.vars[key] = tk.DoubleVar(self, tone[key])
            ttk.Label(controls,text=title).grid(row=i,column=0,sticky='w')
            lo,hi = TONE_LIMITS[key]
            ttk.Scale(controls, from_=lo,to=hi,variable=self.vars[key],
                      command=self.refresh_preview).grid(row=i,column=1,sticky='ew',padx=8)
            self.labels[key] = ttk.Label(controls,width=7)
            self.labels[key].grid(row=i,column=2,sticky='e')
        self.denoise = tk.BooleanVar(self,tone['denoise'])
        ttk.Checkbutton(controls, text='Шумоподавление 3×3', variable=self.denoise,
                        command=self.refresh_preview).grid(row=3,column=0,columnspan=2,sticky='w')
        self.note = ttk.Label(self,padding=(12,2),wraplength=700)
        self.note.configure(text=('Настройки применяются к этому проверочному снимку.'
                                 if sample else 'Эти настройки сохраняются в рецепте и применяются к эталону и следующим платам.'))
        self.note.pack(fill='x')
        bar = ttk.Frame(self,padding=6)
        bar.pack(fill='x')
        button(bar,'Сбросить',lambda:self.set_tone(NEUTRAL)).pack(side='left',padx=2)
        if sample:
            auto = button(bar,'Подобрать по эталону',self.auto)
            auto.pack(side='left',padx=2)
            if not fit:
                auto.state(['disabled'])
                self.note.configure(text='Для автоподбора сначала совместите снимок с эталоном. Ручная настройка доступна.')
        button(bar,'Применить',self.accept).pack(side='right',padx=2)
        button(bar,'Отмена',self.destroy).pack(side='right',padx=2)
        self.bind('<Escape>',lambda _:self.destroy())
        self.refresh_preview()
        self.grab_set()

    def current(self):
        return checked_tone({**{k: round(v.get(), 4) for k,v in self.vars.items()}, 'denoise':self.denoise.get()})

    def refresh_preview(self, *_):
        tone = self.current()
        for k, label in self.labels.items():
            label.configure(text=f'{tone[k]:.2f}')
        self.right = adjust_photo(adjust_photo(self.source,tone),self.common)
        self.preview.refresh()

    def set_tone(self,tone):
        for key,var in self.vars.items():
            var.set(tone[key])
        self.denoise.set(tone['denoise'])
        self.refresh_preview()

    def auto(self):
        try:
            self.set_tone(self.fit())
            self.note.configure(text='Подбор выполнен по общим участкам вне проверяемых площадок.')
        except ValueError as error:
            self.note.configure(text=str(error))

    def accept(self):
        self.result = self.current()
        self.destroy()


class PadDimensionsDialog(simpledialog.Dialog):
    def __init__(self, parent, values):
        self.values = values
        super().__init__(parent, title='Положение и размер площадки')

    def body(self, master):
        self.entries = []
        for i, (label, value) in enumerate(zip(('X центра, мм','Y центра, мм','Длина, мм',
                                                'Ширина, мм','Угол длины от оси X, °'), self.values)):
            ttk.Label(master,text=label).grid(row=i,column=0,sticky='w',padx=4,pady=2)
            entry = ttk.Entry(master,width=18)
            entry.insert(0, format(value,'.12g'))
            entry.grid(row=i,column=1,padx=4,pady=2)
            self.entries.append(entry)
        return self.entries[0]

    def validate(self):
        try:
            values = tuple(float(e.get().replace(',','.')) for e in self.entries)
            if not all(map(math.isfinite, values)) or min(values[2:4]) <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror('Площадка','Введите координаты и угол числом, длину и ширину больше нуля.',parent=self)
            return False
        self.result = values
        return True


def all_bounds(board):
    boxes = [g.bounds for g in board.pads.values()]
    for ref in board.parts:
        x, y = board.center(ref)
        boxes.append((x, y, x, y))
    if boxes:
        a, b, c, d = zip(*boxes)
        return min(a), min(b), max(c), max(d)


def draw_board(view, board, mask=True, pnp=True, selected='', only_bound=False, bottom_face=False, underlay=None):
    visible = view.visible()
    if mask and board.pads:
        if board.mask_outlines is None:
            board.mask_outlines = MaskOutlines(board)
        owners = board.owners()

        def style(key):
            ref = owners.get(key)
            if only_bound and not ref:
                return None
            bot = bottom_face or (board.face_setup is not None and key.startswith(BOTTOM_PIN))
            color = BOUND if ref else (BOTTOM_PAD if bot else PAD)
            active = ref and ref == selected
            return bot, SELECT if active else color, 2 if active or bot else 1

        underlay = board.mask_outlines.image(view, visible, style, underlay if underlay is not None else BG)
    if underlay is not None:
        view.image_tk = ImageTk.PhotoImage(underlay, master=view)
        view.create_image(0, 0, anchor='nw', image=view.image_tk)
    if pnp:
        x0, y0, x1, y1 = visible.bounds
        for ref, part in board.parts.items():
            if only_bound and not part['pins']:
                continue
            center = board.center(ref)
            if not (x0 <= center[0] <= x1 and y0 <= center[1] <= y1):
                continue
            x, y = view.screen(center)
            color = '#fff2cf' if ref == selected else PNP
            angle = math.radians(part['angle'])
            a, b, d, e, _, _ = board.matrix
            ux, uy = math.cos(angle), math.sin(angle)
            vx,vy = a*ux+b*uy, d*ux+e*uy
            dx,dy = 4*(view.cos*vx-view.sin*vy), 4*view.sign*(view.sin*vx+view.cos*vy)
            view.create_oval(x-3, y-3, x+3, y+3, outline=color, tags='pnp')
            view.create_line(x, y, x+dx, y+dy, fill=color, tags='pnp')
            if view.scale >= 16 or ref == selected:
                view.create_text(x+6, y-3, text=ref, anchor='sw', fill=BG, tags='pnp')
                view.create_text(x+5, y-4, text=ref, anchor='sw', fill=color, tags='pnp')


class PnpDialog(tk.Toplevel):
    def __init__(self, parent, text, side='TOP', double_sided=False):
        super().__init__(parent)
        self.title("Импорт Pick-and-Place")
        self.transient(parent)
        self.result = None
        self.text = text
        first = next((s for s in text.splitlines() if s.strip()), '')
        sep = next((name for name, char in SEPARATORS.items() if char and char in first), "Пробелы")
        self.sep = tk.StringVar(self, sep)
        self.unit = tk.StringVar(self, "мм")
        self.assigned = {}
        self.side_map = {}
        self.source_rows = {}
        self.double_sided = double_sided
        cols, skip = initial_columns(split_rows(text, SEPARATORS[sep]))
        self.side = tk.StringVar(self, BOTH if double_sided and cols[5] else side)
        self.invert = tk.BooleanVar(self)
        self.skip = tk.StringVar(self, str(skip))
        top = group(self, "Файл размещения")
        for i, (label, var, items) in enumerate([("Разделитель", self.sep, list(SEPARATORS)),
                                                  ("Единицы", self.unit, list(UNITS)),
                                                  ("Сторона компонентов", self.side, [*SIDES, BOTH] if double_sided else SIDES)]):
            ttk.Label(top, text=label).grid(row=0, column=i, sticky='w')
            combo = ttk.Combobox(top, textvariable=var, values=items, state='readonly', width=16)
            combo.grid(row=1, column=i, padx=(0, 8))
            if var is self.sep:
                combo.bind('<<ComboboxSelected>>', self.new_separator)
            elif var is self.side:
                combo.bind('<<ComboboxSelected>>', lambda _: self.preview_rows())
        ttk.Label(top, text="Пропустить строк").grid(row=0, column=3)
        ttk.Spinbox(top, from_=0, to=9999, width=6, textvariable=self.skip).grid(row=1, column=3)
        ttk.Checkbutton(top, text="Инвертировать угол", variable=self.invert).grid(row=1, column=4, padx=8)
        maps = group(self, "Номера столбцов · 0 — пропустить")
        self.columns = []
        for i, (label, value) in enumerate(zip(FIELDS, cols)):
            var = tk.StringVar(self, str(value))
            self.columns.append(var)
            ttk.Label(maps, text=label).grid(row=0, column=i, sticky='w', padx=3)
            ttk.Spinbox(maps, from_=0, to=128, textvariable=var, width=8).grid(row=1, column=i, padx=3)
        self.mapping_bar = ttk.Frame(self, padding=(10, 0))
        self.side_values = ttk.Treeview(self.mapping_bar, columns=('value', 'side'), show='headings',
                                        height=2, selectmode='browse')
        for col, label in [('value', 'Значение в файле'), ('side', 'Сторона платы')]:
            self.side_values.heading(col, text=label)
            self.side_values.column(col, width=145, anchor='center')
        self.side_values.pack(side='left')
        scroll = ttk.Scrollbar(self.mapping_bar, command=self.side_values.yview)
        scroll.pack(side='left', fill='y')
        self.side_values.configure(yscrollcommand=scroll.set)
        ttk.Label(self.mapping_bar, text="Назначить сторону").pack(side='left', padx=8)
        for face in SIDES:
            button(self.mapping_bar, face, lambda value=face: self.set_value_side(value)).pack(side='left', padx=2)
        self.raw = tk.Text(self, width=90, height=6, wrap='none', font=('Consolas', 9))
        self.raw.pack(padx=10, pady=5, fill='x')
        self.preview = SortableTable(self, columns=FIELDS, show='headings', height=7)
        for key in FIELDS:
            self.preview.heading(key, text=key)
            self.preview.column(key, width=100, stretch=True)
        self.preview.pack(fill='both', expand=True, padx=10, pady=4)
        if double_sided:
            assign = ttk.Frame(self, padding=(10, 0))
            assign.pack(fill='x')
            ttk.Label(assign, text="Выделенные позиции").pack(side='left')
            for face in SIDES:
                button(assign, face, lambda value=face: self.set_rows_side(value)).pack(side='left', padx=3)
        self.status = ttk.Label(self, wraplength=720)
        self.status.pack(anchor='w', padx=12)
        actions = ttk.Frame(self, padding=8)
        actions.pack(fill='x')
        buttons(actions, [("Предпросмотр", self.preview_rows), ("Импортировать", self.accept),
                          ("Отмена", self.destroy)])
        self.columns[5].trace_add('write', self.new_side_column)
        self.skip.trace_add('write', lambda *_: self.preview_rows())
        self.preview_rows()
        self.grab_set()

    def new_separator(self, _event):
        cols, skip = initial_columns(split_rows(self.text, SEPARATORS[self.sep.get()]))
        for var, value in zip(self.columns, cols):
            var.set(str(value))
        self.skip.set(str(skip))
        self.preview_rows()

    def new_side_column(self, *_):
        self.side_map.clear()
        self.assigned.clear()
        self.preview_rows()

    def show_side_values(self, rows, column, skip):
        if column <= 0:
            self.mapping_bar.pack_forget()
            return
        self.mapping_bar.pack(before=self.raw, fill='x')
        selected = self.side_values.selection()
        self.side_values.delete(*self.side_values.get_children())
        values = {}
        for row in rows[skip:]:
            if column <= len(row):
                label = row[column-1]
                values.setdefault(label.casefold(), label)
        default = 'TOP' if self.side.get() == BOTH else self.side.get()
        pending = None
        for key, label in values.items():
            face = self.side_map.get(key, PNP_SIDES.get(key) if key else default)
            item = self.side_values.insert('', 'end', iid='v'+key, values=(label or '(пусто)', face or 'Выберите сторону'))
            if not face and pending is None:
                pending = item
        if values:
            item = selected[0] if selected and self.side_values.exists(selected[0]) else pending or 'v'+next(iter(values))
            self.side_values.selection_set(item)
            self.side_values.see(item)

    def set_value_side(self, side):
        selected = self.side_values.selection()
        if selected:
            self.side_map[selected[0][1:]] = side
            self.preview_rows()

    def set_rows_side(self, side):
        if self.side.get() != BOTH:
            self.status.configure(text='Для распределения отдельных строк выберите «Обе стороны».')
            return
        selected = self.preview.selection()
        if not selected:
            self.status.configure(text='Выделите строки PnP. Ctrl и Shift выбирают несколько позиций.')
            return
        self.assigned.update((self.source_rows[key], side) for key in selected)
        self.preview_rows()
        self.preview.selection_set(selected)
        self.preview.see(selected[0])

    def preview_rows(self):
        rows = split_rows(self.text, SEPARATORS[self.sep.get()])
        self.raw.configure(state='normal')
        self.raw.delete('1.0', 'end')
        for row in rows[:8]:
            self.raw.insert('end', '    '.join(f'{i}· {v}' for i, v in enumerate(row, 1))+'\n')
        self.raw.configure(state='disabled')
        self.preview.delete(*self.preview.get_children())
        self.source_rows.clear()
        try:
            skip = int(self.skip.get())
            self.show_side_values(rows, int(self.columns[5].get() or 0), skip)
            columns = [int(v.get()) for v in self.columns]
            parsed = parse_pnp(rows, columns, skip, UNITS[self.unit.get()], self.invert.get(),
                               self.side.get(), self.side_map)
        except ValueError as e:
            self.status.configure(text=str(e))
            return None
        items = parsed.items() if self.double_sided else list(parsed.items())[:25]
        for row, (key, p) in enumerate(items, skip):
            if self.side.get() == BOTH:
                self.source_rows[key] = row
                p['side'] = self.assigned.get(row, p['side'])
            self.preview.insert('', 'end', iid=key, values=(p['ref'], p['part'], f"{p['x']:.3f}", f"{p['y']:.3f}",
                                                  f"{p['angle']:g}", p['side'], p['board']))
        self.preview.refresh_sort()
        counts = ' · '.join(f"{side} {sum(p['side'] == side for p in parsed.values())}" for side in SIDES)
        self.status.configure(text=f"{counts} · координаты в миллиметрах.")
        return parsed

    def accept(self):
        parts = self.preview_rows()
        if parts:
            self.result = parts
            self.destroy()


class AlignmentDialog(tk.Toplevel):
    """The left-hand landmarks are always in the native space of the source."""
    def __init__(self, parent, board, image, *, source_image=None, source_matrix=IDENTITY,
                 focus_bounds=None, anchors=(), board_angle=0., mirror_y=None):
        super().__init__(parent)
        self.title("Совмещение кадра")
        self.geometry(f"{min(1280, self.winfo_screenwidth()-60)}x{min(760, self.winfo_screenheight()-100)}")
        self.transient(parent)
        self.result = None
        self.board, self.image, self.source_image = board, image, source_image
        self.source_matrix = source_matrix
        self.left_pts = [tuple(p[0]) for p in anchors]
        self.right_pts = [tuple(p[1]) for p in anchors]
        self.mirror = tk.BooleanVar(self, (source_image is None) if mirror_y is None else mirror_y)
        self.snap = tk.BooleanVar(self, True)
        self.overlay = tk.BooleanVar(self, True)
        self.status = ttk.Label(self, padding=(12, 8))
        self.status.pack(fill='x')
        panels = ttk.Panedwindow(self, orient='horizontal')
        panels.pack(fill='both', expand=True, padx=7)
        self.views = []
        for i, label in enumerate(("Карта платы, мм" if source_image is None else "Эталонный кадр", "Снимок, пиксели")):
            panel = ttk.LabelFrame(panels, text=label)
            panels.add(panel, weight=1)
            view = Viewport(panel, lambda v, i=i: self.draw(v, i), up=i == 0 and source_image is None)
            view.live_pan = i == 0 and source_image is None
            view.pack(fill='both', expand=True)
            view.bind('<Button-1>', lambda e, i=i: self.pick(i, e))
            self.views.append(view)
        self.focus_bounds = focus_bounds
        bar = ttk.Frame(self, padding=7)
        bar.pack(fill='x')
        ttk.Checkbutton(bar, text="Отразить Y при двух парах", variable=self.mirror, command=self.update_status).pack(side='left')
        if source_image is None:
            ttk.Checkbutton(bar, text="К центру площадки", variable=self.snap).pack(side='left')
        ttk.Checkbutton(bar, text="Контуры", variable=self.overlay, command=self.views[1].refresh).pack(side='left')
        crosshair_switch(bar, self.views).pack(side='left')
        for label, action in [("Совместить", self.accept), ("Отмена", self.destroy),
                              ("Шаг назад", self.undo), ("Очистить точки", self.clear), ("Весь вид", self.fit_all)]:
            button(bar, label, action).pack(side='right', padx=2)
        if source_image is None:
            self.views[0].rotate_view(board_angle)
        self.update_idletasks()
        self.fit_all()
        if focus_bounds is not None:
            self.views[0].fit(focus_bounds)
        self.update_status()
        self.grab_set()

    def fit_all(self):
        img = self.source_image
        self.views[0].fit((0, 0, *img.size) if img else all_bounds(self.board))
        self.views[1].fit((0, 0, *self.image.size))

    def draw(self, view, i):
        image = self.image if i else self.source_image
        if image:
            view.raster(image)
        else:
            draw_board(view, self.board)
        if i and self.overlay.get() and len(self.right_pts) >= 2:
            try:
                reg, _ = similarity(self.left_pts[:len(self.right_pts)], self.right_pts, self.mirror.get())
            except ValueError:
                reg = None
            if reg:
                matrix = compose(reg, self.source_matrix)
                visible = affine_transform(view.visible(), inverse(matrix))
                field = photo_interior(self.image.size, matrix)
                if self.source_image is not None:
                    field = field.intersection(photo_interior(self.source_image.size, self.source_matrix))
                owners = self.board.owners()
                for key in self.board.query(visible):
                    pad = self.board.pads[key]
                    bot = self.board.face_setup is not None and key.startswith(BOTTOM_PIN)
                    color = (BOTTOM_BOUND if key in owners else BOTTOM_PAD) if bot else (PNP if key in owners else PAD)
                    view.outline(pad, color if field.contains_properly(pad) else SKIPPED_COLOR, matrix)
        for n, pt in enumerate(self.right_pts if i else self.left_pts, 1):
            view.mark(pt, n)

    def pick(self, i, e):
        if i != int(len(self.left_pts) > len(self.right_pts)):
            self.bell()
            return
        v = self.views[i]
        x, y = v.world(e.x, e.y)
        image = self.image if i else self.source_image
        if image and not (0 <= x < image.width and 0 <= y < image.height):
            return
        if not i and self.source_image is None and self.snap.get():
            r = 10/v.scale
            candidates = [self.board.pads[k].centroid for k in self.board.query(box(x-r, y-r, x+r, y+r))]
            if candidates:
                pt = min(candidates, key=lambda c: math.hypot(c.x-x, c.y-y))
                if math.hypot(pt.x-x, pt.y-y) <= r:
                    x, y = pt.x, pt.y
        (self.right_pts if i else self.left_pts).append((x, y))
        self.update_status()

    def undo(self):
        if self.left_pts:
            (self.left_pts if len(self.left_pts) > len(self.right_pts) else self.right_pts).pop()
        self.update_status()

    def clear(self):
        self.left_pts.clear()
        self.right_pts.clear()
        self.update_status()

    def update_status(self):
        n = len(self.right_pts)
        where = "справа на снимке" if len(self.left_pts) > n else "слева"
        text = f"Пара {n+1} · укажите одну и ту же деталь {where}. Колесо — масштаб, правая кнопка — панорама."
        if n == len(self.left_pts) and n >= 2:
            try:
                _, err = similarity(self.left_pts, self.right_pts, self.mirror.get())
                text = (f"Пар: {n}. " + ("Две точки задают масштаб и поворот. Третья проверит отражение."
                                         if n == 2 else f"Ошибка совмещения (СКО): {err:.2f} пикс.")
                        + " Можно добавить ещё пару или нажать «Совместить».")
            except ValueError as exc:
                text = str(exc)
        self.status.configure(text=text)
        for v in self.views:
            v.refresh()

    def accept(self):
        try:
            matrix, err = similarity(self.left_pts, self.right_pts, self.mirror.get())
        except ValueError as e:
            messagebox.showinfo("Привязка", str(e), parent=self)
            return
        self.result = matrix, list(zip(self.left_pts, self.right_pts)), err
        self.destroy()
