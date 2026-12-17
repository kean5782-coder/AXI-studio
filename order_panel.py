# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Рабочее место оператора для проверки заказа."""

import os
import tkinter as tk
import cv2
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from tkinter import filedialog, ttk

from shapely.affinity import affine_transform
from shapely.geometry import Point, shape

from cad import Board
from contacts import SKIPPED
from inspection import reference_image
from order_inspection import (FAIL, PASS, Capture, capture_groups, capture_rules, check_capture,
                              order_sources, violations)
from result_archive import (archive_folder, connection, create_archive, finish_board, read_archive, read_board,
                            read_photo, save_capture)
from series_training import capture_name
from training import pad_geometry
from views import ReferenceDialog, SortableTable, Viewport, button, draw_measurement, measurement_tile, metric_text, pad_closeup, show_live_photo


COLORS = {FAIL: '#ff6058', PASS: '#51de9d', 'Досмотр': '#ffb23f'}
FRAME_WORKERS = min(4, os.cpu_count() or 1)
# OpenCV's native pool is process-wide. Set its budget once, before starting any workers.
cv2.setNumThreads(min(cv2.getNumThreads(), max(1, (os.cpu_count() or 1)//FRAME_WORKERS)))


def inspect_order(folder, board, frames, auto_light, events, stop, snapshots=None, prepared=None):
    @lru_cache(maxsize=3)
    def original(index):
        return reference_image(frames[index], original=True)

    try:
        groups = capture_groups(frames)
        single = len({capture_name(frames[g[0]]).casefold() for g in groups}) == 1
        rules = capture_rules(board, frames, groups)
        groups = [indices for indices in groups if any(rules[i] for i in indices)]
        if not groups:
            raise ValueError('В программе нет площадок для проверки.')
        boards = order_sources(folder, single)
        count = len(boards) * len(groups)
        names = [name for name, _, _ in boards]
        # Jobs may overlap during cancellation. Each run owns its writable dictionaries.
        prepared = prepared or {}
        reference_cache = {i: {key: items.copy() for key, items in prepared.get(i, {}).items()}
                           for group in groups for i in group}
        def cost(pos):
            return max(len(rules[i]) + sum(len(e['contours']) + len(e['roi']) for e in frames[i].get('examples', ()))
                       for i in groups[pos])
        schedule = sorted(range(len(groups)), key=cost, reverse=True)
        workers = min(len(groups), FRAME_WORKERS)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for number, (name, images, error) in enumerate(boards):
                positions = [0] if error else schedule
                completed = 0
                current = positions[0]
                def heading(pos):
                    frame_name = frames[groups[pos][0]]['name']
                    return f'Плата {number+1}/{len(boards)} · {name} · кадр {pos+1}/{len(groups)} · {frame_name}'

                def measure(pos):
                    if stop.is_set():
                        raise InterruptedError()
                    indices = groups[pos]
                    title = heading(pos)
                    last_tile = 0.
                    def observe(stage, photo=None, done=0, total=0, row=None, bounds=None):
                        nonlocal last_tile
                        if stop.is_set():
                            raise InterruptedError()
                        if pos != current:
                            return
                        if row is not None:
                            now = monotonic()
                            if now - last_tile < .10 and done != total:
                                return
                            last_tile = now
                            stage = f"{row['ref']} · площадка № {row['index']} · {row['status']}"
                            if bounds:
                                photo = measurement_tile(photo, bounds, row.get('observed', ()), cavities=row.get('cavities', ()),
                                                         differences=row.get('differences', ()))
                        if total:
                            stage += f' · обработано площадок в кадре {done}/{total}'
                        ordinal = number * len(groups) + completed
                        fraction = (ordinal + (done/total if total else 0)) / count
                        snapshots.append((fraction, len(boards)-number, count-ordinal, title, stage, photo))

                    if snapshots is not None:
                        observe('Чтение снимка')
                    if error:
                        return Capture(indices[0]), [dict(status='Не проверен', reasons=[error])]
                    return check_capture(board, frames, indices, images, single, auto_light, original, rules,
                                         reference_cache, observe=observe if snapshots is not None else None)

                # Fill free workers as soon as a frame finishes. SQLite keeps recipe
                # positions independent of completion order and commits one entire board.
                remaining = iter(positions)
                pending = {pool.submit(measure, pos): pos for _, pos in zip(range(workers), remaining)}
                if number == 0:
                    archive = create_archive(folder.name or 'Заказ', board, frames, names)
                    events.put(('boards', (archive, names)))
                with connection(archive, 'rw') as db:
                    results = [None] * len(positions)
                    while pending:
                        if snapshots is None:
                            events.put(('progress', heading(current)))
                        ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in ready:
                            pos = pending.pop(future)
                            capture, rows = future.result()
                            if stop.is_set():
                                raise InterruptedError()
                            following = next(remaining, None)
                            if following is not None:
                                pending[pool.submit(measure, following)] = following
                            save_capture(db, number, pos, capture, rows)
                            capture.photo = None
                            results[pos] = capture, rows
                            completed += 1
                        if pending:
                            current = next(iter(pending.values()))
                    summary = finish_board(db, number, results)
                events.put(('result', (number, summary)))
        events.put(('done', f'Проверка завершена · плат {len(boards)}'))
    except Exception as exc:
        events.put(('error', f'Проверка прервана. {exc}'))


class OrderPanel(ttk.Frame):
    def __init__(self, parent, studio):
        self.prepared = {}
        super().__init__(parent)
        self.studio = studio
        self.folder = self.stop = self.poll_id = None
        self.image = self.capture_index = self.selected = None
        self.results, self.saved, self.positions = [], {}, {}
        self.board_index = -1
        toolbar = ttk.Frame(self, padding=4)
        toolbar.pack(fill='x')
        button(toolbar, 'Выбрать папку…', self.choose).pack(side='left')
        button(toolbar, 'Архив проверок…', self.choose_archive).pack(side='left', padx=4)
        self.repeat = button(toolbar, 'Проверить повторно', self.start)
        self.repeat.pack(side='left', padx=4)
        self.auto_light = tk.BooleanVar(self, studio.auto_light.get())
        ttk.Checkbutton(toolbar, text='Автоподбор яркости', variable=self.auto_light).pack(side='left', padx=8)
        self.folder_label = ttk.Label(toolbar, anchor='w')
        self.folder_label.pack(side='left', fill='x', expand=True)
        nav = ttk.Frame(self, padding=(4, 0))
        nav.pack(fill='x')
        ttk.Label(nav, text='Плата').pack(side='left')
        self.prev = button(nav, '← Назад', lambda: self.show_board(self.board_index-1))
        self.prev.pack(side='left', padx=4)
        self.combo = ttk.Combobox(nav, state='readonly', width=34)
        self.combo.pack(side='left')
        self.combo.bind('<<ComboboxSelected>>', lambda e: self.show_board(self.combo.current()))
        self.next = button(nav, 'Вперёд →', lambda: self.show_board(self.board_index+1))
        self.next.pack(side='left', padx=4)
        self.progress = ttk.Label(nav, anchor='w')
        self.progress.pack(side='left', fill='x', expand=True)
        self.meter = ttk.Frame(self, padding=(6, 4))
        self.work_bar = ttk.Progressbar(self.meter, maximum=100)
        self.work_bar.pack(side='left', fill='x', expand=True)
        self.remaining = ttk.Label(self.meter, padding=(8, 0))
        self.remaining.pack(side='right')
        self.pages = ttk.Notebook(self)
        self.pages.pack(fill='both', expand=True, pady=5)
        self.live_page = ttk.Frame(self.pages)
        self.live_text = ttk.Label(self.live_page, anchor='w', padding=(6, 4))
        self.live_text.pack(fill='x')
        self.live_view = tk.Canvas(self.live_page, bg='#16191c', highlightthickness=0)
        self.live_view.pack(fill='both', expand=True)
        self.live_view.bind('<Configure>', lambda e: self.draw_live())
        self.pages.add(self.live_page, text='Ход проверки')
        self.result_page = panes = ttk.Panedwindow(self.pages, orient='horizontal')
        self.pages.add(panes, text='Результат платы')
        self.pages.bind('<<NotebookTabChanged>>', self.change_page)
        left, right = ttk.Frame(panes), ttk.Frame(panes, padding=(6, 0))
        panes.add(left, weight=3)
        panes.add(right, weight=2)
        photo_bar = ttk.Frame(left)
        photo_bar.pack(fill='x')
        self.photo_name = ttk.Label(photo_bar)
        self.photo_name.pack(side='left')
        button(photo_bar, 'Весь кадр', self.fit).pack(side='right')
        self.reference_button = button(photo_bar, 'Открыть эталон…', self.open_reference)
        self.reference_button.pack(side='right', padx=2)
        self.view = Viewport(left, self.draw)
        self.view.pack(fill='both', expand=True)
        self.view.bind('<Button-1>', self.pick_pad)
        self.show_outlines = tk.BooleanVar(self, True)
        ttk.Checkbutton(photo_bar, text='Обводки', variable=self.show_outlines,
                        command=self.view.refresh).pack(side='right', padx=4)
        self.summary = ttk.Label(right, wraplength=410, font=('Segoe UI', 10, 'bold'))
        self.summary.pack(fill='x', pady=4)
        self.only_issues = tk.BooleanVar(self, False)
        ttk.Checkbutton(right, text='Только отклонения и досмотр', variable=self.only_issues,
                        command=self.fill).pack(anchor='w')
        table = ttk.Frame(right)
        table.pack(fill='both', expand=True)
        columns = ('Кадр', 'Позиция', '№', 'Результат')
        self.table = SortableTable(table, columns=columns, show='headings', selectmode='browse')
        for col, width in zip(columns, (85, 68, 40, 114)):
            self.table.heading(col, text=col)
            self.table.column(col, width=width, minwidth=30)
        scroll = ttk.Scrollbar(table, command=self.table.yview)
        scroll.pack(side='right', fill='y')
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(fill='both', expand=True)
        self.table.tag_configure('fail', foreground='#ab201a')
        self.table.tag_configure('review', foreground='#8a4b00')
        self.table.bind('<<TreeviewSelect>>', self.select_row)
        self.table.bind('<ButtonRelease-1>', self.click_row)
        self.table.bind('<Return>', lambda e: self.zoom())
        self.limits = ttk.Label(right, foreground='#ab201a', font=('Segoe UI', 10, 'bold'), justify='left')
        self.limits.pack(fill='x')
        self.detail = ttk.Label(right, wraplength=405, justify='left', padding=(2, 6))
        self.detail.pack(fill='x')
        def wrap(event):
            for label in (self.summary, self.detail, self.limits):
                label.configure(wraplength=max(150, event.width-18))
        right.bind('<Configure>', wrap)
        self.reset()

    def destroy(self):
        if self.stop:
            self.stop.set()
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        super().destroy()

    def reset(self):
        if self.stop:
            self.stop.set()
        if self.poll_id is not None:
            self.after_cancel(self.poll_id)
        self.poll_id = self.stop = self.folder = self.archive = None
        self.snapshots = deque(maxlen=1)
        self.live_photo = self.live_image = None
        self.live_view.delete('all')
        self.live_text.configure(text='')
        self.pages.select(self.result_page)
        self.pages.hide(self.live_page)
        self.work_bar.stop()
        self.work_bar.configure(mode='determinate', value=0)
        self.remaining.configure(text='')
        self.meter.pack_forget()
        self.board, self.frames = None, []
        self.shapes = {}
        self.names, self.saved, self.positions = [], {}, {}
        self.combo.configure(values=())
        self.combo.set('')
        self.board_index = -1
        self.folder_label.configure(text='')
        self.progress.configure(text='')
        self.repeat.state(['disabled'])
        self.prev.state(['disabled'])
        self.next.state(['disabled'])
        self.summary.configure(text='Выберите папку со снимками или папку заказа с подпапками плат.')
        self.clear_board()

    def clear_board(self):
        self.results = []
        self.selected = self.capture_index = self.image = None
        self.table.delete(*self.table.get_children())
        self.detail.configure(text='')
        self.limits.configure(text='')
        self.photo_name.configure(text='')
        self.reference_button.state(['disabled'])
        self.view.refresh()

    def choose_archive(self):
        folder = archive_folder()
        path = filedialog.askopenfilename(parent=self, title='Архив проверок', initialdir=folder if folder.is_dir() else '',
                                          filetypes=[('Результаты проверки', '*.axiresult')])
        if path:
            self.open_archive(Path(path))

    def open_archive(self, path):
        if self.stop is not None:
            raise ValueError('Дождитесь завершения текущей проверки заказа.')
        board, frames, boards = read_archive(path)
        self.reset()
        self.board, self.frames, self.archive = board, frames, path
        self.saved = {i:summary for i, (_, summary) in enumerate(boards) if summary is not None}
        self.names = [f'{i+1}. {name} · {summary if summary is not None else "Без результата"}'
                      for i, (name, summary) in enumerate(boards)]
        self.combo.configure(values=self.names)
        self.folder_label.configure(text=path.name)
        self.progress.configure(text=f'Сохранено плат {len(self.saved)} из {len(boards)}')
        self.studio.tabs.select(self.studio.test_tab)
        self.studio.test_modes.select(self)
        self.show_board(next(iter(self.saved), 0))

    def choose(self):
        if not any(f['targets'] and f['rules'] for f in self.studio.frames):
            raise ValueError('Откройте программу JSON с обученными площадками.')
        folder = filedialog.askdirectory(parent=self, title='Папка снимков или заказа', mustexist=True)
        if folder:
            self.folder = Path(folder)
            self.start()

    def start(self):
        folder = self.folder
        self.reset()
        self.folder = folder
        self.folder_label.configure(text=str(folder))
        self.progress.configure(text='Поиск снимков…')
        self.live_text.configure(text='Поиск снимков…')
        self.pages.add(self.live_page)
        self.pages.select(self.live_page)
        self.meter.pack(fill='x', before=self.pages)
        self.work_bar.configure(mode='indeterminate')
        self.work_bar.start()
        self.remaining.configure(text='Подготовка')
        self.started = monotonic()
        self.summary.configure(text='')
        self.stop = Event()
        self.events = Queue()
        # Map geometry is immutable. Editable bindings and training belong to this run.
        src = self.studio.board
        self.board = Board(src.pads.copy(), deepcopy(src.parts), src.matrix, src.layer, view_angle=src.view_angle)
        self.frames = deepcopy(self.studio.frames)
        Thread(target=inspect_order, args=(folder, self.board, self.frames, self.auto_light.get(),
                                           self.events, self.stop, self.snapshots, self.prepared), daemon=True).start()
        self.poll()

    def draw_live(self):
        if self.live_view.winfo_ismapped():
            if self.live_photo is None:
                self.live_view.delete('all')
                self.live_image = None
            else:
                self.live_image = show_live_photo(self.live_view, self.live_photo)

    def change_page(self, _event):
        if self.pages.select() == str(self.live_page):
            self.draw_live()
        elif not self.results and self.board_index in self.saved:
            self.show_board(self.board_index)

    def update_progress(self):
        fraction, boards, frames, heading, stage, self.live_photo = self.snapshots.pop()
        if str(self.work_bar['mode']) == 'indeterminate':
            self.work_bar.stop()
            self.work_bar.configure(mode='determinate')
        percent = min(99, int(100*fraction))
        self.work_bar.configure(value=percent)
        elapsed = monotonic() - self.started
        eta = 'оценка времени…'
        if fraction > 0 and elapsed >= 1:
            seconds = max(1, round(elapsed * (1-fraction) / fraction))
            minutes, seconds = divmod(seconds, 60)
            eta = f'≈ {minutes} мин {seconds:02d} с' if minutes else f'≈ {seconds} с'
        self.remaining.configure(text=f'{percent} % · Осталось плат {boards}, кадров {frames} · {eta}')
        self.progress.configure(text=heading)
        self.live_text.configure(text=stage)
        self.draw_live()

    def poll(self):
        self.poll_id = None
        if self.snapshots:
            self.update_progress()
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                self.poll_id = self.after(80, self.poll)
                return
            if kind == 'boards':
                self.archive, names = value
                self.names = [f'{i+1}. {name}' for i, name in enumerate(names)]
                self.combo.configure(values=self.names)
                self.show_board(0, review=False)
            elif kind == 'result':
                number, summary = value
                self.saved[number] = summary
                self.names[number] += ' · ' + summary
                self.combo.configure(values=self.names)
                self.combo.current(self.board_index)
                if number == self.board_index and self.pages.select() == str(self.result_page):
                    self.show_board(number)
            elif kind in ('error', 'done'):
                if self.snapshots:
                    self.update_progress()
                self.progress.configure(text=value)
                if str(self.work_bar['mode']) == 'indeterminate':
                    self.work_bar.stop()
                    self.work_bar.configure(mode='determinate', value=0)
                self.stop = None
                if kind == 'done':
                    self.studio.status.set(f'Результаты сохранены в архиве · {self.archive.name}')
                    self.work_bar.configure(value=100)
                    self.remaining.configure(text='100 % · Осталось плат 0, кадров 0')
                else:
                    self.remaining.configure(text=f'Прервано · {int(self.work_bar["value"])} %')
                self.pages.select(self.result_page)
                self.pages.hide(self.live_page)
                self.live_photo = self.live_image = None
                self.repeat.state(['!disabled'])
                if self.board_index not in self.saved:
                    self.summary.configure(text='Нет результата проверки.')
                return

    def show_board(self, index, *, review=True):
        if not 0 <= index < len(self.names):
            return
        if review:
            self.pages.select(self.result_page)
        self.clear_board()
        self.board_index = index
        self.combo.current(index)
        self.prev.state(['disabled' if index == 0 else '!disabled'])
        self.next.state(['disabled' if index+1 == len(self.names) else '!disabled'])
        if index in self.saved:
            self.results = read_board(self.archive, index)
            self.summary.configure(text=self.saved[index])
            self.fill()
        else:
            self.summary.configure(text='Ожидает проверки' if self.stop and self.repeat.instate(['disabled'])
                                   else 'Нет результата проверки.')

    def fill(self):
        previous = self.positions.get(self.board_index)
        self.table.delete(*self.table.get_children())
        items = []
        for n, (capture, rows) in enumerate(self.results):
            name = capture_name(self.frames[capture.index])
            for i, row in enumerate(rows):
                status = row['status']
                rank = 0 if status == FAIL else 2 if status == PASS else 3 if status in (SKIPPED, 'Исключена') else 1
                if not self.only_issues.get() or rank < 2:
                    items.append((rank, n, i, name, row))
        for rank, n, i, name, row in sorted(items, key=lambda item: item[0]):
            self.table.insert('', 'end', iid=f'{n}.{i}', values=(name, row.get('ref', '—'), row.get('index', '—'),
                              row['status']), tags=('fail' if rank == 0 else 'review' if rank == 1 else '',))
        self.table.refresh_sort()
        children = self.table.get_children()
        if children:
            key = previous if previous in children else children[0]
            self.table.selection_set(key)
            self.table.see(key)
            self.select_row()
        elif self.results:
            self.selected = None
            self.display_capture(0)
            self.limits.configure(text='')
            self.detail.configure(text='Нет строк для выбранного фильтра.')
            self.view.refresh()

    def display_capture(self, index):
        if self.capture_index == index:
            return
        self.capture_index = index
        self.reference_button.state(['!disabled'])
        capture, rows = self.results[index]
        frame = self.frames[capture.index]
        self.shapes = {}
        name = capture.path.name if capture.path else capture_name(frame)
        self.photo_name.configure(text=name if name == frame['name'] else f'{name} · {frame["name"]}')
        self.image = read_photo(self.archive, self.board_index, index)
        if self.image and capture.matrix is not None:
            for i, row in enumerate(rows):
                if 'pin' in row and row['status'] != SKIPPED:
                    geometry = (shape(row['example_outline']) if row.get('example_outline')
                                else pad_geometry(self.board, frame, row['pin']))
                    self.shapes[i] = affine_transform(geometry, capture.matrix)
        self.fit()

    def select_row(self, _event=None):
        selection = self.table.selection()
        if not selection:
            return
        self.positions[self.board_index] = selection[0]
        index, self.selected = map(int, selection[0].split('.'))
        self.display_capture(index)
        capture, rows = self.results[index]
        row = rows[self.selected]
        self.limits.configure(text='\n'.join(violations(row)))
        details = metric_text(row) if 'pin' in row else '\n'.join(row['reasons'])
        self.detail.configure(text='\n'.join(filter(None, [details, capture.note])))
        self.view.refresh()

    def draw(self, view):
        if self.image is None:
            text = 'Снимок недоступен' if self.capture_index is not None else 'Снимок платы'
            view.create_text(view.winfo_width()/2, view.winfo_height()/2, text=text,
                             fill='#c9d3db', width=max(100, view.winfo_width()-30))
            return
        view.raster(self.image)
        if not self.show_outlines.get():
            return
        _, rows = self.results[self.capture_index]
        visible = view.visible()
        for i, geom in self.shapes.items():
            if visible.intersects(geom):
                view.outline(geom, COLORS.get(rows[i]['status'], '#b0b6c0'), width=1 if rows[i]['status'] == PASS else 2)
        if self.selected in self.shapes:
            view.outline(self.shapes[self.selected], '#ffde41', width=3)
            draw_measurement(view, rows[self.selected])

    def fit(self):
        self.view.fit((0, 0, *self.image.size) if self.image else None)

    def open_reference(self):
        capture, rows = self.results[self.capture_index]
        frame = self.frames[capture.index]
        pad = self.shapes.get(self.selected)
        row = rows[self.selected] if pad is not None else {}
        label = f"{row['ref']} · площадка {row['index']}" if row else ''
        name = capture.path.name if capture.path else ''
        ReferenceDialog(self, frame, reference_image(frame), self.image, name, capture.matrix, pad=pad, label=label)

    def pick_pad(self, event):
        if self.image is None:
            return
        point = Point(self.view.world(event.x, event.y))
        tolerance = 3 / self.view.scale
        hits = []
        for i, geom in self.shapes.items():
            distance = geom.distance(point)
            key = f'{self.capture_index}.{i}'
            if distance <= tolerance and self.table.exists(key):
                hits.append((distance, geom.centroid.distance(point), i))
        if hits:
            key = f'{self.capture_index}.{min(hits)[2]}'
            self.table.selection_set(key)
            self.table.focus(key)
            self.table.see(key)
            self.zoom()

    def click_row(self, event):
        if self.table.identify_region(event.x, event.y) == 'cell' and self.table.identify_row(event.y):
            self.zoom()

    def zoom(self):
        self.select_row()
        if self.image and self.selected in self.shapes:
            self.view.fit(pad_closeup(self.shapes[self.selected]))
