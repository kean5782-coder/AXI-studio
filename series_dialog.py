# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Выбор годных плат и просмотр независимой проверки перед применением."""

import gc
import os
import stat
import tkinter as tk
from collections import Counter, defaultdict, deque
from functools import partial
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText

from pad_review import PadReview
from series_training import AutoRun, BoardRun, capture_name, photo_name, train_series
from training_session import SESSION_FILES
from views import SortableTable, measurement_tile, show_live_photo


def board_photos(root, name, *, single_position_folder=False):
    if not name or Path(name).name != name or name in ('.', '..') or any(c in name for c in ':*?'):
        raise ValueError('Введите только имя файла кадра.')
    def linked(info):
        return stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    paths, direct = [], []
    with os.scandir(root) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if linked(info):
                continue
            path = Path(entry.path)
            if stat.S_ISDIR(info.st_mode):
                candidate = path/name
                try:
                    info = candidate.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode) and not linked(info):
                    paths.append(candidate)
            elif single_position_folder and stat.S_ISREG(info.st_mode) and path.suffix.lower() in (
                    '.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'):
                direct.append(path)
    same_name = [p for p in direct if p.name.casefold() == name.casefold()]
    return sorted(paths + same_name if paths or same_name else direct)


class BoardPicker(simpledialog.Dialog):
    def __init__(self, parent, paths, title):
        self.paths = paths
        super().__init__(parent,title)

    def body(self, master):
        ttk.Label(master,text='Выберите платы для прогона. Несколько строк можно выделить с Ctrl или Shift.').pack(anchor='w')
        box = ttk.Frame(master)
        box.pack(fill='both',expand=True,pady=5)
        self.list = tk.Listbox(box,selectmode='extended',exportselection=False,width=60,height=min(18,len(self.paths)))
        scroll = ttk.Scrollbar(box,command=self.list.yview)
        self.list.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        self.list.pack(fill='both',expand=True)
        for p in self.paths:
            self.list.insert('end',photo_name(p))
        self.list.select_set(0,'end')
        ttk.Button(master,text='Выбрать все',command=lambda:self.list.select_set(0,'end')).pack(anchor='w')
        return self.list

    def validate(self):
        return bool(self.list.curselection())

    def apply(self):
        self.result = tuple(self.paths[i] for i in self.list.curselection())


class ComponentPicker(simpledialog.Dialog):
    def __init__(self, parent, plan, frames):
        self.plan, self.frames = plan, frames
        super().__init__(parent, 'Общее автообучение')

    def body(self, parent):
        ttk.Label(parent, text='Выберите компоненты. Ctrl и Shift меняют выделение.').pack(anchor='w')
        self.parts = SortableTable(parent, columns=('ref','frames','missing'), show='headings', selectmode='extended')
        for key, label, width in [('ref','Компонент',130), ('frames','Эталоны',320), ('missing','Без эталона, площадок',155)]:
            self.parts.heading(key, text=label)
            self.parts.column(key, width=width)
        scroll = ttk.Scrollbar(parent, command=self.parts.yview)
        self.parts.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.parts.pack(fill='both', expand=True, pady=4)
        for ref,(jobs,missing) in self.plan.items():
            names = dict.fromkeys(capture_name(self.frames[t['index']]) for t in jobs)
            self.parts.insert('', 'end', iid=ref, values=(ref, ', '.join(names) or '—', missing))
        select = lambda: self.parts.selection_set(self.parts.get_children())
        ttk.Button(parent, text='Выбрать все', command=select).pack(anchor='w')
        select()
        return self.parts

    def validate(self):
        refs = self.parts.selection()
        missing = [ref for ref in refs if self.plan[ref][1]]
        if not refs or missing:
            messagebox.showinfo('Общее автообучение', 'Добавьте и совместите недостающие эталоны для '+
                                ', '.join(missing) if missing else 'Выберите компоненты.', parent=self)
            return False
        self.folder = filedialog.askdirectory(parent=self, title='Годные платы · папка с подпапками плат')
        return bool(self.folder)

    def apply(self):
        self.result = [task for ref in self.parts.selection() for task in self.plan[ref][0]], self.folder


def choose_board_photos(parent, name, title):
    folder = filedialog.askdirectory(parent=parent,title=title)
    if not folder:
        return ()
    previous = parent.cget('cursor')
    parent.configure(cursor='watch')
    parent.update_idletasks()
    try:
        paths = board_photos(folder,name,single_position_folder=True)
    finally:
        parent.configure(cursor=previous)
    if not paths:
        messagebox.showinfo(title,f'В выбранной папке нет снимков кадра {name}.',parent=parent)
        return ()
    if len(paths)==1:
        return tuple(paths)
    return BoardPicker(parent,paths,title).result or ()


class SeriesDialog(tk.Toplevel):
    def __init__(self, parent, board, frame, ref, rules, filetypes, auto_light=False, *, auto_job=None, on_trained=None,
                 on_pad=None, check_only=False, restored=None, session_path=None, on_defer=None, pause=None,
                 resume_job=None, board_wide=False):
        super().__init__(parent)
        self.title(f'Обучение по серии плат · {ref}')
        self.transient(parent)
        self.geometry(f'{min(890, parent.winfo_screenwidth()-60)}x{min(700, parent.winfo_screenheight()-90)}')
        self.minsize(560, 420)
        self.board, self.frame, self.ref, self.rules = board, frame, ref, rules
        self.filetypes = filetypes
        self.folder = None
        self.result = self.preview = None
        self.files, self.saved, self.remove_ids = {}, {}, set()
        self.cancelled, self.events = Event(), Queue()
        self.running = False
        self.live_view = None
        self.on_trained = on_trained
        self.on_pad, self.check_only = on_pad, check_only
        self.board_wide = board_wide
        self.on_defer, self.session_path = on_defer, session_path
        self.pause, self.resume_job = pause, resume_job
        self.defer_path = self.pending_run = None
        self.review_pane = None
        self.protocol('WM_DELETE_WINDOW', self.request_close)
        self.bind('<Escape>', lambda event: self.request_close())

        body = ttk.Frame(self, padding=10)
        body.pack(fill='both', expand=True)
        self.editors = []
        if auto_job is not None or restored:
            self.title('Общее автообучение' if board_wide else f'{"Проверка серии" if check_only else "Автообучение компонента"} · {ref}')
            self.geometry(f'{min(1200,parent.winfo_screenwidth()-40)}x{min(750,parent.winfo_screenheight()-85)}')
            self.info = tk.StringVar(self, 'Чтение снимков…')
            ttk.Label(body, textvariable=self.info, wraplength=750).pack(anchor='w', pady=5)
            self.pages = ttk.Notebook(body)
            self.pages.pack(fill='both',expand=True)
            report_page = ttk.Frame(self.pages)
            self.pages.add(report_page,text='Исходный прогон' if check_only else 'Отчёт автообучения')
            self.report = ScrolledText(report_page, height=15, font=('Segoe UI', 9), wrap='word', state='disabled')
            self.report.pack(fill='both', expand=True)
            bar = ttk.Frame(body)
            bar.pack(side='bottom', fill='x', pady=4, before=self.pages)
            self.close_button = ttk.Button(bar, text='Отменить расчёт', command=self.close)
            self.close_button.pack(side='right')
            if not check_only and not restored:
                self.snapshots = deque(maxlen=1)
                self.live_view = tk.Canvas(report_page, background='#16191c', highlightthickness=0)
                self.report.pack_forget()
                self.live_view.pack(fill='both', expand=True)
                self.live_text = ttk.Label(report_page, text='Подготовка снимков', anchor='w')
                self.live_text.pack(fill='x', before=self.live_view, padx=5)
                self.work_bar = ttk.Progressbar(bar, maximum=100, mode='indeterminate')
                self.work_bar.pack(side='left', fill='x', expand=True, padx=8)
                self.percent = ttk.Label(bar, text='Загрузка', width=9)
                self.percent.pack(side='left')
                self.work_bar.start()
            if on_defer:
                self.defer_button = ttk.Button(bar, text='Отложить…', command=self.defer)
                self.defer_button.pack(side='right', padx=5)
            self.grab_set()
            if restored:
                sessions, state = restored
                self.write_report(state['report'])
                self.show_review(sessions, state['view'])
                if state['report_open']:
                    self.pages.select(report_page)
                self.info.set(state['info'])
            else:
                self.run_worker(auto_job)
            return
        counts = Counter(r.get('pad_method','paste') for r in rules.values())
        ttk.Label(body, text=f"{ref} · по яркости {counts['paste']}, по границе {counts['edge']}, ROI {counts['roi']}").pack(anchor='w')
        ttk.Label(body, text='Для обучения выберите проверенные годные платы. Для контроля добавьте другие платы с тем же кадром.',
                  wraplength=750).pack(anchor='w', pady=(2, 6))
        bar = ttk.Frame(body)
        bar.pack(fill='x')
        def action(parent, text, command):
            widget = ttk.Button(parent, text=text, command=command)
            widget.pack(side='left', padx=(0, 4), pady=2)
            self.editors.append(widget)
        action(bar, 'Обучающие снимки…', lambda: self.choose('Обучение'))
        action(bar, 'Контрольные снимки…', lambda: self.choose('Контроль'))
        action(bar, 'Из папок плат…', self.choose_folders)
        self.auto_light = tk.BooleanVar(self, auto_light)
        light = ttk.Checkbutton(body, text='Подбирать экспозицию по основному эталону', variable=self.auto_light,
                                command=self.invalidate)
        light.pack(anchor='w')
        self.editors.append(light)
        wrap = ttk.Frame(body)
        wrap.pack(fill='both', expand=True, pady=3)
        self.table = SortableTable(wrap, columns=('role','name'), show='headings', height=6, selectmode='extended')
        for key, title, width in [('role','Назначение',145), ('name','Плата / снимок',390)]:
            self.table.heading(key, text=title)
            self.table.column(key, width=width, stretch=key == 'name')
        scroll = ttk.Scrollbar(wrap, command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right', fill='y')
        self.table.pack(fill='both', expand=True)
        for example in frame.get('examples', ()):
            if (example['contours'].keys() | set(example['roi'])) & rules.keys():
                iid = self.table.insert('', 'end', values=('В рецепте', example['name']))
                self.saved[iid] = example['id']
        roles = ttk.Frame(body)
        roles.pack(fill='x')
        action(roles, 'В обучение', lambda: self.set_role('Обучение'))
        action(roles, 'В контроль', lambda: self.set_role('Контроль'))
        action(roles, 'Убрать', self.remove)
        self.info = tk.StringVar(self, 'Добавьте снимки или выберите их назначение в списке.')
        ttk.Label(body, textvariable=self.info, wraplength=750).pack(anchor='w', pady=(6, 1))
        self.report = ScrolledText(body, height=9, font=('Segoe UI', 9), wrap='word', state='disabled')
        self.report.pack(fill='both', expand=True, pady=(0, 5))
        bottom = ttk.Frame(body)
        bottom.pack(fill='x')
        self.run_button = ttk.Button(bottom, text='Рассчитать и проверить', command=self.start)
        self.editors.append(self.run_button)
        self.run_button.pack(side='left')
        ttk.Button(bottom, text='Закрыть', command=self.close).pack(side='right')
        self.apply_button = ttk.Button(bottom, text='Применить', command=self.apply, state='disabled')
        self.apply_button.pack(side='right', padx=5)
        self.grab_set()

    def write_report(self, text):
        self.report.configure(state='normal')
        self.report.delete('1.0', 'end')
        self.report.insert('end', text)
        self.report.configure(state='disabled')

    def show_review(self, sessions, view=None):
        self.review_pane = PadReview(self.pages, self, sessions, self.on_pad, view)
        self.pages.insert(0, self.review_pane, text='Досмотр площадок')
        self.pages.select(self.review_pane)
        self.close_button.configure(text='Завершить')

    def request_close(self):
        if self.defer_path:
            return
        if self.on_defer and (self.review_pane or self.running or self.pending_run):
            answer = messagebox.askyesnocancel('Автообучение', 'Отложить сеанс перед закрытием?\n'
                        '«Да» сохранит его для продолжения. «Нет» закроет это окно.', parent=self)
            if answer is None:
                return
            if answer:
                self.defer()
                return
        self.close()

    def defer(self):
        if self.defer_path:
            return
        path = self.session_path or filedialog.asksaveasfilename(parent=self, title='Отложить автообучение',
                    initialfile='Автообучение.axitrain', defaultextension='.axitrain', filetypes=SESSION_FILES)
        if not path:
            return
        if Path(path).suffix.lower() != '.axitrain':
            messagebox.showerror('Автообучение', 'Укажите файл сеанса с расширением .axitrain.', parent=self)
            return
        self.defer_path = Path(path)
        if self.running:
            if self.pause is not None and self.review_pane is None:
                self.pause.set()
            self.defer_button.state(['disabled'])
            self.close_button.state(['disabled'])
            self.info.set('Сеанс будет сохранён после текущего компонента.' if self.board_wide else
                          'Сеанс будет сохранён по завершении текущего этапа.')
        else:
            self.finish_defer()

    def finish_defer(self):
        if self.defer_path is None:
            return
        path, self.defer_path = self.defer_path, None
        self.close_button.state(['!disabled'])
        if self.review_pane is None and self.pending_run is None:
            self.defer_button.state(['disabled'])
            self.info.set(self.info.get() + ' Сохранять нечего.')
            return
        self.defer_button.state(['!disabled'])
        info = self.info.get()
        if self.pending_run:
            sessions, state = self.pending_run.report.sessions, None
        else:
            sessions = self.review_pane.sessions
            state = dict(view=self.review_pane.snapshot(), report=self.report.get('1.0', 'end-1c'),
                         info=info, check_only=self.check_only, report_open=self.pages.select() != str(self.review_pane))
        self.configure(cursor='watch')
        self.info.set('Сохранение сеанса автообучения…')
        self.update_idletasks()
        try:
            self.on_defer(path, sessions, state, self.pending_run)
        except (OSError, ValueError, TypeError) as error:
            self.session_path = None
            self.info.set(info)
            messagebox.showerror('Сохранение сеанса', str(error), parent=self)
        else:
            self.close()
        finally:
            if self.winfo_exists():
                self.configure(cursor='')

    def resume_calculation(self):
        run, self.pending_run = self.pending_run, None
        self.pause.clear()
        self.close_button.configure(text='Отменить расчёт', command=self.close)
        self.run_worker(partial(self.resume_job, run))

    def training_folder(self, name):
        return choose_board_photos(self,name,'Обучающие платы · '+name)

    def invalidate(self):
        self.table.refresh_sort()
        self.preview = None
        self.apply_button.state(['disabled'])
        self.write_report('')
        self.info.set('Нажмите «Рассчитать и проверить».')

    def add_paths(self, paths, role):
        if not paths:
            return
        known = {path: iid for iid, path in self.files.items()}
        for path in map(Path, paths):
            iid = known.get(path)
            if iid is None:
                iid = self.table.insert('', 'end', values=(role, photo_name(path)))
                self.files[iid] = path
                known[path] = iid
            elif role != 'Выберите роль':
                self.table.set(iid, 'role', role)
        self.invalidate()

    def choose(self, role):
        paths = filedialog.askopenfilenames(parent=self, initialdir=self.folder, filetypes=self.filetypes,
                                            title=f'{role} · снимки этой позиции')
        if paths:
            self.folder = str(Path(paths[0]).parent)
            self.add_paths(paths, role)

    def choose_folders(self):
        root = filedialog.askdirectory(parent=self, initialdir=self.folder, title='Папка, внутри которой лежат папки плат')
        if not root:
            return
        name = simpledialog.askstring('Кадр', 'Имя файла в каждой папке платы', parent=self,
                                      initialvalue=Path(self.frame['name'].split(' (')[0]).name)
        if not name:
            return
        try:
            paths = board_photos(root, name)
        except (OSError, ValueError) as error:
            messagebox.showerror('Папки плат', str(error), parent=self)
            return
        self.folder = root
        self.add_paths(sorted(paths), 'Выберите роль')
        self.info.set(f'Найдено снимков {len(paths)}. Выделите строки и назначьте обучение или контроль.')

    def set_role(self, role):
        for iid in self.table.selection():
            if iid in self.files:
                self.table.set(iid, 'role', role)
            elif iid in self.saved and role == 'Обучение':
                self.remove_ids.discard(self.saved[iid])
                self.table.set(iid, 'role', 'В рецепте')
        self.invalidate()

    def remove(self):
        for iid in self.table.selection():
            if iid in self.files:
                del self.files[iid]
                self.table.delete(iid)
            else:
                self.remove_ids.add(self.saved[iid])
                self.table.set(iid, 'role', 'Будет убран')
        self.invalidate()

    def start(self):
        if self.running:
            return
        train = [p for i, p in self.files.items() if self.table.set(i, 'role') == 'Обучение']
        control = [p for i, p in self.files.items() if self.table.set(i, 'role') == 'Контроль']
        if not train and not control and not self.remove_ids:
            self.info.set('Назначьте снимкам обучение или контроль.')
            return
        self.invalidate()
        auto_light = self.auto_light.get()
        self.run_worker(partial(train_series, self.board, self.frame, self.ref, self.rules, train, control,
                                auto_light=auto_light, remove_ids=frozenset(self.remove_ids)))

    def run_worker(self, job, finished=None):
        self.running = True
        self.finished = finished
        for widget in self.editors:
            widget.state(['disabled'])
        # Finalizers of previously closed Tk dialogs must run on the UI thread.
        gc.collect()
        cancelled, events = self.cancelled, self.events
        def progress(message):
            if cancelled.is_set():
                raise InterruptedError()
            events.put(('progress', message))
        last_preview = 0.
        def observe(fraction, label, photo, bounds=None, paths=()):
            nonlocal last_preview
            if cancelled.is_set():
                raise InterruptedError()
            now = monotonic()
            if now-last_preview < .10:
                return
            last_preview = now
            self.snapshots.append((fraction, label, measurement_tile(photo, bounds, paths)))
        live = self.live_view is not None and finished is None
        def work():
            try:
                result = job(progress=progress, observe=observe) if live else job(progress=progress)
            except Exception as error:
                events.put(('error', str(error)))
            else:
                events.put(('done', result))
        Thread(target=work, daemon=True).start()
        self.poll_id = self.after(80, self.poll)

    def poll(self):
        if self.live_view is not None and self.snapshots:
            fraction, label, photo = self.snapshots.pop()
            self.live_image = show_live_photo(self.live_view, photo)
            if str(self.work_bar.cget('mode')) == 'indeterminate':
                self.work_bar.stop()
                self.work_bar.configure(mode='determinate', value=0)
            percent = max(int(self.work_bar['value']), min(99,int(100*fraction)))
            self.work_bar.configure(value=percent)
            self.percent.configure(text=f'{percent} %')
            self.live_text.configure(text=label)
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == 'progress':
                    self.info.set(f'Сохранение после этапа · {value}' if self.defer_path else value)
                    continue
                self.running = False
                for widget in self.editors:
                    widget.state(['!disabled'])
                if self.on_trained:
                    self.close_button.configure(text='Завершить' if self.review_pane else 'Закрыть')
                if self.finished:
                    finished, self.finished = self.finished, None
                    self.info.set('Проверка завершена.' if kind == 'done' else 'Проверка прервана.')
                    finished(value if kind == 'done' else None, value if kind == 'error' else None)
                    self.finish_defer()
                    return
                if isinstance(value, (AutoRun, BoardRun)):
                    self.pending_run = value
                    self.info.set('Расчёт приостановлен. Завершённые этапы сохранены в памяти.')
                    self.close_button.configure(text='Продолжить расчёт', command=self.resume_calculation)
                    self.finish_defer()
                    return
                if self.live_view is not None:
                    if str(self.work_bar.cget('mode')) == 'indeterminate':
                        self.work_bar.stop()
                        self.work_bar.configure(mode='determinate', value=0)
                    self.live_view.destroy()
                    self.live_view = self.live_image = None
                    self.snapshots.clear()
                    self.report.pack(fill='both', expand=True)
                    self.live_text.destroy()
                    if kind == 'done':
                        self.work_bar.configure(value=100)
                        self.percent.configure(text='100 %')
                if kind == 'error':
                    self.info.set('Расчёт прерван.')
                    self.write_report(value)
                    if self.on_defer:
                        self.defer_button.state(['disabled'])
                    self.finish_defer()
                    return
                self.preview = value
                if self.on_trained:
                    if self.check_only:
                        self.info.set(f'Проверен действующий рецепт · снимков {len(value.checks)}.')
                    elif value.profiles:
                        self.on_trained(value)
                        self.info.set(f'Автообучение применено · профилей {len(value.profiles)}, изменено правил {value.updated}.')
                    else:
                        self.info.set('Автообучение не принято. Причины приведены ниже.')
                else:
                    self.info.set(f'Добавлено образцов площадок {value.added}, убрано {value.removed}. Контрольных плат {len(value.checks)}.')
                lines = []
                frequent = Counter()
                reasons = defaultdict(Counter)
                if self.on_trained and value.checks and not self.check_only:
                    total = sum(c['total'] for c in value.checks)
                    before = sum(c['total']-c['before'] for c in value.checks)
                    after = sum(c['total']-c['after'] for c in value.checks)
                    label = 'Срабатывания'
                    if any(c['measured'] < c['total'] or c['before_measured'] < c['total'] for c in value.checks):
                        label += ' и площадки без результата'
                    lines.append(f'{label} на контрольных платах · до {before}, после отбора {after} из {total} проверок.\n')
                for check in value.checks:
                    if 'candidate_after' in check:
                        lines.append(f"{check['name']} · в допуске до {check['before']}, "
                                     f"со всеми предложениями {check['candidate_after']}, после отбора {check['after']} из {check['total']}.")
                    elif self.check_only:
                        lines.append(f"{check['name']} · в допуске {check['after']} из {check['total']}.")
                    else:
                        lines.append(f"{check['name']} · в допуске до {check['before']}, после {check['after']} из {check['total']}.")
                    for n, reason in check['failures'].items():
                        frequent[n] += 1
                        reasons[n][reason] += 1
                if not value.checks:
                    lines.append('Независимая проверка не выполнена.')
                if frequent:
                    lines.append('\nПлощадки для досмотра · количество контрольных плат')
                    for n, count in frequent.most_common():
                        details = ' / '.join(f'{why} ({qty})' for why, qty in reasons[n].most_common())
                        lines.append(f'№ {n} · {count} · {details}')
                if value.review:
                    lines.append('\nПлощадки, для которых оставлены исходные настройки')
                    lines.extend(f'{pin} · {reason}' for pin, reason in value.review.items())
                self.write_report('\n'.join([*lines, '', *value.messages]))
                if self.on_pad and value.sessions:
                    self.show_review(value.sessions)
                elif self.on_defer:
                    self.defer_button.state(['disabled'])
                if not self.on_trained and (value.added or value.removed):
                    self.apply_button.state(['!disabled'])
                self.finish_defer()
                return
        except Empty:
            self.poll_id = self.after(80, self.poll)

    def apply(self):
        if self.preview is not None and (self.preview.added or self.preview.removed):
            self.result = self.preview
            self.close()

    def close(self):
        self.cancelled.set()
        if self.running:
            self.after_cancel(self.poll_id)
        self.destroy()
