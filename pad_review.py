# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Досмотр площадки и проверка ручных настроек на серии плат."""

import math
import tkinter as tk
from collections import Counter
from functools import partial
from tkinter import filedialog, simpledialog, ttk

from shapely.affinity import affine_transform
from shapely.geometry import Point, mapping, shape

from cad import inverse
from contacts import PAD_METHODS, VOID_METHODS, contact_rule, crop_bounds, raster
from inspection import checked_polygon
from review_series import uses_parameter
from series_training import capture_name, retrain_review_pad, selected_training
from training import inspection_field, numbered_pins, pad_geometry
from views import SELECT, SortableTable, Viewport, draw_measurement, metric_text


def outline_bounds(outline, matrix):
    x, y, r, b = affine_transform(outline, matrix).bounds
    margin = max(4., max(r-x, b-y)*.55)
    return x-margin, y-margin, r+margin, b+margin


class OutlineDialog(simpledialog.Dialog):
    def __init__(self, parent, title, image, matrix, frame, outline, gerber, bounds=None):
        self.image, self.matrix = image, matrix
        self.outline, self.gerber = outline, gerber
        self.bounds = bounds or outline_bounds(outline, matrix)
        self.field = inspection_field(frame, image.size, matrix)
        self.points = []
        super().__init__(parent, title)

    def body(self, master):
        bar = ttk.Frame(master)
        bar.pack(fill='x', pady=4)
        self.mode = tk.StringVar(self, 'Круг')
        for label in ('Круг', 'По вершинам', 'Контур Gerber'):
            button = ttk.Radiobutton(bar, text=label, value=label, variable=self.mode, command=self.begin)
            button.pack(side='left', padx=4)
            if label == 'Контур Gerber' and self.gerber is None:
                button.state(['disabled'])
        self.back = ttk.Button(bar, text='Убрать вершину', command=self.undo_point)
        self.back.pack(side='right')
        self.view = Viewport(master, self.draw)
        self.view.configure(width=min(740, self.winfo_screenwidth()-80),
                            height=min(440, self.winfo_screenheight()-220), cursor='crosshair')
        self.view.pack(fill='both', expand=True)
        self.view.fit(self.bounds)
        self.hint = ttk.Label(master, padding=(2,5), wraplength=self.view.cget('width'))
        self.hint.pack(fill='x')
        self.view.bind('<ButtonPress-1>', self.press)
        self.view.bind('<B1-Motion>', self.drag)
        self.view.bind('<ButtonRelease-1>', self.drag)
        self.bind('<BackSpace>', self.undo_point)
        self.begin()
        return self.view

    def buttonbox(self):
        bar = ttk.Frame(self, padding=(6,0,6,6))
        bar.pack(fill='x')
        ttk.Button(bar, text='Отмена', command=self.cancel).pack(side='right')
        ttk.Button(bar, text='Готово', command=self.ok).pack(side='right', padx=4)
        self.bind('<Return>', self.ok)
        self.bind('<Escape>', self.cancel)

    def begin(self):
        self.points.clear()
        mode = self.mode.get()
        hints = {'Круг':'Протяните мышью от центра контакта до его края.',
                 'По вершинам':'Щёлкните вершины по порядку. Enter завершает контур.',
                 'Контур Gerber':'Нажмите «Готово», чтобы взять исходный контур площадки из Gerber.'}
        self.hint.configure(text=hints[mode] + ' Исходный контур показан пунктиром.')
        self.back.state(['!disabled'] if mode == 'По вершинам' else ['disabled'])
        self.view.refresh()

    def press(self, event):
        point = self.view.world(event.x, event.y)
        if self.mode.get() == 'Круг':
            self.points[:] = [point, point]
        elif self.mode.get() == 'По вершинам':
            self.points.append(point)
        self.view.focus_set()
        self.view.refresh()

    def drag(self, event):
        if self.mode.get() == 'Круг' and self.points:
            self.points[1] = self.view.world(event.x, event.y)
            self.view.refresh()

    def undo_point(self, _event=None):
        if self.mode.get() == 'По вершинам' and self.points:
            self.points.pop()
            self.view.refresh()

    def draw(self, view):
        view.raster(self.image)
        view.outline(self.outline, SELECT, self.matrix, width=1, dash=(4,3))
        if self.mode.get() == 'Контур Gerber':
            view.outline(self.gerber, SELECT, self.matrix, width=2)
        elif self.points:
            pts = [view.screen(p) for p in self.points]
            if self.mode.get() == 'Круг':
                x, y = pts[0]
                r = math.dist(*pts)
                view.create_oval(x-r,y-r,x+r,y+r, outline=SELECT, width=2)
            else:
                if len(pts) > 1:
                    view.create_line(*pts, fill=SELECT, width=2)
                    view.create_line(pts[-1],pts[0], fill=SELECT, dash=(3,3))
                for x,y in pts:
                    view.create_oval(x-3,y-3,x+3,y+3, fill=SELECT, outline='')

    def validate(self):
        try:
            outline = self.gerber
            if self.mode.get() != 'Контур Gerber':
                if self.mode.get() == 'Круг':
                    if len(self.points) != 2 or self.points[0] == self.points[1]:
                        raise ValueError('Укажите центр и край круга.')
                    pixels = Point(self.points[0]).buffer(math.dist(*self.points), quad_segs=32)
                else:
                    pixels = shape(checked_polygon(self.points))
                outline = affine_transform(pixels, inverse(self.matrix))
            if not self.field.contains_properly(outline):
                raise ValueError('Контур должен целиком помещаться в эталон и выбранный снимок.')
            pixels = affine_transform(outline, self.matrix)
            if raster(pixels, crop_bounds(pixels, *self.image.size)).sum() < 9:
                raise ValueError('Для площадки нужно не менее 9 пикселей.')
        except ValueError as error:
            self.hint.configure(text=str(error))
            return False
        self.result = mapping(outline)
        return True


class PadReview(ttk.Frame):
    def __init__(self, parent, dialog, sessions, apply_pad, saved=None):
        super().__init__(parent, padding=6)
        self.dialog, self.sessions, self.apply_pad = dialog, sessions, apply_pad
        self.indices = list(sessions)
        self.pin = self.trial = self.draft = None
        self.revision = 0
        self.loading = False
        self.bulk_key = tk.StringVar(self)
        self.field_names = {'pad_method':'Режим площадки', 'void_method':'Поиск пустот', 'bga':'Контакт BGA'}
        self.field_pages = {}
        self.rowconfigure(1, weight=1)
        self.columnconfigure(1, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0,column=0,columnspan=3,sticky='ew',pady=(0,5))
        ttk.Label(top,text='Профиль').pack(side='left')
        self.profile = ttk.Combobox(top,state='readonly',width=28,
                                    values=[(f'{s.ref} · ' if dialog.board_wide else '') + s.frame['name']
                                            for s in sessions.values()])
        self.profile.pack(side='left',padx=5)
        self.profile.bind('<<ComboboxSelected>>',self.select_profile)
        self.summary = ttk.Label(top)
        self.summary.pack(side='left',padx=8)

        left = ttk.Frame(self)
        left.grid(row=1,column=0,sticky='nsw',padx=(0,7))
        self.only = tk.BooleanVar(self,True)
        ttk.Checkbutton(left,text='Только для досмотра',variable=self.only,
                        command=self.fill_pads).pack(anchor='w',pady=(0,3))
        self.pads = self.table(left, [('№',38),('Сраб.',41),('Успех',49),('Причина',110)], expand=True)
        self.pads.bind('<<TreeviewSelect>>',self.select_pad)
        self.issue = ttk.Label(left,wraplength=228,justify='left')
        self.issue.pack(fill='x',pady=5)

        center = ttk.Frame(self)
        center.grid(row=1,column=1,sticky='nsew')
        self.overlays = tk.BooleanVar(self,True)
        caption = ttk.Frame(center)
        caption.pack(fill='x')
        self.photo_title = ttk.Label(caption)
        self.photo_title.pack(side='left')
        ttk.Checkbutton(caption,text='Контуры',variable=self.overlays,
                        command=lambda:self.view.refresh()).pack(side='right')
        self.view = Viewport(center,self.draw)
        self.view.pack(fill='both',expand=True)
        ttk.Label(center,text='Оранжевый — заданный контур, бирюзовый — измеренный. Розовый — пустоты, красный — отличия ROI.',
                  wraplength=400,justify='left').pack(fill='x',pady=(3,0))
        self.metrics = ttk.Label(center,wraplength=440,justify='left')
        self.metrics.pack(fill='x',pady=4)
        center.bind('<Configure>',lambda e:self.metrics.configure(wraplength=max(160,e.width-8)))
        self.boards = self.table(center,[('Плата',150),('До правки',96),('После правки',96)],height=5)
        self.boards.bind('<<TreeviewSelect>>',self.select_photo)

        right = ttk.Frame(self)
        right.grid(row=1,column=2,sticky='nsew',padx=(8,0))
        self.pad_title = ttk.Label(right,font=('Segoe UI',10,'bold'))
        self.pad_title.pack(anchor='w')
        self.outline_button = ttk.Button(right,text='Изменить контур основы…',command=self.edit_outline)
        self.outline_button.pack(fill='x',pady=(3,0))
        self.method = tk.StringVar(self)
        self.combo(right,self.method,PAD_METHODS,'pad_method')
        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill='x',pady=5)
        self.values, self.scales, self.inputs = {}, {}, {}
        self.limits = self.page('Припой')
        self.fields(self.limits, [('fill_min','Заполнение ≥ %',0,200),('fill_max','Заполнение ≤ %',0,200),
                    ('threshold','Порог припоя',0,255),('paste_edge','Граница припоя',1,255),('overlap_min','Совпадение ≥ %',0,100),
                    ('shift_max','Смещение ≤ %',0,150),('bridge_max','Перемычка ≤ %',0,100),
                    ('round_min','Округлость ≥ %',0,100)])
        self.bga = tk.BooleanVar(self)
        bga_button = ttk.Checkbutton(self.limits,text='Контакт BGA',variable=self.bga,command=lambda:self.changed('bga'))
        bga_button.grid(columnspan=3,sticky='w')
        self.field_pages['bga'] = self.limits
        self.bind_parameter(bga_button,'bga')
        self.voids = self.page('Пустоты')
        self.void_method = tk.StringVar(self)
        methods = ttk.Frame(self.voids)
        methods.grid(row=0,column=0,columnspan=3,sticky='ew')
        self.combo(methods,self.void_method,VOID_METHODS,'void_method')
        self.field_pages['void_method'] = self.voids
        self.fields(self.voids,[('void_max','Суммарно ≤ %',0,100),('single_void_max','Крупнейшая ≤ % ¹',0,100),
                    ('void_threshold','Яркость от',0,255),('void_high','Яркость до',0,255),
                    ('void_contrast','Контраст к припою ¹',-255,255),('void_edge','Порог границы',1,255),
                    ('min_void_pixels','Мин. пятно, пикс.',1,100),('void_margin','Отступ, пикс.',1,30)],start=1)
        ttk.Label(self.voids,text='¹ Пустое поле отключает параметр. Контраст к припою заменяет нижнюю границу яркости.',
                  wraplength=270).grid(columnspan=3,sticky='w')
        self.roi = self.page('ROI')
        self.fields(self.roi,[('roi_delta','Разница яркости ≤',0,255),('roi_min','Совпадение ≥ %',0,100)])
        self.tabs.bind('<<NotebookTabChanged>>',lambda _:self.tabs.after_idle(self.fit_settings))
        self.bulk_button = ttk.Button(right,command=self.apply_parameter)
        self.bulk_button.pack(fill='x',pady=(0,2))
        self.bulk_key.trace_add('write',self.bulk_state)
        single = ttk.Frame(right)
        single.pack(fill='x',pady=(6,2))
        self.check_button = ttk.Button(single,text='Проверить на серии',command=self.check)
        self.check_button.pack(side='left',fill='x',expand=True,padx=(0,3))
        ttk.Button(single,text='Сбросить правку',command=self.reset).pack(side='left',fill='x',expand=True)
        self.apply_button = ttk.Button(right,text='Применить проверенную правку',command=self.apply)
        self.apply_button.pack(fill='x',pady=2)
        ttk.Separator(right).pack(fill='x',pady=8)
        self.train_button = ttk.Button(right,text='Дообучить эту площадку',command=self.train)
        self.train_button.pack(fill='x')
        self.sources = ttk.Menubutton(right,text='Обучающие снимки…')
        self.sources.pack(fill='x',pady=2)
        menu = tk.Menu(self.sources,tearoff=False)
        menu.add_command(label='Добавить файлы…',command=self.choose_training)
        menu.add_command(label='Добавить из папок плат…',command=lambda:self.choose_training(folder=True))
        menu.add_command(label='Очистить список',command=lambda:self.set_training(()))
        self.sources.configure(menu=menu)
        self.training_label = ttk.Label(right)
        self.training_label.pack(anchor='w')
        self.outcome = ttk.Label(self,justify='left')
        self.outcome.grid(row=2,column=0,columnspan=3,sticky='ew',pady=(4,0))
        self.bind('<Configure>',lambda e:self.outcome.configure(wraplength=max(250,e.width-16)))
        if saved:
            self.only.set(saved['only'])
            self.overlays.set(saved['overlays'])
        self.profile.current(self.indices.index(saved['profile']) if saved else 0)
        self.select_profile(keep=saved['pin'] if saved else None)
        if saved and self.pin:
            self.restore_edits(saved)

    def snapshot(self):
        selection = self.boards.selection()
        return dict(profile=self.index, pin=self.pin, photo=int(selection[0]) if selection else 0,
                    only=self.only.get(), overlays=self.overlays.get(), tab=self.tabs.index('current'),
                    method=self.field_value('pad_method'), void_method=self.field_value('void_method'), bga=self.bga.get(),
                    fields={key:var.get() for key,var in self.values.items()}, parameter=self.bulk_key.get(),
                    previous=self.previous_statuses, draft=self.draft, trial=self.trial, outcome=self.outcome.cget('text'))

    def restore_edits(self, saved):
        self.previous_statuses, self.draft, self.trial = saved['previous'], saved['draft'], saved['trial']
        self.loading = True
        try:
            self.method.set(PAD_METHODS[saved['method']])
            self.void_method.set(VOID_METHODS[saved['void_method']])
            self.bga.set(saved['bga'])
            for key, value in saved['fields'].items():
                self.values[key].set(value)
        finally:
            self.loading = False
        self.mode_tabs()
        self.tabs.select(saved['tab'])
        self.bulk_key.set(saved['parameter'])
        self.fill_boards()
        iid = str(saved['photo'])
        self.boards.selection_set(iid)
        self.boards.see(iid)
        self.select_photo()
        self.outcome.configure(text=saved['outcome'])
        self.actions()

    @staticmethod
    def table(parent, columns, *, height=12, expand=False):
        wrap = ttk.Frame(parent)
        wrap.pack(fill='both' if expand else 'x', expand=expand)
        table = SortableTable(wrap,columns=[n for n,_ in columns],show='headings',selectmode='browse',height=height)
        for name,width in columns:
            table.heading(name,text=name)
            table.column(name,width=width,minwidth=min(35,width),stretch=name==columns[-1][0])
        scroll=ttk.Scrollbar(wrap,command=table.yview)
        table.configure(yscrollcommand=scroll.set)
        scroll.pack(side='right',fill='y')
        table.pack(side='left',fill='both',expand=True)
        return table

    def bind_parameter(self, widget, key):
        def select(_):
            if self.pin and not self.loading and not widget.instate(['disabled']):
                self.bulk_key.set(key)
        widget.bind('<FocusIn>',select,add='+')
        widget.bind('<ButtonPress-1>',select,add='+')

    def combo(self, parent, variable, options, key):
        box = ttk.Combobox(parent,state='readonly',textvariable=variable,values=list(options.values()))
        box.pack(fill='x',pady=3)
        self.bind_parameter(box,key)
        variable.trace_add('write',lambda *_:self.changed(key))

    def page(self, name):
        panel = ttk.Frame(self.tabs,padding=5)
        self.tabs.add(panel,text=name)
        panel.columnconfigure(1,weight=1)
        return panel

    def fit_settings(self):
        selected = self.tabs.select()
        if selected:
            height = self.tabs.nametowidget(selected).winfo_reqheight()
            if height > 1:
                self.tabs.configure(height=height)
        self.bulk_state()

    def fields(self, parent, items, start=0):
        for i,(key,label,lo,hi) in enumerate(items,start):
            text, pos = tk.StringVar(self), tk.DoubleVar(self,lo)
            self.values[key], self.scales[key] = text, pos
            self.field_names[key] = label.removesuffix(' ¹')
            self.field_pages[key] = parent
            selector = ttk.Radiobutton(parent,text=label,value=key,variable=self.bulk_key)
            selector.grid(row=i,column=0,sticky='w')
            integer = key in ('threshold','paste_edge','roi_delta','void_threshold','void_high','void_edge','void_margin','min_void_pixels')
            def slide(v, var=text, integer=integer):
                var.set(f'{round(float(v))}' if integer else f'{float(v):.1f}')
            slider = ttk.Scale(parent,from_=lo,to=hi,variable=pos,command=slide,length=85)
            slider.grid(row=i,column=1,sticky='ew',padx=4,pady=3)
            entry = ttk.Entry(parent,width=7,textvariable=text)
            entry.grid(row=i,column=2)
            self.inputs[key] = (slider,entry,selector)
            self.bind_parameter(slider,key)
            self.bind_parameter(entry,key)
            def typed(*_, var=text,pos=pos,lo=lo,hi=hi,key=key):
                try:
                    pos.set(min(hi,max(lo,float(var.get().replace(',','.')))))
                except ValueError:
                    pos.set(lo)
                self.changed(key)
            text.trace_add('write',typed)

    def load_form(self, rule):
        self.loading = True
        try:
            self.method.set(PAD_METHODS[rule['pad_method']])
            self.void_method.set(VOID_METHODS[rule['void_method']])
            self.bga.set(rule['bga'])
            for k,var in self.values.items():
                value = rule.get(k)
                var.set('' if value is None else str(value).removesuffix('.0'))
        finally:
            self.loading = False
        self.mode_tabs()

    def mode_tabs(self):
        roi = self.method.get()==PAD_METHODS['roi']
        if roi:
            self.tabs.tab(self.roi,state='normal')
            self.tabs.select(self.roi)
        else:
            self.tabs.tab(self.limits,state='normal')
            if self.tabs.select()==str(self.roi):
                self.tabs.select(self.limits)
        self.tabs.tab(self.roi,state='normal' if roi else 'disabled')
        for p in (self.limits,self.voids):
            self.tabs.tab(p,state='disabled' if roi else 'normal')
        modes = dict(pad_method=self.field_value('pad_method'), void_method=self.field_value('void_method'),
                     bga=self.bga.get(), void_contrast=self.field_value('void_contrast'))
        for key,widgets in self.inputs.items():
            state = ['!disabled'] if uses_parameter(modes,key) else ['disabled']
            for widget in widgets:
                widget.state(state)

    def field_value(self, key):
        if key == 'bga':
            return self.bga.get()
        if key in ('pad_method','void_method'):
            options, variable = (PAD_METHODS,self.method) if key=='pad_method' else (VOID_METHODS,self.void_method)
            return next(k for k,v in options.items() if v == variable.get())
        value = self.values[key].get().strip().replace(',','.')
        return None if key == 'void_contrast' and not value else value

    def form_rule(self):
        frame = self.draft or self.session.frame
        data = contact_rule(**frame['rules'].get(self.pin,self.session.defaults[self.pin]))
        data['pad_method'] = self.field_value('pad_method')
        roi = data['pad_method']=='roi'
        if not roi:
            data.update(bga=self.bga.get(),void_method=self.field_value('void_method'))
        for k in self.values:
            if k.startswith('roi_')!=roi or self.inputs[k][1].instate(['disabled']):
                continue
            data[k] = self.field_value(k)
        return contact_rule(**data)

    def select_profile(self, _event=None, *, keep=None):
        self.index = self.indices[self.profile.current()]
        self.session = self.sessions[self.index]
        self.previous_statuses = None
        self.pin = self.trial = self.draft = None
        self.revision += 1
        self.numbers = {k:n for n,k in numbered_pins(self.session.board,self.session.frame,self.session.ref)
                        if k in self.session.defaults}
        self.training_count()
        self.fill_pads(keep=keep)

    def fill_pads(self, keep=None):
        failures = {k:Counter() for k in self.numbers}
        for photo in self.session.photos:
            for k,row in photo.rows.items():
                if k in failures and row['status']!='В допуске':
                    failures[k][', '.join(row.get('reasons') or [row['status']])] += 1
        self.counts = {k:sum(v.values()) for k,v in failures.items()}
        total = self.session.expected_controls or len(self.session.photos)
        threshold = f' · порог автообучения {self.session.min_success:g} %' if self.session.min_success is not None else ''
        self.summary.configure(text=f'Измерено плат {len(self.session.photos)} из {total} · срабатываний {sum(self.counts.values())}{threshold}')
        notes = self.session.notes
        if not any(self.counts.values()) and not notes:
            self.only.set(False)
        previous = keep or self.pin
        self.pads.delete(*self.pads.get_children())
        for k in sorted(self.numbers,key=lambda k:(-self.counts[k],self.numbers[k])):
            n = self.numbers[k]
            if self.only.get() and not (self.counts[k] or n in notes or k==keep):
                continue
            reason = ' / '.join(failures[k]) or ('Оставлена исходная' if n in notes else '')
            good = len(self.session.photos)-self.counts[k]
            percent = f'{100*good/total:.1f}'.removesuffix('.0')
            self.pads.insert('','end',iid=k,values=(n,self.counts[k],f'{percent} %',reason))
        self.pads.refresh_sort()
        choices = self.pads.get_children()
        if choices:
            pin = previous if previous in choices else choices[0]
            self.pads.selection_set(pin)
            self.pads.see(pin)
            self.select_pad()

    def select_pad(self, _event=None):
        selection = self.pads.selection()
        if not selection or selection[0] == self.pin:
            return
        self.pin, self.trial, self.draft = selection[0], None, None
        self.bulk_key.set('')
        self.revision += 1
        n = self.numbers[self.pin]
        self.pad_title.configure(text=f'Площадка № {n}')
        self.issue.configure(text=self.session.notes.get(n,''))
        self.load_form(self.session.rule(self.pin))
        self.outcome.configure(text='')
        self.fill_boards(first=True)
        self.actions()

    def changed(self, key):
        if self.loading or not self.pin:
            return
        self.revision += 1
        had_trial = self.trial is not None
        self.trial = None
        self.mode_tabs()
        self.bulk_key.set(key)
        if had_trial:
            self.fill_boards()
        self.outcome.configure(text='Параметры изменены. Проверьте правку на серии.')
        self.actions()

    def edit_outline(self):
        if self.dialog.running or not self.pin or not self.boards.selection():
            return
        frame = self.draft or self.session.frame
        editor = OutlineDialog(self.dialog, f'Контур основы · {self.session.ref}/{self.numbers[self.pin]} · {self.photo.name}',
                               self.photo.image, self.photo.matrix, frame, self.geom,
                               self.session.board.pads.get(self.pin), self.view.visible().bounds)
        self.dialog.grab_set()
        if editor.result is None:
            return
        self.draft = dict(frame, outlines=frame['outlines'] | {self.pin:editor.result})
        self.trial = self.previous_statuses = None
        self.revision += 1
        self.overlays.set(True)
        self.fill_boards()
        self.outcome.configure(text='Контур основы изменён. Проверьте его на серии или дообучите площадку.')
        self.actions()

    def reset(self):
        if self.pin:
            self.revision += 1
            self.trial = self.draft = None
            self.load_form(self.session.rule(self.pin))
            self.fill_boards()
            self.outcome.configure(text='Показаны действующие параметры площадки.')
            self.actions()

    def fill_boards(self, *, first=False):
        selection = self.boards.selection()
        self.boards.delete(*self.boards.get_children())
        preferred = None
        for i,p in enumerate(self.session.photos):
            row = p.rows[self.pin]
            before, after = row['status'], '—'
            if self.trial:
                after = self.trial.rows[i][self.pin]['status']
            elif self.previous_statuses is not None:
                before, after = self.previous_statuses[i][self.pin], before
            self.boards.insert('','end',iid=str(i),values=(p.name,before,after))
            if preferred is None and row['status']!='В допуске':
                preferred = str(i)
        self.boards.refresh_sort()
        if self.session.photos:
            iid = selection[0] if not first and selection and self.boards.exists(selection[0]) else (preferred or '0')
            self.boards.selection_set(iid)
            self.boards.see(iid)
            self.select_photo()

    def select_photo(self, _event=None):
        ids = self.boards.selection()
        if not ids or not self.pin:
            return
        i = int(ids[0])
        photo = self.session.photos[i]
        self.photo = photo
        self.row = (self.trial.rows[i] if self.trial else photo.rows)[self.pin]
        frame = self.trial.frame if self.trial else (self.draft or self.session.frame)
        self.geom = pad_geometry(self.session.board, frame, self.pin)
        pending = not self.trial and frame['outlines'].get(self.pin) != self.session.frame['outlines'].get(self.pin)
        if pending:
            self.row = None
        state = 'новый контур' if pending else 'проба' if self.trial else 'рецепт'
        self.photo_title.configure(text=f'{photo.name} · {state}' + (' · обучающий снимок' if photo.enrolled else ''))
        self.metrics.configure(text=metric_text(self.row) if self.row else 'Проверьте серию для измерений по новому контуру.')
        self.view.fit(outline_bounds(self.geom, photo.matrix))

    def draw(self, view):
        if not getattr(self,'photo',None):
            return
        view.raster(self.photo.image)
        if self.overlays.get():
            view.outline(self.geom,SELECT,self.photo.matrix,width=2)
            if self.row:
                if self.row.get('example_outline'):
                    view.outline(shape(self.row['example_outline']),'#a2eb9a',self.photo.matrix,dash=(4,3))
                draw_measurement(view,self.row)

    def training_count(self):
        self.paths = self.session.training
        self.training_label.configure(text=f'Снимков для дообучения · {len(self.paths)}')

    def set_training(self, paths):
        self.session.training = tuple(paths)
        self.training_count()
        self.outcome.configure(text='Список обучающих снимков обновлён. Чтобы использовать их, нажмите «Дообучить эту площадку».')

    def choose_training(self, folder=False):
        if folder:
            paths = self.dialog.training_folder(capture_name(self.session.frame))
        else:
            paths = filedialog.askopenfilenames(parent=self.dialog,title='Годные обучающие снимки этой позиции',filetypes=self.dialog.filetypes)
        if paths:
            for path in map(str, paths):
                if path in self.session.training_files and self.session.training_files[path] is None:
                    del self.session.training_files[path]
            self.set_training(dict.fromkeys(map(str,(*self.paths,*paths))))
        return bool(paths)

    def actions(self):
        for button in (self.outline_button,self.check_button,self.train_button,self.sources):
            button.state(['!disabled'] if self.pin and not self.dialog.running else ['disabled'])
        can_apply = self.trial and self.trial.frame != self.session.frame and not self.dialog.running
        self.apply_button.state(['!disabled'] if can_apply else ['disabled'])
        self.bulk_state()

    def bulk_state(self, *_):
        key = self.bulk_key.get()
        page = self.field_pages.get(key)
        visible = page is None or self.tabs.select() == str(page)
        selected = self.pin and key and visible and (key not in self.inputs or
                                                     not self.inputs[key][1].instate(['disabled']))
        label = f'Применить «{self.field_names[key]}» ко всем' if selected else 'Выберите параметр для всех площадок'
        self.bulk_button.configure(text=label)
        self.bulk_button.state(['!disabled'] if selected and not self.dialog.running else ['disabled'])

    def apply_parameter(self):
        if self.bulk_button.instate(['disabled']):
            return
        session, pin, revision = self.session, self.pin, self.revision
        key = self.bulk_key.get()
        value = self.field_value(key)
        shown = self.values[key].get().strip() if key in self.values else {
            'pad_method':self.method.get(), 'void_method':self.void_method.get(), 'bga':'да' if self.bga.get() else 'нет'}[key]
        def done(trial, error):
            if revision != self.revision:
                error = 'Настройки или площадка изменились во время расчёта. Повторите применение параметра.'
            if not error:
                previous = [{k:r['status'] for k,r in p.rows.items()} for p in session.photos]
                before = sum(self.counts.values())
                try:
                    if trial.pins:
                        self.apply_pad(self.index,trial)
                    session.accept(trial)
                except ValueError as exc:
                    error = str(exc)
                else:
                    self.previous_statuses = previous
                    self.trial = None
                    if self.draft is not None and trial.pins:
                        self.draft = selected_training(session.frame,self.draft,{pin})
                        if pin in trial.pins:
                            rules = self.draft['rules']
                            staged_rule = rules[pin].copy()
                            if key in session.frame['rules'][pin]:
                                staged_rule[key] = session.frame['rules'][pin][key]
                            else:
                                staged_rule.pop(key,None)
                            rules[pin] = staged_rule
                    self.fill_pads(keep=pin)
                    self.issue.configure(text=session.notes.get(self.numbers[pin],''))
                    self.fill_boards()
                    self.dialog.info.set(f'{session.ref} · {session.frame["name"]} · «{self.field_names[key]}» = '
                                         f'{shown or "отключено"}. Срабатывания по серии {before} → {sum(self.counts.values())}.')
                    self.outcome.configure(text=trial.note)
            if error:
                self.dialog.info.set('Массовая правка не применена.')
                self.outcome.configure(text=error)
            self.actions()
        self.dialog.run_worker(partial(session.check_parameter,key,value),done)
        self.actions()

    def check(self):
        self.start(False)

    def train(self):
        if not self.paths and not self.choose_training():
            return
        self.start(True)

    def start(self, train):
        if self.dialog.running or not self.pin:
            return
        try:
            rule = self.form_rule()
        except ValueError as error:
            self.outcome.configure(text=str(error))
            return
        session, pin, revision = self.session, self.pin, self.revision
        self.trial = None
        self.fill_boards()
        job = (partial(retrain_review_pad, session, pin, rule, self.paths,draft=self.draft) if train
               else partial(session.check, pin, rule,draft=self.draft))
        def done(trial, error):
            if self.revision == revision:
                if error:
                    self.outcome.configure(text=error)
                else:
                    self.trial = trial
                    if train:
                        self.draft = trial.frame
                    self.load_form(contact_rule(**trial.frame['rules'][pin]))
                    old = sum(p.rows[pin]['status']!='В допуске' for p in session.photos)
                    new = sum(rows[pin]['status']!='В допуске' for rows in trial.rows)
                    total = sum(r['status']!='В допуске' for rows in trial.rows for r in rows.values())
                    good = len(session.photos)-new
                    boards = session.expected_controls or len(session.photos)
                    self.outcome.configure(text=f'Площадка № {self.numbers[pin]} · срабатывания {old} → {new}. '
                                           f'В допуске {good} из {boards} ({100*good/boards:.1f} %). '
                                           f'По серии {sum(self.counts.values())} → {total}. {trial.note}'.strip())
                    self.fill_boards()
            self.actions()
        self.dialog.run_worker(job,done)
        self.actions()

    def apply(self):
        if not self.trial or self.dialog.running or self.apply_button.instate(['disabled']):
            return
        trial = self.trial
        try:
            self.apply_pad(self.index,trial)
        except ValueError as error:
            self.outcome.configure(text=str(error))
            return
        self.session.accept(trial)
        self.previous_statuses = None
        self.pin = self.trial = self.draft = None
        self.fill_pads(keep=trial.pin)
        self.outcome.configure(text='Правка применена. Для записи в рецепт нажмите «Сохранить» в основном окне.')
