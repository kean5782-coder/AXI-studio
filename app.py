# SPDX-FileCopyrightText: 2026 kean5782-coder
# SPDX-License-Identifier: GPL-3.0-or-later
"""AXI Studio — локальная подготовка CAD и проверка рентгеновских снимков."""

if __name__ == '__main__':
    from multiprocessing import freeze_support
    freeze_support()

import csv
import hashlib
import math
import os
import sys
import tkinter as tk
import warnings
import webbrowser
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path
from threading import Event
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter.scrolledtext import ScrolledText
from zipfile import ZipFile

import numpy as np
from shapely import total_bounds, union_all
from shapely.affinity import affine_transform, scale, translate
from shapely.geometry import Point, box, mapping, shape

from cad import Board, BOTTOM_PIN, BOTTOM_REF, IDENTITY, SIDES, compose, decode_text, inverse, photo_interior, read_gerber, xy
from contacts import (DEFAULT_RULE, METRICS, PAD_METHODS, SKIPPED, TITLES, VOID_METHODS, contact_rule, contour_basis,
                      paste_setting, training_rule)
from imaging import NEUTRAL, adjust_photo, automatic_exposure, checked_tone, match_exposure
from inspection import (atomic_output, checked_polygon, exposure_exclusions, fit_reference_outlines, gerber_guides, inspect_frame,
                        load_document, load_image, make_frame, measure_reference_outlines, reference_image,
                        save_document, suggest_paste_thresholds)
from photo_training import PhotoContact, PhotoDialog
from pad_review import OutlineDialog
from order_inspection import contents, register_profiles, violations
from order_panel import OrderPanel
from result_archive import save_single
from review_series import DEFAULT_SUCCESS, success_threshold
from series_dialog import ComponentPicker, SeriesDialog, board_photos, choose_board_photos
from series_training import (BoardRun, SeriesResult, automatic_component, board_training_plan, capture_name,
                             check_only_component, continue_automatic, continue_board, photo_name,
                             related_profiles, session_frame_index, update_board_reviews)
from training import (add_pad, apply_component_group, apply_defaults, apply_pad_group, inspection_field, numbered_pins, owners,
                      pad_dimensions, pad_geometry, remove_pads, set_pad_dimensions, visible_exclusions)
from training_session import SESSION_FILES, load_session, read_source, save_session
from zone_preview import ZonePreview, photo_zone
from references import (ReferenceEditor, crop_box, load_references,
                           map_underlay, prepare_replacement, replace_frame, sharpness_profile, waiting)
from views import (BG, BOUND, BOTTOM_BOUND, BOTTOM_PAD, MUTED, PAD, PNP, SELECT, SKIPPED_COLOR, AlignmentDialog, PadDimensionsDialog, PnpDialog, ReferenceDialog, ToneDialog, Viewport,
                   SortableTable, all_bounds, button, buttons, crosshair_switch, draw_board, draw_measurement, group, metric_text)


IMAGES = [('Снимки', '*.png *.jpg *.jpeg *.bmp *.tif *.tiff'), ('Все файлы', '*.*')]
PAD_MODES = {
    'bind': 'Обведите площадки одного компонента. Позиция PnP должна находиться внутри рамки.',
    'move': 'Перетащите слой PnP левой кнопкой. Колесо меняет масштаб.',
    'align': 'Обведите площадки компонента на Gerber, затем щёлкните соответствующую позицию PnP.',
    'datum': 'Обведите рамкой одну площадку Gerber или щёлкните по переходному отверстию.',
    'remove': 'Рамкой выделите ненужные площадки. При одном видимом слое PnP будут убраны позиции.',
    'place': 'Щёлкните на карте в центре отсутствующего компонента.',
}
RESULT_COLORS = {'В допуске': '#51de9d', 'Отклонение': '#ff665e', 'Исключена': '#a6aab2'}
RULE_METHODS = {'pad_method': {**PAD_METHODS, 'auto':'Автовыбор по серии'}, 'void_method': VOID_METHODS}
TRAINING_LABELS = {'paste':'Яркость', 'edge':'Граница', 'roi':'ROI', 'auto':'Авто'}
GROUP_COLOR = '#bc82e8'
GROUP_PARAMETERS = {'Все пороги и допуски': (), 'Порог припоя': ('threshold',), 'Диапазон яркости пустот': ('void_threshold','void_high'),
                    'Контур по границе': ('pad_method','paste_edge'),
                    'Режим площадки и ROI': ('pad_method','roi_delta','roi_min'),
                    'Способ поиска пустот': ('void_method',),'Порог границы': ('void_edge',),
                    'Совпадение контура': ('overlap_min',), 'Суммарные пустоты': ('void_max',),
                    'Крупнейшая пустота': ('single_void_max',), 'Минимальное пятно': ('min_void_pixels',),
                    'Заполнение': ('fill_min','fill_max'), 'Смещение': ('shift_max',), 'Перемычки': ('bridge_max',),
                    'BGA и округлость': ('bga','round_min')}


def reference_folder_setting(project):
    # Maps with the same name in different jobs can have different reference photos.
    key = os.path.normcase(os.path.abspath(project)).encode('utf-8')
    local = Path(os.environ.get('LOCALAPPDATA') or Path.home())
    return local / 'AXI Studio' / 'Папки эталонов' / (hashlib.sha256(key).hexdigest() + '.txt')


def zone_photo_names(images):
    by_zone = {}
    for image in images:
        number = photo_zone(image)
        if number is not None:
            by_zone.setdefault(number, []).append(image)
    return by_zone


def index_zone_photos(folder):
    images, _ = contents(folder)
    return zone_photo_names(image.name for image in images)


def tree(parent, columns, widths, height=7, multi=False):
    wrap = ttk.Frame(parent)
    wrap.pack(fill='both', expand=True, pady=3)
    t = SortableTable(wrap, columns=columns, show='headings', height=height,
                      selectmode='extended' if multi else 'browse')
    for key, w in zip(columns, widths):
        t.heading(key, text=key)
        t.column(key, minwidth=32, width=w, stretch=True)
    scroll = ttk.Scrollbar(wrap, orient='vertical', command=t.yview)
    t.configure(yscrollcommand=scroll.set)
    scroll.pack(side='right', fill='y')
    t.pack(side='left', fill='both', expand=True)
    return t


def choose_layer(parent, names):
    win = tk.Toplevel(parent)
    win.transient(parent)
    win.title("Слой из архива Gerber")
    ttk.Label(win, text="Выберите маску нужной стороны", padding=8).pack(anchor='w')
    panel = ttk.Frame(win)
    panel.pack(padx=8, fill='both', expand=True)
    options = tk.Listbox(panel, width=80, height=min(18, len(names)), exportselection=False)
    scroll = ttk.Scrollbar(panel, orient='vertical', command=options.yview)
    options.configure(yscrollcommand=scroll.set)
    scroll.pack(side='right', fill='y')
    options.pack(side='left', fill='both', expand=True)
    options.insert('end', *names)
    options.selection_set(0)
    selected = []
    def accept(*_):
        if options.curselection():
            selected.append(options.get(options.curselection()[0]))
            win.destroy()
    button(win, 'Загрузить слой', accept).pack(pady=6)
    options.bind('<Double-1>', accept)
    win.bind('<Return>', accept)
    win.bind('<Escape>', lambda _: win.destroy())
    win.grab_set()
    parent.wait_window(win)
    return selected[0] if selected else None


class AboutDialog(simpledialog.Dialog):
    repository = 'https://github.com/kean5782-coder/AXI-studio'

    def body(self, parent):
        banner = tk.Frame(parent, bg=BG, padx=18, pady=12)
        banner.pack(fill='x')
        tk.Label(banner, text='AXI Studio', font=('Segoe UI', 18, 'bold'), bg=BG, fg=PNP).pack(anchor='w')
        tk.Label(banner, text='Анализ рентгеновских снимков печатных плат', bg=BG, fg='white').pack(anchor='w')
        tk.Label(banner, text='© 2026 kean5782-coder', bg=BG, fg=MUTED).pack(anchor='w', pady=(6, 0))
        ttk.Label(parent, text='GNU GPL версии 3 или новее. Программа предоставляется без гарантий.\n'
                  'Вы можете изменять и распространять её на условиях этой лицензии.',
                  font=('Segoe UI', 10, 'bold'), padding=(12, 10), anchor='w').pack(fill='x')
        self.terms = ScrolledText(parent, wrap='word', font=('Segoe UI', 10), width=80, height=14,
                                  padx=12, pady=10, relief='flat')
        self.terms.pack(fill='both', expand=True)
        try:
            license_text = Path(__file__).with_name('LICENSE').read_text(encoding='utf-8')
        except (OSError, UnicodeError):
            license_text = 'Не удалось прочитать LICENSE. Откройте текст лицензии в репозитории на GitHub.'
        self.terms.insert('1.0', license_text)
        self.terms.tag_configure('heading', font=('Segoe UI', 10, 'bold'), foreground='#15576b')
        for i, line in enumerate(license_text.splitlines(), 1):
            if i == 1 or line.removeprefix('  ').partition('.')[0].isdigit():
                self.terms.tag_add('heading', f'{i}.0', f'{i}.end')
        self.terms.configure(state='disabled')
        return self.terms

    def buttonbox(self):
        bar = ttk.Frame(self, padding=(9, 3, 9, 9))
        bar.pack(fill='x')
        button(bar, 'Репозиторий на GitHub', lambda: webbrowser.open(self.repository)).pack(side='left')
        button(bar, 'Сторонние компоненты на GitHub', lambda: webbrowser.open(
            self.repository + '/blob/main/THIRD_PARTY_NOTICES.md')).pack(side='left', padx=6)
        button(bar, 'Закрыть', self.cancel).pack(side='right')
        self.bind('<Escape>', self.cancel)


class Studio(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AXI Studio")
        self.geometry(f"{min(1480, self.winfo_screenwidth()-48)}x{min(870, self.winfo_screenheight()-90)}")
        self.minsize(940, 630)
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 9))
        style.configure('TNotebook.Tab', padding=(16, 6))
        style.configure('Treeview', rowheight=22)
        self.board = Board()
        self.faces = None
        self.datums = dict.fromkeys(SIDES)
        self.two_faces = tk.BooleanVar(self)
        self.face_view = tk.StringVar(self, 'TOP')
        self.frames = []
        self.pending_key = None
        self.reference_thumbs = {}
        self.photos_on = tk.BooleanVar(self, True)
        self.frame_index = -1
        self.reference = self.sample = self.sample_matrix = None
        self.raw_reference = self.raw_sample = None
        self.sample_tone = NEUTRAL.copy()
        self.manual_light = False
        self.auto_pose = tk.BooleanVar(self, True)
        self.auto_light = tk.BooleanVar(self, True)
        self.pose_info = self.exposure_info = ''
        self.sample_name = ""
        self.results = []
        self.preview_rows = {}
        self.map_training = None
        self.path = None
        self.dirty = False
        self.board_history, self.frame_history = [], []
        self.align_at = None
        self.points = []
        self.poly_mode = ''
        self.pad_drag = None
        self.inspect_ref = tk.StringVar(self)
        self.board_ref = ''
        self.mode = tk.StringVar(self, 'bind')
        self.mask_on = tk.BooleanVar(self, True)
        self.pnp_on = tk.BooleanVar(self, True)
        self.repeat = tk.BooleanVar(self, True)
        self.overlay = tk.BooleanVar(self, True)
        self.status = tk.StringVar(self, "Загрузите слой маски платы и таблицу PnP.")

        header = ttk.Frame(self, padding=(12, 7))
        header.pack(fill='x')
        ttk.Label(header, text="AXI Studio", font=('Segoe UI', 16, 'bold')).pack(side='left')
        self.file_label = ttk.Label(header, padding=(14, 0))
        self.file_label.pack(side='left')
        button(header, "Сохранить", self.save).pack(side='right', padx=3)
        button(header, "Открыть JSON…", self.open_file).pack(side='right', padx=3)
        menu = ttk.Menubutton(header, text="Проект ▾")
        self.project_menu = tk.Menu(menu, tearoff=False)
        for label, cmd in [('Новый проект', self.new), ('Сохранить программу как…', lambda: self.save(True)),
                           ('Экспорт карты…', self.export_map)]:
            self.project_menu.add_command(label=label, command=cmd)
        self.project_menu.add_separator()
        self.project_menu.add_command(label='О программе…', command=lambda: AboutDialog(self, 'О программе'))
        menu.configure(menu=self.project_menu)
        menu.pack(side='right', padx=2)
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=8)
        self.board_tab, self.board_bar, self.board_view, self.board_side = self.page('Карта платы', self.draw_cad, True)
        self.board_view.live_pan = True
        self.train_tab, self.train_bar, self.train_view, self.train_side = self.page('Обучение', self.draw_train, split=True)
        self.test_tab = ttk.Frame(self.tabs)
        self.tabs.add(self.test_tab, text='Проверка')
        self.test_modes = ttk.Notebook(self.test_tab)
        self.test_modes.pack(fill='both', expand=True)
        self.order = OrderPanel(self.test_modes, self)
        self.test_modes.add(self.order, text='Папка плат')
        self.single_tab, self.test_bar, self.test_view, self.test_side = self.page(
            'Отдельный снимок', self.draw_test, notebook=self.test_modes)
        self.setup_cad()
        self.setup_training()
        self.setup_test()
        ttk.Label(self, textvariable=self.status, padding=(12, 6), anchor='w').pack(
            side='bottom', fill='x', before=self.tabs)
        self.bind('<Control-s>', lambda e: self.save())
        self.bind('<Control-o>', lambda e: self.open_file())
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh_lists()

    def page(self, name, draw, up=False, notebook=None, split=False):
        notebook = notebook or self.tabs
        tab = ttk.Frame(notebook)
        notebook.add(tab, text=name)
        bar = ttk.Frame(tab, padding=(4, 5))
        bar.pack(fill='x')
        panels = ttk.Panedwindow(tab, orient='horizontal')
        panels.pack(fill='both', expand=True)
        parent = panels
        if split:
            photo_panel = ttk.Frame(panels)
            panels.add(photo_panel, weight=4)
            self.train_split = parent = ttk.Panedwindow(photo_panel, orient='vertical')
            parent.pack(fill='both', expand=True)
        view = Viewport(parent, draw, up=up)
        side = ttk.Frame(panels, width=365)
        parent.add(view, weight=4)
        panels.add(side, weight=1)
        return tab, bar, view, side

    def add_bar(self, bar, items):
        for label, cmd in items:
            button(bar, label, cmd).pack(side='left', padx=2)

    def setup_cad(self):
        bar, side = self.board_bar, self.board_side
        self.add_bar(bar, [('Маска Gerber…', self.import_gerber), ('Таблица PnP…', self.import_pnp),
                           ('Вся плата', self.fit_board), ('Экспорт карты…', self.export_map)])
        turn = ttk.Menubutton(bar, text='Поворот и отражение ▾')
        menu = tk.Menu(turn,tearoff=False)
        for layer,label in ((False,'Вид всей карты'),(True,'Слой Gerber относительно PnP')):
            sub = tk.Menu(menu,tearoff=False)
            for angle,text in ((90,'Влево на 90°'),(-90,'Вправо на 90°'),(None,'На угол…')):
                sub.add_command(label=text,command=lambda a=angle,l=layer:self.turn_map(l,a))
            if layer:
                sub.add_separator()
                sub.add_command(label='Отразить слева направо', command=lambda: self.mirror_gerber(True))
                sub.add_command(label='Отразить сверху вниз', command=lambda: self.mirror_gerber(False))
            else:
                sub.add_command(label='Исходный вид',command=lambda:self.turn_map(False,-self.board_view.angle))
            menu.add_cascade(label=label,menu=sub)
        menu.configure(postcommand=lambda:menu.entryconfigure(1,state='normal' if self.cad_board.pads
                       and not self.frames and not self.cad_board.owners()
                       and self.face_view.get() in SIDES else 'disabled'))
        turn.configure(menu=menu)
        turn.pack(side='left',padx=2)
        for name, var in [('PnP', self.pnp_on), ('Gerber', self.mask_on)]:
            ttk.Checkbutton(bar, text=name, variable=var, command=self.board_view.refresh).pack(side='right', padx=5)
        ops = group(side, "Действие на карте")
        board_type = ttk.Frame(ops)
        board_type.grid(row=0, column=0, columnspan=2, sticky='w')
        ttk.Checkbutton(board_type, text="Двухсторонняя плата", variable=self.two_faces,
                        command=self.toggle_faces).pack(side='left')
        self.face_choice = ttk.Combobox(board_type, width=11, state='disabled',
                          textvariable=self.face_view, values=(*SIDES, 'Совмещённо'))
        self.face_choice.pack(side='left', padx=3)
        self.face_choice.bind('<<ComboboxSelected>>', lambda _: self.change_face())
        for i, (text, mode) in enumerate([('Привязать площадки', 'bind'), ('Передвинуть PnP', 'move'),
                                          ('Совместить по области', 'align'), ('Убрать рамкой', 'remove')]):
            ttk.Radiobutton(ops, text=text, value=mode, variable=self.mode, command=self.change_mode).grid(
                row=1+i//2, column=i%2, sticky='w')
        ttk.Checkbutton(ops, text="Найти такие же компоненты", variable=self.repeat).grid(
            row=3, column=0, columnspan=2, sticky='w')
        self.datum_button = ttk.Radiobutton(ops, text='Совместить стороны по площадкам', value='datum',
                                    variable=self.mode, command=self.change_mode)
        self.datum_button.grid(row=4, column=0, columnspan=2, sticky='w')
        self.datum_button.grid_remove()
        self.datum_info = ttk.Label(ops, wraplength=300)
        self.datum_info.grid(row=5, column=0, columnspan=2, sticky='w')
        button(ops, 'Привязать эталоны…', self.import_references).grid(row=6, column=0, sticky='ew')
        self.edit_refs = button(ops, 'Изменить привязки…', self.edit_references)
        self.edit_refs.grid(row=6, column=1, sticky='ew')
        self.program_label = ttk.Checkbutton(ops, text='Эталоны', variable=self.photos_on,
                                            command=self.board_view.refresh)
        self.program_label.grid(row=7, column=0, columnspan=2, sticky='w')
        self.map_photo = ttk.Combobox(ops, state='readonly', width=14)
        self.map_photo.grid(row=8, column=0, sticky='ew')
        self.map_photo.bind('<<ComboboxSelected>>', lambda _: self.board_view.refresh())
        self.place_component = ttk.Radiobutton(ops, text='Добавить позицию на карту', value='place',
                                               variable=self.mode, command=self.change_mode)
        self.place_component.grid(row=8, column=1, sticky='w')
        actions = group(side, "Положение PnP")
        buttons(actions, [('↶ 90°', lambda: self.orient('rotate')), ('Отразить X', lambda: self.orient('x')),
                          ('Отразить Y', lambda: self.orient('y'))])
        button(actions, 'Отменить шаг', self.undo_board).grid(row=1, column=0, columnspan=3, sticky='ew', padx=2, pady=2)
        parts = ttk.LabelFrame(side, text="Позиции платы", padding=6)
        parts.pack(fill='both', expand=True, padx=8, pady=4)
        self.search = tk.StringVar(self)
        ttk.Entry(parts, textvariable=self.search).pack(fill='x')
        self.search.trace_add('write', lambda *_: self.fill_parts())
        self.part_tree = tree(parts, ('Позиция', 'Наименование', 'Площ.', 'Фото'), (70, 130, 46, 40), 9)
        self.part_tree.bind('<<TreeviewSelect>>', self.choose_board_ref)
        self.part_tree.bind('<Double-1>', lambda e: self.zoom_part(self.board_view, self.board_ref)
                            if self.part_tree.identify_region(e.x, e.y) == 'cell' else None)
        self.part_info = ttk.Label(parts, wraplength=315)
        self.part_info.pack(fill='x')
        button(parts, 'Снять привязку позиции', self.unbind_part).pack(fill='x', pady=3)
        self.board_view.bind('<ButtonPress-1>', self.cad_start)
        self.board_view.bind('<B1-Motion>', self.cad_drag)
        self.board_view.bind('<ButtonRelease-1>', self.cad_release)

    def setup_training(self):
        bar, side = self.train_bar, self.train_side
        self.frame_combo = ttk.Combobox(bar, state='readonly', width=24)
        self.frame_combo.pack(side='left', padx=2)
        self.frame_combo.bind('<<ComboboxSelected>>', lambda e: self.choose_reference_frame())
        self.add_bar(bar, [('Добавить эталон…', self.add_frame)])
        self.switch_board_button = button(bar, 'Сменить эталонную плату…', self.change_reference_board)
        self.switch_board_button.pack(side='left', padx=2)
        self.add_bar(bar, [('Совместить…', self.realign),
                           ('Изменить форму…', self.edit_pad_outline),
                           ('Форма и пустоты…', self.train_photo),
                           ('Параметры фото…', self.tune_reference)])
        ttk.Checkbutton(bar, text="Контуры", variable=self.overlay, command=self.train_view.refresh).pack(side='right')
        legend = ttk.Frame(self.train_tab)
        legend.pack(side='top', fill='x', after=bar)
        button(legend, 'Весь кадр', lambda: self.fit_image(self.train_view, self.reference)).pack(side='right')
        crosshair_switch(legend, [self.train_view]).pack(side='right')
        self.board_source_label = ttk.Label(self.train_tab, anchor='w', padding=(8, 0))
        self.zone_preview = ZonePreview(self.train_split)
        self.zone_choice = None
        self.reference_project = self.reference_folder = None
        self.zone_photos = {}
        self.zone_preview.bind('<<ZoneHitChanged>>', lambda _: self.choose_training_component())
        self.zone_preview.bind('<<ZoneRegionsReady>>', self.zone_regions_ready)
        self.show_zones = tk.BooleanVar(self, False)
        self.zone_switch = ttk.Checkbutton(legend, text='Показать схему', variable=self.show_zones,
                                           command=self.zone_layout)
        self.zone_switch.pack(side='right', padx=4)
        self.zone_switch.state(['disabled'])
        button(legend, 'Открыть PDF зон…', self.choose_zone_pdf).pack(side='right')
        button(legend, 'Папка эталонов…', self.choose_reference_folder).pack(side='right')
        self.inspect_ref.trace_add('write', lambda *_: self.locate_zone())
        for label, color in [('С эталоном', PNP), ('Обучена по группе без эталона', GROUP_COLOR)]:
            ttk.Label(legend, text='━', foreground=color).pack(side='left', padx=(8, 2))
            ttk.Label(legend, text=label).pack(side='left')
        top = group(side, "Компонент")
        self.ref_combo = ttk.Combobox(top, textvariable=self.inspect_ref, state='readonly', width=23)
        self.ref_combo.pack(side='left', fill='x', expand=True)
        self.ref_combo.bind('<<ComboboxSelected>>', lambda _: self.choose_training_component())
        button(top, 'Приблизить', lambda: self.zoom_part(self.train_view, self.inspect_ref.get())).pack(side='right')
        self.offer = ttk.Frame(side, padding=(8, 0))
        self.offer.pack(fill='x')
        self.offer_label = ttk.Label(self.offer)
        self.photo_choice = ttk.Combobox(self.offer, state='readonly', width=18)
        self.photo_choice.bind('<<ComboboxSelected>>', lambda _: self.offer_add.state(['!disabled']))
        self.offer_add = button(self.offer, 'Добавить…', self.add_suggested_frame)
        button(side, 'Применить ко всем той же группы', self.apply_to_group).pack(fill='x', padx=8)
        padbox = ttk.Frame(side, padding=(8, 0))
        padbox.pack(fill='both', expand=True)
        review = ttk.Frame(padbox)
        review.pack(fill='x')
        buttons(review, [('Выбрать все', self.select_all_pins), ('Проверить', self.check_reference),
                         ('Следующее отклонение', self.next_deviation)])
        self.pin_tree = tree(padbox, ('Площ.', 'Группа', 'Правило', 'Обучение', 'На эталоне'), (44,52,59,65,95), 4, True)
        self.pin_tree.tag_configure('Отклонение', foreground='#a4231d')
        self.pin_tree.tag_configure(SKIPPED, foreground=SKIPPED_COLOR)
        self.pin_tree.bind('<<TreeviewSelect>>', self.pin_selected)
        self.pin_tree.bind('<Control-a>', lambda e: self.select_all_pins())
        photo_panel = self.train_split.master
        self.training_detail = ttk.Label(photo_panel, wraplength=600, justify='left')
        self.training_detail.pack(side='bottom', fill='x', before=self.train_split, padx=6)
        photo_panel.bind('<Configure>', lambda e: self.training_detail.configure(wraplength=max(180, e.width-12)))
        tabs = ttk.Notebook(side)
        tabs.pack(side='bottom', fill='x', padx=6, before=padbox)
        rules_tab, edit_tab, groups_tab = [ttk.Frame(tabs, padding=4) for _ in range(3)]
        for panel, label in [(rules_tab,'Допуски'), (edit_tab,'Площадки'), (groups_tab,'Группы площадок')]:
            tabs.add(panel, text=label)
        gr = group(groups_tab, 'Группа выделенных площадок')
        self.group_name = tk.StringVar(self)
        self.group_combo = ttk.Combobox(gr, textvariable=self.group_name, width=12)
        self.group_combo.grid(row=0, column=0, sticky='ew')
        gr.columnconfigure(0, weight=1)
        button(gr, 'Назначить', self.assign_group).grid(row=0, column=1)
        button(gr, 'Выделить', self.select_group).grid(row=0, column=2)
        transfer = group(groups_tab, 'С одной площадки на группу')
        self.source_info = ttk.Label(transfer, text='Выберите одну площадку-образец.')
        self.source_info.grid(row=0, column=0, columnspan=2, sticky='w')
        self.copy_contour = tk.BooleanVar(self, True)
        self.copy_limits = tk.BooleanVar(self, False)
        self.copy_voids = tk.BooleanVar(self, False)
        for i, (label, flag) in enumerate([('Контур и размер', self.copy_contour), ('Пороги и допуски', self.copy_limits),
                                           ('Обучение пустот', self.copy_voids)]):
            ttk.Checkbutton(transfer, text=label, variable=flag).grid(row=1+i//2, column=i%2, sticky='w')
        self.rule_choice = ttk.Combobox(transfer, state='readonly', values=tuple(GROUP_PARAMETERS), width=20)
        self.rule_choice.current(0)
        self.rule_choice.grid(row=2,column=1,sticky='ew')
        self.rule_choice.bind('<<ComboboxSelected>>', lambda e: self.copy_limits.set(True))
        button(transfer, 'Применить к площадкам группы', self.apply_to_pads).grid(row=3,column=0,sticky='ew')
        button(transfer, 'Проверить группу', self.preview_group).grid(row=3,column=1,sticky='ew')
        transfer.columnconfigure((0,1),weight=1)
        self.param, self.method_boxes = {}, {}
        self.training_tabs = tabs
        def method(parent, row, label, key):
            ttk.Label(parent, text=label).grid(row=row,column=0,sticky='w',padx=2)
            combo = ttk.Combobox(parent, values=tuple(RULE_METHODS[key].values()),state='readonly',width=17)
            combo.grid(row=row,column=1,columnspan=3,sticky='ew',padx=2,pady=1)
            combo.current(0)
            self.method_boxes[key] = combo
            combo.bind('<<ComboboxSelected>>', self.choose_pad_method if key == 'pad_method' else self.show_rule_panels)

        def fields(parent, start, items):
            for i, (label, key) in enumerate(items):
                row, col = start+i//2, i%2*2
                caption = ttk.Label(parent, text=label)
                caption.grid(row=row,column=col,sticky='w',padx=2)
                var = tk.StringVar(self, '' if DEFAULT_RULE[key] is None else str(DEFAULT_RULE[key]))
                entry = ttk.Entry(parent,textvariable=var,width=5)
                entry.grid(row=row,column=col+1,sticky='ew',padx=2,pady=1)
                if key in ('threshold', 'paste_edge'):
                    self.paste_levels[key] = (caption, entry)
                parent.columnconfigure(col+1,weight=1)
                self.param[key] = var

        self.paste_levels = {}
        rules_tab.columnconfigure(1,weight=1)
        method(rules_tab,0,'Режим площадки','pad_method')
        self.paste_panel, self.roi_panel = ttk.Frame(rules_tab), ttk.Frame(rules_tab)
        for panel in (self.paste_panel, self.roi_panel):
            panel.grid(row=1,column=0,columnspan=4,sticky='ew')
        fields(self.roi_panel,0,[('Разница яркости ≤','roi_delta'),('Совпадение ROI ≥ %','roi_min')])
        fields(self.paste_panel,0,[('Паста ≤, яркость','threshold'),('Совпадение ≥ %','overlap_min'),
                                  ('Заполнение ≥ %','fill_min'),('Заполнение ≤ %','fill_max'),
                                  ('Смещение ≤ %','shift_max'),('Перемычка ≤ %','bridge_max'),
                                  ('Пустоты ≤ %','void_max'),('Крупнейшая ≤ % (опц.)','single_void_max'),
                                  ('Округлость ≥ %','round_min')])
        fields(self.paste_panel,0,[('Граница припоя','paste_edge')])
        self.param['bga'] = tk.IntVar(self, 0)
        self.bga_check = ttk.Checkbutton(self.paste_panel, text='Контакт BGA', variable=self.param['bga'])
        self.bga_check.grid(row=4,column=2,columnspan=2,sticky='w')
        method(self.paste_panel,5,'Поиск пустот','void_method')
        self.color_panel, self.edge_panel = ttk.Frame(self.paste_panel), ttk.Frame(self.paste_panel)
        for panel in (self.color_panel, self.edge_panel):
            panel.grid(row=6,column=0,columnspan=4,sticky='ew')
        fields(self.color_panel,0,[('Яркость пустоты от','void_threshold'),('до','void_high')])
        fields(self.edge_panel,0,[('Порог границы','void_edge')])
        fields(self.paste_panel,7,[('Мин. пятно, пикс.','min_void_pixels'),('Отступ от края, пикс.','void_margin')])
        self.use_void_training = tk.IntVar(self, 1)
        self.void_check = ttk.Checkbutton(self.color_panel, text='Учитывать обучение яркости пустот', variable=self.use_void_training)
        self.void_check.grid(row=1,column=0,columnspan=4,sticky='w')
        self.show_rule_panels()
        for i, (text, cb) in enumerate([('Новая круглая', lambda: self.start_poly('circle')),
                                        ('Новая прямоугольная', lambda: self.start_poly('rect')),
                                        ('Новый полигон', lambda: self.start_poly('new')),
                                        ('Изменить контур', lambda: self.start_poly('pad')),
                                        ('Сдвинуть выделенные', self.start_move), ('Удалить выделенные', self.delete_selected),
                                        ('Размер площадок, %…', self.resize_selected), ('Вернуть контур Gerber', self.restore_contours),
                                        ('Зона «не трогать»', lambda: self.start_poly('ignore')),
                                        ('Убрать исключение…', self.remove_exclusion),
                                        ('Завершить полигон ↵', self.finish_poly),
                                        ('X, Y, размер и угол…', self.edit_dimensions)]):
            button(edit_tab, text, cb).grid(row=i//2, column=i%2, sticky='ew', padx=1, pady=1)
            edit_tab.columnconfigure(i%2, weight=1)
        actions = ttk.Frame(side, padding=4)
        actions.pack(side='bottom', fill='x', before=tabs)
        buttons(actions, [('Измерить', self.preview), ('Авто измерение', lambda: self.preview(auto_paste=True)),
                          ('Обучить', self.teach), ('Отменить шаг', self.undo_training)])
        self.reference_training = tk.BooleanVar(self, False)
        ttk.Checkbutton(actions, text='Обучение по эталону', variable=self.reference_training,
                        command=self.toggle_reference_training).grid(row=1, column=0, columnspan=2, sticky='w')
        button(actions, 'По серии плат…', self.train_series).grid(row=1, column=2, columnspan=2, sticky='ew')
        button(actions, 'Автообучение компонента…', lambda: self.train_series(automatic=True)).grid(
            row=2, column=0, columnspan=2, sticky='ew', pady=2)
        check_series = ttk.Menubutton(actions,text='Проверка серии…')
        check_series.grid(row=2,column=2,columnspan=2,sticky='ew',pady=2)
        menu = tk.Menu(check_series,tearoff=False)
        for label,source in [('Из папки плат…','folder'),('Выбрать снимки…','files')]:
            menu.add_command(label=label,command=lambda s=source:self.train_series(check_only=s))
        check_series.configure(menu=menu)
        cutoff = ttk.Frame(actions)
        cutoff.grid(row=3,column=0,columnspan=4,sticky='w',pady=1)
        ttk.Label(cutoff,text='Успех автообучения площадки выше').pack(side='left')
        self.success_limit = tk.StringVar(self,str(DEFAULT_SUCCESS))
        ttk.Spinbox(cutoff,from_=0,to=100,increment=1,width=5,textvariable=self.success_limit).pack(side='left',padx=3)
        ttk.Label(cutoff,text='% плат').pack(side='left')
        button(actions, 'Продолжить автообучение…', lambda: self.open_file(training=True)).grid(
            row=3, column=2, columnspan=2, sticky='e')
        cutoff.grid_configure(columnspan=2)
        button(actions, 'Автообучение выделенных…', lambda: self.train_series(automatic=True, selected_only=True)).grid(
            row=4, column=0, columnspan=2, sticky='ew')
        button(actions, 'Общее автообучение…', self.train_board).grid(row=4, column=2, columnspan=2, sticky='ew')
        tabs.bind('<<NotebookTabChanged>>', lambda e: tabs.configure(height=tabs.nametowidget(tabs.select()).winfo_reqheight()))
        self.train_view.bind('<ButtonPress-1>', self.train_start)
        self.train_view.bind('<B1-Motion>', self.train_drag)
        self.train_view.bind('<ButtonRelease-1>', self.train_release)
        self.train_view.bind('<Return>', lambda e: self.finish_poly())
        self.train_view.bind('<Escape>', lambda e: self.cancel_poly())

    def choose_zone_pdf(self):
        path = filedialog.askopenfilename(parent=self, title='Схема платы с номерами зон',
                                          initialdir=Path(sys.executable).parent if getattr(sys, 'frozen', False) else None,
                                          filetypes=[('PDF со схемой зон', '*.pdf')])
        if path:
            data = Path(path).read_bytes()
            self.zone_preview.load(data)
            self.zone_choice = None
            self.board.zones_pdf = data
            if self.faces:
                self.faces['TOP'].zones_pdf = data
            self.show_zones.set(True)
            self.zone_layout()
            self.touch()

    def locate_zone(self):
        ref = self.inspect_ref.get()
        if self.zone_preview.map:
            name = self.board.parts.get(ref, {}).get('ref') or ref.removeprefix(BOTTOM_REF).rsplit('/', 1)[-1]
            if name != self.zone_preview.ref:
                self.zone_preview.select(name)
        self.update_photo_offer()

    def current_zones(self):
        return self.zone_preview.zones()

    def zone_regions_ready(self, _event):
        preview = self.zone_preview
        ref = self.inspect_ref.get()
        if self.zone_choice == (preview.map, ref, preview.index, self.frame_index):
            zones = self.current_zones()
            if zones is not None:
                self.zone_choice = None
                index = self.component_frame(ref, zones)
                if index is not None and index != self.frame_index:
                    self.select_frame(index, component=ref)
        self.update_photo_offer()

    def choose_reference_folder(self):
        path = filedialog.askdirectory(parent=self, title='Папка со снимками эталонной платы',
                                       initialdir=self.reference_folder if self.zone_photos is not None else None,
                                       mustexist=True)
        if path:
            self.zone_photos = index_zone_photos(path)
            self.reference_folder = Path(path)
            if self.reference_project:
                self.remember_reference_folder(self.reference_project)
            self.update_photo_offer()

    def change_reference_board(self):
        source = self.board.references
        path = filedialog.askdirectory(parent=self, title='Снимки новой эталонной платы',
                                       initialdir=self.reference_folder if self.zone_photos is not None else None,
                                       mustexist=True)
        if not path:
            return
        folder = Path(path)
        files = [(p.name, p) for p in contents(folder)[0]]
        label = folder.name or 'Эталоны'
        origin = dict(label=label)
        photos, changes = waiting(self, 'Загрузка кадров и перенос совмещений…',
                                  lambda: prepare_replacement(source, self.frames, files))
        missing = [k for k,p in photos.items() if 'error' in p]
        lost = [k for k in missing if 'image' in source['photos'][k]]
        if lost and not messagebox.askokcancel('Кадры без снимков',
                'В новой папке или съёмке недоступны кадры: '+', '.join(lost)+
                '. Сохранить их привязки без фото и продолжить замену?', parent=self):
            return
        frames = list(self.frames)
        for i, (photo, reg) in changes.items():
            frame = self.frames[i]
            if reg is None:
                dialog = AlignmentDialog(self, self.board, reference_image(photo, original=True),
                                         source_image=reference_image(frame, original=True), source_matrix=frame['matrix'])
                dialog.title(f"Смена платы · {frame['name']} · совместите прежний и новый снимки")
                self.wait_window(dialog)
                if not dialog.result:
                    return
                reg = dialog.result[0]
            frames[i] = replace_frame(frame, photo, reg, origin)
        # Commit only after every aligned capture has a readable replacement and a pose.
        index, component = self.frame_index, self.inspect_ref.get()
        if source:
            if not self.frames:
                self.remember_board()
            self.board.references = dict(source, photos=photos, source=label, reference_board=origin)
        self.frames = frames
        self.reference_folder = folder
        self.zone_photos = zone_photo_names(name for name, _ in files)
        if self.reference_project:
            self.remember_reference_folder(self.reference_project)
        self.reference_thumbs.clear()
        if index >= 0:
            self.select_frame(index, component=component)
        else:
            pending = self.pending_photos()
            key = self.pending_key if self.pending_key in pending else next(iter(pending), None)
            self.select_frame(-1, component=component, pending=key)
        self.refresh_lists()
        self.touch()
        self.status.set(f"Эталонная плата: {label}. Совмещённых кадров: {len(changes)}. "
                        f"Кадров без фото: {len(missing)}.")

    def remember_reference_folder(self, project):
        setting = reference_folder_setting(project)
        try:
            if self.reference_folder is None:
                setting.unlink(missing_ok=True)
            else:
                setting.parent.mkdir(parents=True, exist_ok=True)
                with atomic_output(setting, 'w', encoding='utf-8') as stream:
                    stream.write(str(self.reference_folder))
        except OSError as error:
            messagebox.showwarning('Папка эталонов', f'Не удалось запомнить папку для {Path(project).name}.\n{error}',
                                   parent=self)

    def restore_reference_folder(self, project):
        self.reference_project = project
        self.reference_folder, self.zone_photos = None, {}
        if project is None:
            return
        try:
            folder = Path(reference_folder_setting(project).read_text(encoding='utf-8'))
        except FileNotFoundError:
            return
        except (OSError, UnicodeError) as error:
            messagebox.showwarning('Папка эталонов', f'Не удалось прочитать настройку папки.\n{error}', parent=self)
            return
        if folder.is_absolute() and '\x00' not in str(folder):
            self.reference_folder = folder
            try:
                self.zone_photos = index_zone_photos(folder)
            except OSError:
                self.zone_photos = None

    def component_frame(self, ref, zones):
        if ref not in self.board.parts:
            return None
        center = self.board.center(ref)
        ranked = []
        for index, frame in enumerate(self.frames):
            key = frame.get('reference_key')
            imported = self.board.references.get('photos', {}).get(key)
            if imported and any(p['ref'] == ref for p in imported['positions']):
                return index
            if imported:
                continue
            x, y = xy(frame['matrix'], center)
            w, h = frame['size']
            primary = frame.get('reference_ref') == ref
            targeted = ref in frame['targets'] or ref in frame.get('bindings', {})
            number = photo_zone(capture_name(frame))
            if zones and number is not None and number not in zones and not (primary or targeted):
                continue
            if not (0 <= x < w and 0 <= y < h):
                if not (primary or targeted or number in zones):
                    continue
                field = photo_interior(frame['size'], frame['matrix'])
                if not any(field.contains_properly(pad_geometry(self.board, frame, pin))
                           for _, pin in numbered_pins(self.board, frame, ref)):
                    continue
            ranked.append(((primary, number in zones, targeted, index == self.frame_index, -index), index))
        return max(ranked)[1] if ranked else None

    def choose_training_component(self):
        ref = self.inspect_ref.get()
        pending = self.pending_photos()
        matches = [key for key, photo in pending.items() if any(p['ref'] == ref for p in photo['positions'])]
        if matches and not any(f.get('reference_key') and ref in f['targets'] for f in self.frames):
            self.select_frame(-1, component=ref, pending=self.pending_key if self.pending_key in matches else matches[0])
            return
        self.locate_zone()
        zones = self.current_zones() if self.frames else []
        preview = self.zone_preview
        self.zone_choice = (preview.map, ref, preview.index, self.frame_index) if zones is None else None
        index = self.component_frame(ref, zones) if zones is not None else None
        if index is not None and index != self.frame_index:
            self.select_frame(index, component=ref)
        elif self.pending_key and not matches:
            self.select_frame(-1)
            self.set_training_ref(ref)
        else:
            self.set_training_ref(ref, True)

    def update_photo_offer(self):
        self.photo_choice.pack_forget()
        self.offer_add.pack_forget()
        self.photo_choice.set('')
        self.photo_choice.configure(values=())
        if self.pending_key:
            photo = self.board.references.get('photos', {}).get(self.pending_key)
            if photo:
                self.offer_label.configure(text=f"{photo['name']} · нажмите «Совместить…»")
                self.offer_label.pack(side='left')
                return
        if self.reference_folder is None and not (self.zone_choice and self.zone_preview.worker):
            self.offer_label.pack_forget()
            return
        ref = self.inspect_ref.get()
        zones = self.current_zones()
        if zones is None:
            self.offer_label.configure(text='Поиск номеров зон на схеме…')
            self.offer_label.pack(side='left')
            return
        if self.reference_folder is None:
            self.offer_label.pack_forget()
            return
        index = self.component_frame(ref, zones)
        names = [name for z in zones for name in (self.zone_photos or {}).get(z, ())]
        zone_text = 'Зона ' + ', '.join(map(str, zones)) if zones else ''
        if index is not None:
            hint = 'Привязан эталон ' + capture_name(self.frames[index])
        elif self.zone_photos is None:
            hint = f'Папка «{self.reference_folder.name}» недоступна. Выберите «Папка эталонов…».'
        elif self.zone_preview.hits and self.zone_preview.hits[self.zone_preview.index][0] in self.zone_preview.zone_errors:
            hint = 'Не удалось прочитать разметку зон. Откройте PDF повторно.'
        elif names:
            hint = zone_text
            self.photo_choice.configure(values=names)
            if len(names) == 1:
                self.photo_choice.current(0)
            else:
                self.photo_choice.set('Выберите снимок')
            self.offer_add.state(['!disabled' if len(names) == 1 else 'disabled'])
            self.offer_add.pack(side='right')
            self.photo_choice.pack(side='right', fill='x', expand=True, padx=3)
        elif zones:
            hint = f'{zone_text} · в папке «{self.reference_folder.name}» нет снимка'
        elif not self.zone_preview.map:
            hint = 'Откройте PDF зон для подбора эталона'
        else:
            hint = f'{ref} · зона не определена' if ref else 'Выберите компонент'
        self.offer_label.configure(text=hint)
        self.offer_label.pack(side='left')

    def add_suggested_frame(self):
        name = self.photo_choice.get()
        number = photo_zone(name)
        if number in (self.current_zones() or ()) and name in (self.zone_photos or {}).get(number, ()):
            self.add_frame(self.reference_folder / name)

    def zone_layout(self):
        preview = self.zone_preview
        self.zone_switch.state(['!disabled' if preview.map else 'disabled'])
        show = bool(preview.map and self.show_zones.get())
        panes = self.train_split.panes()
        if show and str(preview) not in panes:
            self.train_split.add(preview, weight=2)
        if not show and str(preview) in panes:
            self.train_split.forget(preview)
        if show and not self.frame and not self.pending_key:
            if str(self.train_view) in panes:
                self.train_split.forget(self.train_view)
        elif str(self.train_view) not in panes:
            self.train_split.insert(0 if self.train_split.panes() else 'end', self.train_view, weight=4)
        self.locate_zone()

    def setup_test(self):
        self.test_combo = ttk.Combobox(self.test_bar, state='readonly', width=23)
        self.test_combo.pack(side='left', padx=2)
        self.test_combo.bind('<<ComboboxSelected>>', lambda e: self.select_frame(self.test_combo.current()))
        self.add_bar(self.test_bar, [('Снимок следующей платы…', self.open_sample),
                                     ('Параметры фото…', self.tune_sample),
                                     ('Весь кадр', lambda: self.fit_image(self.test_view, self.sample))])
        self.reference_button = button(self.test_bar, 'Открыть эталон…', self.open_test_reference)
        self.reference_button.pack(side='left', padx=2)
        self.reference_button.state(['disabled'])
        align = group(self.test_side, "Положение проверочного снимка")
        auto = ttk.Frame(align)
        auto.pack(fill='x')
        button(auto,'Автосовмещение',self.auto_sample).pack(side='left')
        ttk.Checkbutton(auto,text='При открытии снимка',variable=self.auto_pose).pack(side='left')
        manual = ttk.Frame(align)
        manual.pack(fill='x')
        buttons(manual, [('Совместить по точкам…', self.register_sample), ('Как у эталона', self.same_pose)])
        ttk.Checkbutton(align,text='Автоподбор яркости новых снимков',variable=self.auto_light,
                        command=self.toggle_exposure).pack(anchor='w')
        self.registration_label = ttk.Label(align,wraplength=335,justify='left')
        self.registration_label.pack(fill='x')
        results = ttk.LabelFrame(self.test_side, text='Результат по площадкам', padding=6)
        results.pack(fill='both', expand=True, padx=8, pady=5)
        self.test_summary = ttk.Label(results, wraplength=330)
        self.test_summary.pack(fill='x')
        self.result_tree = tree(results, ('Позиция', '№', 'Результат', 'Заполн. %','ROI %'), (62, 32, 107, 60, 48), 8)
        self.result_tree.bind('<<TreeviewSelect>>', self.show_result)
        self.result_detail = ttk.Label(results, wraplength=320)
        self.result_detail.pack(fill='x')
        button(results, 'Обучить по проверочному снимку…', lambda: self.train_photo(sample=True)).pack(fill='x')
        button(results, 'Сохранить результат CSV…', self.export_results).pack(fill='x', pady=4)
        button(results, 'Архив проверок…', self.order.choose_archive).pack(fill='x')
        self.result_tree.tag_configure('отклонение', foreground='#a4231d')
        self.result_tree.tag_configure(SKIPPED.lower(), foreground=SKIPPED_COLOR)

    @property
    def frame(self):
        return self.frames[self.frame_index] if 0 <= self.frame_index < len(self.frames) else None

    def report_callback_exception(self, exc, value, trace):
        messagebox.showerror("AXI Studio", str(value) or exc.__name__, parent=self)

    def touch(self):
        self.zone_choice = None
        self.order.prepared = {}
        if self.order.folder:
            self.order.reset()
        self.map_training = None
        self.dirty = True
        self.title_update()

    def title_update(self):
        name = self.path.name if self.path else self.board.layer or "Новая программа"
        self.file_label.configure(text=name+("  •" if self.dirty else ""))

    def discard(self):
        if not self.dirty:
            return True
        choice = messagebox.askyesnocancel("Программа", "Сохранить изменения перед закрытием программы?", parent=self)
        return False if choice is None else (self.save() if choice else True)

    def close(self):
        dialog = next((w for w in self.winfo_children() if isinstance(w, SeriesDialog) and w.on_defer), None)
        if dialog is not None:
            dialog.request_close()
            if dialog.winfo_exists():
                return
        if self.discard():
            self.destroy()

    def new(self):
        if self.discard():
            self.install(Board(), [], None)

    def install(self, board, frames, path, *, source_path=None):
        self.pending_key = None
        self.reference_thumbs.clear()
        self.map_photo.set('')
        self.zone_choice = None
        self.zone_preview.load(board.zones_pdf)
        self.restore_reference_folder(source_path or path)
        self.show_zones.set(bool(board.zones_pdf))
        self.order.prepared = {}
        self.order.reset()
        self.board, self.frames, self.path = board, frames, path
        self.faces = board.split_faces() if board.face_setup else None
        self.datums = dict(board.face_setup['datums']) if self.faces else dict.fromkeys(SIDES)
        self.two_faces.set(self.faces is not None)
        self.face_view.set('Совмещённо' if self.faces and frames else 'TOP')
        self.update_face_controls()
        self.map_training = None
        self.board_history.clear()
        self.board_ref = ''
        self.align_at = None
        self.mode.set('bind')
        self.board_view.rotate_view(board.view_angle)
        self.search.set('')
        self.dirty = False
        self.select_frame(0 if frames else -1, pending=next(iter(self.pending_photos()), None) if not frames else None)
        self.refresh_lists()
        self.tabs.select(self.train_tab if frames else self.board_tab)
        self.after_idle(self.fit_board)
        self.status.set(f"Карта: {len(board.pads)} площадок, {len(board.parts)} позиций. Эталонных кадров: {len(frames)}.")

    def open_file(self, training=False):
        types = SESSION_FILES if training else [('Карта, программа или сеанс', '*.json *.axitrain')]
        path = filedialog.askopenfilename(parent=self, filetypes=types,
                                          title='Продолжить автообучение' if training else 'Открыть файл')
        if not path or not self.discard():
            return
        self.open_path(path)

    def open_path(self, path):
        if Path(path).suffix.lower() == '.axiresult':
            self.order.open_archive(Path(path).absolute())
            return
        if Path(path).suffix.lower() == '.axitrain':
            board, frames, sessions, state = load_session(path)
            run = state.get('run')
            batch = isinstance(run, BoardRun)
            if batch:
                task = run.jobs[run.done]
                i, ref = task['index'], task['ref']
            elif run:
                i, ref = run.index, run.ref
            else:
                key = state['view']['profile']
                i, ref = session_frame_index(key), sessions[key].ref
                batch = isinstance(key, str)
            if run:
                for name in run.needed_paths():
                    if run.training_files[name] is None:
                        replacement = filedialog.askopenfilename(parent=self, filetypes=IMAGES,
                                          title=f'Найдите недоступный при сохранении снимок · {photo_name(name)}')
                        if not replacement:
                            return
                        run.training_files[name] = (Path(replacement).read_bytes() if batch else
                                                    read_source(replacement, frames[i]['levels'], run.source_ids[name]))
            self.install(board, frames, None, source_path=Path(path))
            self.select_frame(i)
            self.set_training_ref(ref)
            limit = run.min_success if run else sessions[key].min_success
            if limit is not None:
                self.success_limit.set(f'{limit:g}')
            if batch and run:
                self.open_review(ref, {}, run=run, board_wide=True, session_path=Path(path))
            elif run:
                self.open_review(ref, run.remaining[0]['active'], run=run, session_path=Path(path))
            else:
                self.open_review(ref, sessions[key].defaults, check_only=state['check_only'],
                                 restored=(sessions, state), session_path=Path(path), board_wide=batch)
            return
        prepared = {}
        board, frames = load_document(path, inspection_cache=prepared)
        project = Path(path)
        self.install(board, frames, project if frames or project.name.lower().endswith('.recipe.json') else None,
                     source_path=project)
        self.order.prepared = prepared

    def save(self, ask=False):
        path = self.path
        if ask or not path:
            dest = filedialog.asksaveasfilename(parent=self, defaultextension='.json',
                      initialfile=path.name if path else 'Плата.recipe.json', filetypes=[('Программа', '*.json')])
            if not dest:
                return False
            path = Path(dest)
        save_document(path, self.board, self.frames)
        if path != self.reference_project:
            self.remember_reference_folder(path)
            self.reference_project = path
        self.path, self.dirty = path, False
        self.title_update()
        self.status.set(f"Программа сохранена: {path.name}. Эталоны и обучение включены.")
        return True

    def export_map(self):
        if not self.board.pads or not self.board.parts:
            raise ValueError("Для экспорта карты загрузите Gerber и PnP.")
        all_parts = messagebox.askyesnocancel("Экспорт карты",
            "Включить позиции без привязки?\n«Нет» сохранит только связанные позиции и их площадки.", parent=self)
        if all_parts is None:
            return
        if not all_parts and not self.board.owners() and not any(
                p['ref'] for photo in self.board.references.get('photos', {}).values() for p in photo['positions']):
            raise ValueError("Сначала привяжите площадки хотя бы одной позиции.")
        path = filedialog.asksaveasfilename(parent=self, defaultextension='.json', initialfile='Плата.map.json',
                                            filetypes=[('Карта', '*.json')])
        if path:
            if self.path and Path(path).resolve() == self.path.resolve():
                raise ValueError("Выберите для карты имя, отличное от файла программы с эталонами.")
            save_document(path, self.board, bound_only=not all_parts)
            self.remember_reference_folder(path)
            if self.reference_project is None:
                self.reference_project = Path(path)
            self.status.set(f"Сохранена карта {Path(path).name}. Её можно открыть для обучения.")

    def require_edit(self, alignment=False):
        if self.frames:
            raise ValueError("Карта используется эталонными кадрами. Для другой геометрии откройте отдельную копию JSON карты.")
        if self.faces and self.face_view.get() not in SIDES:
            raise ValueError("Для редактирования выберите вид TOP или BOTTOM.")
        if alignment and self.cad_board.owners():
            raise ValueError("Сначала снимите привязки площадок или вернитесь к карте до привязки.")

    @property
    def cad_board(self):
        return self.faces.get(self.face_view.get(), self.board) if self.faces else self.board

    def update_face_controls(self):
        self.face_choice.configure(state='readonly' if self.faces else 'disabled')
        if self.faces:
            self.datum_button.grid()
            self.datum_info.configure(text=' · '.join(
                f"{side}: " + ("точка задана" if self.datums[side] is not None else "выберите общую точку")
                for side in SIDES))
        else:
            self.datum_button.grid_remove()
            self.datum_info.configure(text='')

    def toggle_faces(self):
        if self.frames or (self.faces and (self.faces['BOTTOM'].pads or self.faces['BOTTOM'].parts)):
            self.two_faces.set(self.faces is not None)
            raise ValueError("Тип платы меняется до обучения. Сохраните двухстороннюю карту с данными BOTTOM отдельным файлом.")
        if self.two_faces.get():
            if any(p['side'] == 'BOTTOM' for p in self.board.parts.values()):
                self.faces = {'TOP': Board(), 'BOTTOM': self.board}
                self.face_view.set('BOTTOM')
            else:
                self.faces = {'TOP': self.board, 'BOTTOM': Board()}
                self.face_view.set('TOP')
        else:
            references = self.board.references
            self.board = self.faces['TOP']
            self.board.references = references
            self.faces = None
            self.face_view.set('TOP')
        self.datums = dict.fromkeys(SIDES)
        self.board_history.clear()
        self.refresh_cad()
        self.change_face()
        self.touch()

    def change_face(self):
        self.board_ref = ''
        self.align_at = None
        if not (self.mode.get() == 'datum' and self.faces and self.face_view.get() in SIDES):
            self.mode.set('bind')
        self.board_view.rotate_view(self.cad_board.view_angle)
        self.refresh_lists()
        self.fit_board()

    def refresh_cad(self):
        if self.faces:
            references = self.board.references
            self.board = Board.stack(self.faces['TOP'], self.faces['BOTTOM'], self.datums)
            self.board.references = references
        for photo in self.board.references.get('photos', {}).values():
            for p in photo['positions']:
                if p['ref'] not in self.board.parts:
                    p['ref'] = ''
        self.update_face_controls()
        self.refresh_lists()

    def remember_board(self):
        faces = self.faces or {'TOP': self.board}
        snapshot = {side: (b.pads.copy(), deepcopy(b.parts), b.matrix, b.layer, b.view_angle)
                    for side, b in faces.items()}
        self.board_history.append((snapshot, dict(self.datums), deepcopy(self.board.references)))
        del self.board_history[:-15]

    def undo_board(self):
        if self.frames:
            self.require_edit()
        if self.board_history:
            snapshot, self.datums, references = self.board_history.pop()
            faces = {side: Board(pads, parts, matrix, layer, view_angle=angle)
                     for side, (pads, parts, matrix, layer, angle) in snapshot.items()}
            faces['TOP'].zones_pdf = self.board.zones_pdf
            if self.faces:
                self.faces = faces
            else:
                self.board = faces['TOP']
            self.board.references = references
            self.reference_thumbs.clear()
            self.align_at = None
            self.board_view.rotate_view(self.cad_board.view_angle)
            self.refresh_cad()
            self.select_first_pending()
            self.touch()
            self.status.set("Последнее изменение карты отменено.")

    def import_gerber(self):
        self.require_edit(alignment=True)
        path = filedialog.askopenfilename(parent=self, filetypes=[('Маски и архивы',
            '*.gbr *.ger *.art *.gts *.gbs *.smt *.smb *.zip'), ('Все файлы', '*.*')])
        if not path:
            return
        p = Path(path)
        name = p.name
        if p.suffix.lower() == '.zip':
            with ZipFile(p) as z:
                names = [n for n in z.namelist() if not n.endswith('/') and Path(n).suffix.lower()
                         not in ('.pdf', '.xls', '.xlsm', '.xlsx', '.png', '.jpg')]
                if not names:
                    raise ValueError("В архиве нет слоёв Gerber.")
                names.sort(key=lambda n: (Path(n).suffix.lower() not in ('.gts', '.gbs', '.smt', '.smb'), n))
                member = choose_layer(self, names)
                if not member:
                    return
                data, name = z.read(member), Path(member).name
        else:
            data = p.read_bytes()
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            with warnings.catch_warnings(record=True) as notes:
                pads = read_gerber(decode_text(data))
        finally:
            self.configure(cursor='')
        if notes:
            details = '\n'.join(str(w.message)[:180] for w in notes[:3])
            if not messagebox.askokcancel("Чтение Gerber", f"Парсер сообщил о замечаниях:\n{details}\n\nИспользовать показанную геометрию?", parent=self):
                return
        self.remember_board()
        self.cad_board.pads, self.cad_board.layer = pads, name
        self.cad_board.reindex()
        if self.faces:
            self.datums[self.face_view.get()] = None
        self.align_at = None
        self.refresh_cad()
        self.fit_board()
        self.touch()
        self.status.set(f"{name} · {len(pads)} площадок.")

    def import_references(self):
        if self.frames:
            raise ValueError('Загрузите папку эталонов до совмещения кадров или смените эталонную плату.')
        if not self.board.pads or not self.board.parts:
            raise ValueError('Сначала загрузите и совместите Gerber и PnP.')
        path = filedialog.askdirectory(parent=self, title='Эталонные снимки одной платы', mustexist=True)
        if not path:
            return
        if self.board.references and not messagebox.askokcancel('Привязки эталонов',
                'Заменить текущие снимки и их привязки?', parent=self):
            return
        folder = Path(path)
        files = [(p.name, p) for p in contents(folder)[0]]
        photos = waiting(self, 'Загрузка эталонных снимков…', lambda: load_references(files))
        loaded = {k: p for k, p in photos.items() if 'image' in p}
        if not loaded:
            raise ValueError('Нет читаемых снимков. Проверьте формат и уникальность имён без расширения.')
        self.remember_board()
        self.board.references = dict(source=folder.name or 'Эталоны', photos=loaded)
        self.reference_thumbs.clear()
        self.map_photo.set('')
        self.photos_on.set(True)
        self.select_first_pending()
        self.refresh_lists()
        self.touch()
        self.status.set(f'Загружено кадров: {len(loaded)}. Выберите компонент и нажмите «Изменить привязки…».')
        if len(loaded) != len(photos):
            skipped = [f"{k} — {p['error']}" for k, p in photos.items() if 'error' in p]
            messagebox.showwarning('Пропущенные кадры', '\n'.join(skipped), parent=self)

    def edit_references(self):
        if self.frames or not self.board.references:
            return
        ref = self.board_ref
        if ref and self.faces and self.face_view.get() == 'BOTTOM':
            ref = BOTTOM_REF + ref
        result = ReferenceEditor(self, self.board.references, self.board.parts, ref).result
        photos = self.board.references['photos']
        if result is None or all(rows == photos[key]['positions'] for key, rows in result.items()):
            return
        self.remember_board()
        for key, rows in result.items():
            photos[key]['positions'] = rows
        self.reference_thumbs.clear()
        self.select_first_pending()
        self.refresh_lists()
        self.touch()

    def pending_photos(self):
        aligned = {f.get('reference_key') for f in self.frames}
        return {key: photo for key, photo in self.board.references.get('photos', {}).items()
                if key not in aligned and 'image' in photo and any(p['ref'] for p in photo['positions'])}

    def select_first_pending(self):
        pending = self.pending_photos()
        self.select_frame(-1, pending=self.pending_key if self.pending_key in pending else next(iter(pending), None))

    def choose_reference_frame(self):
        index = self.frame_combo.current()
        if index < len(self.frames):
            self.select_frame(index)
        else:
            self.select_frame(-1, pending=list(self.pending_photos())[index-len(self.frames)])

    def import_pnp(self):
        self.require_edit(alignment=not self.faces)
        path = filedialog.askopenfilename(parent=self, filetypes=[('Текстовый PnP', '*.txt *.csv *.tsv *.pos'),
                                                                 ('Все файлы', '*.*')])
        if not path:
            return
        side = self.face_view.get() if self.faces else (
            'BOTTOM' if Path(self.board.layer).suffix.lower() in ('.gbs', '.smb') else 'TOP')
        dialog = PnpDialog(self, decode_text(Path(path).read_bytes()), side, self.faces is not None)
        self.wait_window(dialog)
        if dialog.result:
            if self.faces:
                groups = {}
                for p in dialog.result.values():
                    key = f"{p['board']}/{p['ref']}" if p['board'] else p['ref']
                    group = groups.setdefault(p['side'], {})
                    if key in group:
                        raise ValueError(f"Позиция {key} повторяется на стороне {p['side']}.")
                    group[key] = p
                for face in groups:
                    if self.faces[face].owners():
                        raise ValueError(f"На стороне {face} есть привязанные площадки. Сначала снимите привязки.")
                self.remember_board()
                for face, parts in groups.items():
                    self.faces[face].parts, self.faces[face].matrix = parts, IDENTITY
            else:
                self.remember_board()
                self.board.parts, self.board.matrix = dialog.result, IDENTITY
            self.align_at = None
            self.refresh_cad()
            self.fit_board()
            self.touch()
            self.status.set(f"Загружено позиций PnP: {len(dialog.result)}.")

    def refresh_lists(self):
        source = self.board.references
        self.switch_board_button.state(['!disabled' if self.frames or source else 'disabled'])
        self.program_label.state(['!disabled' if source else 'disabled'])
        if source:
            names = ['Все кадры', *(key for key, photo in source['photos'].items() if 'image' in photo)]
            self.map_photo.configure(values=names)
            if self.map_photo.get() not in names:
                self.map_photo.current(0)
            self.map_photo.grid()
        else:
            self.map_photo.grid_remove()
        self.edit_refs.state(['!disabled' if source and not self.frames else 'disabled'])
        if source and not self.frames:
            self.place_component.grid()
        else:
            self.place_component.grid_remove()
        pending = self.pending_photos()
        if self.pending_key is not None and self.pending_key not in pending:
            self.select_frame(-1, pending=next(iter(pending), None))
        self.fill_parts()
        training_refs = self.board.parts.keys()
        if source:
            assigned = {p['ref'] for photo in source['photos'].values() if 'image' in photo for p in photo['positions']}
            assigned.update(ref for f in self.frames for ref in f['targets'])
            training_refs = [ref for ref in self.board.parts if ref in assigned]
        linked = sorted(training_refs, key=lambda ref: not bool(self.board.parts[ref]['pins']))
        self.ref_combo.configure(values=linked)
        if self.inspect_ref.get() not in linked:
            self.inspect_ref.set(linked[0] if linked else '')
        names = [f"{i+1} · {f['name']}" for i, f in enumerate(self.frames)]
        for combo in (self.frame_combo, self.test_combo):
            extra = [f"{p['name']} · совместить" for p in pending.values()] if combo is self.frame_combo else []
            combo.configure(values=names + extra)
            if self.frame:
                combo.current(self.frame_index)
            elif combo is self.frame_combo and self.pending_key in pending:
                combo.current(len(names) + list(pending).index(self.pending_key))
            else:
                combo.set('')
        self.fill_pins()
        self.title_update()
        self.board_view.refresh()
        self.train_view.refresh()

    def fill_parts(self):
        self.part_tree.delete(*self.part_tree.get_children())
        query = self.search.get().casefold()
        counts = Counter(p['ref'] for photo in self.board.references.get('photos', {}).values()
                         if 'image' in photo for p in photo['positions'] if p['ref'])
        prefix = BOTTOM_REF if self.faces and self.face_view.get() == 'BOTTOM' else ''
        for ref, part in self.cad_board.parts.items():
            if query in (ref+' '+part['part']).casefold():
                self.part_tree.insert('', 'end', iid=ref, values=(ref, part['part'], len(part['pins']), counts[prefix+ref] or ''))
        self.part_tree.refresh_sort()
        if self.board_ref and self.part_tree.exists(self.board_ref):
            self.part_tree.selection_set(self.board_ref)
        else:
            self.part_info.configure(text=f"Позиций: {len(self.cad_board.parts)} · площадок: {len(self.cad_board.pads)}")

    def choose_board_ref(self, _event):
        sel = self.part_tree.selection()
        if not sel or sel[0] not in self.cad_board.parts:
            return
        self.board_ref = sel[0]
        if not self.frame and not self.pending_key:
            self.inspect_ref.set(BOTTOM_REF + self.board_ref if self.faces and self.face_view.get() == 'BOTTOM' else self.board_ref)
        p = self.cad_board.parts[self.board_ref]
        x, y = self.cad_board.center(self.board_ref)
        self.part_info.configure(text=f"{self.board_ref} · {p['side']} · X {x:.3f}   Y {y:.3f} мм · PnP {p['angle']:g}°")
        self.board_view.refresh()

    def fit_board(self):
        self.board_view.fit(all_bounds(self.cad_board))

    def draw_cad(self, view):
        if not self.cad_board.pads and not self.cad_board.parts:
            self.empty(view, 'Загрузите маску Gerber и таблицу PnP')
            return
        side = self.face_view.get() if self.faces else None
        underlay = None
        if self.photos_on.get() and self.board.references:
            photos = self.board.references['photos']
            if self.map_photo.current() > 0:
                key = self.map_photo.get()
                photos = {key: photos[key]}
            underlay = map_underlay(view, self.cad_board, photos, self.reference_thumbs, self.board_ref,
                                    prefix=BOTTOM_REF if side == 'BOTTOM' else '',
                                    hidden_prefix=BOTTOM_REF if side == 'TOP' else '')
        draw_board(view, self.cad_board, self.mask_on.get(), self.pnp_on.get(), self.board_ref,
                   bottom_face=side == 'BOTTOM', underlay=underlay)
        if self.faces:
            side = self.face_view.get()
            datum = self.datums.get(side) if side in SIDES else (
                self.datums['TOP'] if None not in self.datums.values() else None)
            if datum is not None:
                view.mark(datum, 'общая точка')
        if self.align_at:
            view.mark(self.align_at, 'центр')

    @staticmethod
    def empty(view, label):
        view.create_text(view.winfo_width()/2, view.winfo_height()/2, text=label, fill=MUTED,
                         font=('Segoe UI', 13), width=max(180, view.winfo_width()-50))

    def change_mode(self):
        self.align_at = None
        if self.mode.get() == 'datum':
            self.mask_on.set(True)
            if self.faces and self.face_view.get() not in SIDES and not self.frames:
                self.face_view.set(next((side for side in SIDES if self.datums[side] is None), 'TOP'))
                self.change_face()
        self.board_view.refresh()
        self.status.set(PAD_MODES[self.mode.get()])

    def orient(self, operation):
        self.require_edit(alignment=True)
        centers = [self.cad_board.center(ref) for ref in self.cad_board.parts]
        if not centers:
            raise ValueError("Загрузите PnP.")
        cx, cy = np.mean(centers, axis=0)
        op = {
            'rotate': (0, -1, 1, 0, cx+cy, cy-cx),
            'x': (-1, 0, 0, 1, 2*cx, 0),
            'y': (1, 0, 0, -1, 0, 2*cy),
        }[operation]
        self.remember_board()
        self.cad_board.matrix = compose(op, self.cad_board.matrix)
        self.refresh_cad()
        self.touch()

    def turn_map(self, layer, degrees):
        if not self.cad_board.pads:
            raise ValueError("Сначала загрузите Gerber.")
        if layer:
            self.require_edit(alignment=True)
        if degrees is None:
            value = simpledialog.askstring('Поворот карты','Угол в градусах. Положительный угол поворачивает влево.',parent=self)
            if value is None:
                return
            try:
                degrees = float(value.replace(',','.'))
            except ValueError:
                raise ValueError("Введите угол в градусах.") from None
        if not degrees % 360:
            return
        if not math.isfinite(degrees):
            raise ValueError("Введите конечный угол.")
        if layer:
            self.remember_board()
            self.cad_board.rotate_gerber(degrees)
            if self.faces:
                self.datums[self.face_view.get()] = None
            self.after_gerber_edit(f"Слой Gerber повёрнут на {degrees:g}°.")
        else:
            self.board_view.rotate_view(self.board_view.angle + degrees)
            if self.faces and (self.frames or self.face_view.get() not in SIDES):
                return
            self.cad_board.view_angle = self.board_view.angle
            if self.faces:
                self.refresh_cad()
            self.touch()
            self.status.set(f"Угол вида карты {self.board_view.angle:g}°.")

    def mirror_gerber(self, horizontal):
        self.require_edit(alignment=True)
        if not self.cad_board.pads:
            raise ValueError("Сначала загрузите Gerber.")
        self.remember_board()
        matrix = self.cad_board.mirror_gerber(horizontal)
        side = self.face_view.get()
        if self.faces and self.datums[side] is not None:
            self.datums[side] = xy(matrix, self.datums[side])
        direction = "слева направо" if horizontal else "сверху вниз"
        self.after_gerber_edit(f"Слой Gerber отражён {direction}.")

    def after_gerber_edit(self, message):
        self.align_at = None
        self.refresh_cad()
        self.fit_board()
        self.touch()
        self.status.set(message + " Доступна отмена шага.")

    def unbind_part(self):
        self.require_edit()
        p = self.cad_board.parts.get(self.board_ref)
        if p and p['pins']:
            self.remember_board()
            p['pins'] = []
            self.touch()
            self.refresh_cad()

    def cad_start(self, e):
        self.board_view.focus_set()
        self.press = e.x, e.y
        self.last_drag = self.press

    def rubber(self, view, e):
        if not getattr(self, 'press', None):
            return
        view.delete('rubber')
        view.create_rectangle(*self.press, e.x, e.y, outline=SELECT, dash=(5, 3), width=2, tags='rubber')

    def cad_drag(self, e):
        if self.mode.get() == 'move':
            if not self.frames and not self.cad_board.owners() and self.pnp_on.get():
                x, y = self.last_drag
                self.board_view.move('pnp', e.x-x, e.y-y)
                self.last_drag = e.x, e.y
        else:
            self.rubber(self.board_view, e)

    def drag_region(self, view, e):
        start = self.press
        self.press = None
        view.delete('rubber')
        a, b = view.world(*start), view.world(e.x, e.y)
        rect = view.selection_box(*start, e.x, e.y)
        return a, b, rect, math.dist(start, (e.x, e.y)) < 4

    def cad_release(self, e):
        if not getattr(self, 'press', None):
            return
        a, b, rect, click = self.drag_region(self.board_view, e)
        mode = self.mode.get()
        if mode == 'place':
            self.require_edit()
            name = simpledialog.askstring('Добавить позицию', 'Позиционное обозначение компонента', parent=self)
            if not name or not name.strip():
                return
            ref = name.strip().upper()
            board = self.cad_board
            if any(k.upper() == ref for k in board.parts):
                raise ValueError(f'Позиция {ref} уже есть на этой карте.')
            side = self.face_view.get() if self.faces else next((p['side'] for p in board.parts.values()), 'TOP')
            x, y = xy(inverse(board.matrix), b)
            self.remember_board()
            board.parts[ref] = dict(ref=ref, part='', x=x, y=y, angle=0, side=side, board='', pins=[])
            self.board_ref = ref
            self.search.set('')
            self.mode.set('bind')
            self.refresh_cad()
            self.touch()
            self.edit_references()
            return
        if mode == 'datum':
            self.require_edit()
            if not self.mask_on.get() or not self.cad_board.pads:
                self.status.set("Для выбора общей площадки загрузите и включите слой Gerber этой стороны.")
                return
            hits = self.cad_board.datum_features(Point(b) if click else rect)
            if len(hits) != 1:
                self.status.set("В выделении несколько площадок. Обведите только одно переходное отверстие."
                                if hits else "Площадка не выбрана. " + PAD_MODES['datum'])
                return
            side = self.face_view.get()
            other = 'BOTTOM' if side == 'TOP' else 'TOP'
            self.remember_board()
            if None not in self.datums.values():
                self.datums[other] = None
            self.datums[side] = tuple(hits[0].centroid.coords[0])
            self.refresh_cad()
            self.touch()
            if self.datums[other] is None:
                if self.faces[other].pads:
                    self.face_view.set(other)
                    self.change_face()
                self.status.set(f"Центр на {side} отмечен. На {other} выберите то же переходное отверстие или площадку.")
            else:
                self.mode.set('bind')
                self.status.set("TOP и BOTTOM совмещены по центрам выбранных площадок. Проверьте вид «Совмещённо».")
            return
        if click:
            if not self.cad_board.parts or not self.pnp_on.get():
                return
            ref = min(self.cad_board.parts, key=lambda k: math.dist(self.cad_board.center(k), b))
            center = self.cad_board.center(ref)
            if math.dist(center, b)*self.board_view.scale > 14:
                self.status.set("Приблизьте карту и щёлкните по зелёному центру PnP.")
                return
            if mode == 'align' and self.align_at:
                self.shift(self.align_at[0]-center[0], self.align_at[1]-center[1])
                self.align_at = None
                self.mode.set('bind')
                self.status.set(f"PnP совмещён по {ref}. {PAD_MODES['bind']}")
            self.board_ref = ref
            self.search.set('')
            self.part_tree.selection_set(ref)
            self.part_tree.see(ref)
            return
        if mode == 'move':
            if not self.pnp_on.get():
                raise ValueError("Включите слой PnP.")
            self.shift(b[0]-a[0], b[1]-a[1])
            return
        self.require_edit(alignment=mode == 'align')
        keys = [k for k in self.cad_board.query(rect) if rect.covers(self.cad_board.pads[k])]
        refs = [ref for ref in self.cad_board.parts if rect.covers(Point(self.cad_board.center(ref)))]
        if mode == 'align' and keys and self.mask_on.get():
            self.align_at = tuple(union_all([self.cad_board.pads[k] for k in keys]).envelope.centroid.coords[0])
            self.pnp_on.set(True)
            self.status.set("Теперь щёлкните центр соответствующей позиции PnP.")
            self.board_view.refresh()
            return
        if mode == 'remove':
            self.remember_board()
            if self.mask_on.get():
                free = set(keys).difference(self.cad_board.owners())
                for pin in free:
                    del self.cad_board.pads[pin]
                self.cad_board.reindex()
                self.status.set(f"Убрано свободных площадок: {len(free)}.")
            elif self.pnp_on.get():
                free = [ref for ref in refs if not self.cad_board.parts[ref]['pins']]
                for ref in free:
                    del self.cad_board.parts[ref]
                self.status.set(f"Убрано свободных позиций: {len(free)}.")
        elif mode == 'bind':
            if not (self.mask_on.get() and self.pnp_on.get() and keys):
                raise ValueError("Включите оба слоя и полностью обведите площадки компонента.")
            if len(refs) == 1:
                ref = refs[0]
            elif self.board_ref in refs:
                ref = self.board_ref
            else:
                raise ValueError("В рамке должна быть одна позиция PnP. Если их несколько, сначала выберите нужную в таблице.")
            self.remember_board()
            matched, skipped = self.cad_board.bind(ref, keys, self.repeat.get())
            self.board_ref = ref
            self.status.set(f"{ref}: {len(keys)} площадок. Связано позиций: {len(matched)}. "
                            f"Без совпадения геометрии: {len(skipped)}"+(f" ({', '.join(skipped[:5])})" if skipped else ""))
        else:
            self.status.set("Полностью обведите площадки на видимом слое Gerber.")
            return
        self.refresh_cad()
        self.touch()

    def shift(self, dx, dy):
        self.require_edit(alignment=True)
        self.remember_board()
        self.cad_board.matrix = compose((1, 0, 0, 1, dx, dy), self.cad_board.matrix)
        self.touch()
        self.refresh_cad()

    def part_bounds(self, ref, matrix=IDENTITY, frame=None, *, board=None):
        board = self.board if board is None else board
        p = board.parts.get(ref)
        if not p:
            return None
        geoms = ([pad_geometry(board, frame, k) for _, k in numbered_pins(board, frame, ref)]
                 if frame is not None else [board.pads[k] for k in p['pins']])
        region = box(*total_bounds(geoms)) if geoms else Point(board.center(ref)).buffer(1)
        x0, y0, x1, y1 = affine_transform(region, matrix).bounds
        margin = max(x1-x0, y1-y0)*.6
        return x0-margin, y0-margin, x1+margin, y1+margin

    def zoom_part(self, view, ref):
        if view is self.train_view and self.pending_key:
            photo = self.board.references['photos'][self.pending_key]
            pos = next((p for p in photo['positions'] if p['ref'] == ref), None)
            view.fit(crop_box(photo['size'], pos['bounds'] if pos else None))
            return
        if view is self.train_view and not self.frame and self.show_zones.get():
            preview = self.zone_preview
            preview.center = preview.drag = None
            preview.zoom = max(2., preview.zoom)
            preview.refresh()
            return
        matrix = self.frame['matrix'] if view is self.train_view and self.frame else IDENTITY
        view.fit(self.part_bounds(ref, matrix, self.training_frame() if view is self.train_view else None,
                                  board=self.cad_board if view is self.board_view else self.board))

    @staticmethod
    def fit_image(view, image):
        view.fit((0, 0, *image.size) if image else None)

    def add_frame(self, suggested=None):
        if not self.board.parts or not self.board.pads:
            raise ValueError("Для обучения загрузите карту платы с маской и позициями PnP.")
        if self.faces and (not all(b.pads for b in self.faces.values()) or None in self.datums.values()):
            raise ValueError("Загрузите оба Gerber и отметьте одну общую точку на TOP и BOTTOM.")
        path = suggested or filedialog.askopenfilename(parent=self, title='Эталонный снимок исправной платы', filetypes=IMAGES)
        if not path:
            return
        image, levels = load_image(path)
        ref = self.inspect_ref.get() or self.board_ref
        focus = self.part_bounds(ref, frame=self.frame)
        dialog = AlignmentDialog(self, self.board, image, focus_bounds=focus, board_angle=self.board.view_angle)
        self.wait_window(dialog)
        if dialog.result:
            matrix, anchors, err = dialog.result
            frame = make_frame(Path(path).name, image, levels, matrix, anchors)
            if ref in self.board.parts and photo_interior(image.size, matrix).covers(Point(self.board.center(ref))):
                frame['reference_ref'] = ref
            apply_defaults(self.board, frame)
            self.frames.append(frame)
            self.select_frame(len(self.frames)-1, component=ref if suggested else None)
            self.refresh_lists()
            self.touch()
            self.status.set(f"Эталон привязан по {len(anchors)} парам. Выберите компонент на снимке и площадки для обучения.")

    def realign(self):
        if self.pending_key:
            if self.faces and (None in self.datums.values() or not all(b.pads for b in self.faces.values())):
                raise ValueError('Загрузите оба Gerber и укажите общую точку TOP и BOTTOM на карте.')
            key = self.pending_key
            photo = self.board.references['photos'][key]
            ref = self.inspect_ref.get()
            dialog = AlignmentDialog(self, self.board, self.reference, focus_bounds=self.part_bounds(ref),
                                     board_angle=self.board.view_angle)
            pos = next((p for p in photo['positions'] if p['ref'] == ref), None)
            if pos and pos['bounds']:
                dialog.views[1].fit(crop_box(photo['size'], pos['bounds']))
            self.wait_window(dialog)
            if dialog.result:
                matrix, anchors, err = dialog.result
                frame = {k: photo[k] for k in ('image','levels','size','name')}
                frame.update(reference_key=key, matrix=matrix, anchors=anchors, targets=[], rules={}, groups={},
                             outlines={}, ignore=[], added={}, removed=[], local_ignore={})
                refs = [p['ref'] for p in photo['positions'] if p['ref']]
                apply_defaults(self.board, frame, {r: self.board.training_defaults[r] for r in refs
                                                   if r in self.board.training_defaults})
                frame['targets'] = refs
                self.frames.append(frame)
                self.select_frame(len(self.frames)-1, component=ref if ref in refs else refs[0])
                self.refresh_lists()
                self.touch()
                self.status.set(f"{photo['name']} совмещён. Позиций: {len(refs)}. СКО {err:.2f} пикс.")
            return
        if not self.frame:
            raise ValueError("Добавьте эталонный кадр.")
        a, b, d, e = self.frame['matrix'][:4]
        dialog = AlignmentDialog(self, self.board, self.reference, anchors=self.frame['anchors'],
                                 focus_bounds=self.part_bounds(self.inspect_ref.get(), frame=self.frame),
                                 board_angle=self.board.view_angle, mirror_y=a*e-b*d < 0)
        self.wait_window(dialog)
        if dialog.result:
            self.remember_frame()
            self.frame['matrix'], self.frame['anchors'], err = dialog.result
            profiles = ({r: self.board.training_defaults[r] for r in self.frame['targets']
                         if r in self.board.training_defaults} if self.frame.get('reference_key') else None)
            apply_defaults(self.board, self.frame, profiles)
            self.after_training(f"Привязка обновлена. СКО {err:.2f} пикселя.")

    def select_frame(self, index, *, keep_history=False, component=None, pending=None):
        self.zone_choice = None
        self.frame_index = index
        self.pending_key = pending
        photo = self.board.references.get('photos', {}).get(pending)
        label = (self.frame or {}).get('reference_board', {}).get('label')
        if not label and (not self.frame or self.frame.get('reference_key')):
            label = self.board.references.get('source')
        if self.frame and sharpness_profile(self.frame):
            label = None
        if label:
            self.board_source_label.configure(text=f'Эталонная плата: {label}')
            self.board_source_label.pack(side='top', fill='x', after=self.train_bar)
        else:
            self.board_source_label.pack_forget()
        self.zone_layout()
        profile = self.frame.get('auto_capture',{}) if self.frame else {}
        self.success_limit.set(f"{profile.get('min_success',DEFAULT_SUCCESS):g}")
        self.raw_reference = reference_image(self.frame or photo, original=True) if self.frame or photo else None
        self.reference = adjust_photo(self.raw_reference, self.frame.get('photo')) if self.frame else self.raw_reference
        self.reference_button.state(['!disabled' if self.frame else 'disabled'])
        if not keep_history:
            self.frame_history.clear()
        self.preview_rows.clear()
        self.use_void_training.set(True)
        self.group_name.set('')
        self.training_detail.configure(text='')
        self.cancel_poly()
        self.sample = self.raw_sample = None
        self.sample_tone = NEUTRAL.copy()
        self.sample_name = ''
        self.clear_results()
        if self.frame:
            f = self.frame
            if component is not None:
                self.inspect_ref.set(component)
            elif f['targets']:
                self.inspect_ref.set(f['targets'][0])
            else:
                visible = box(0, 0, *self.reference.size)
                refs = sorted((r for r in self.board.parts if visible.covers(Point(xy(f['matrix'], self.board.center(r))))),
                              key=lambda r: not bool(self.board.parts[r]['pins']))
                self.inspect_ref.set(self.board_ref if self.board_ref in refs else (refs[0] if refs else ''))
        if photo:
            refs = [p['ref'] for p in photo['positions'] if p['ref']]
            self.inspect_ref.set(component if component in refs else refs[0])
        self.load_rule_fields()
        for combo in (self.frame_combo, self.test_combo):
            if self.frame and index < len(combo.cget('values')):
                combo.current(index)
            elif photo:
                i = len(self.frames) + list(self.pending_photos()).index(pending)
                if combo is self.frame_combo and i < len(combo.cget('values')):
                    combo.current(i)
                else:
                    combo.set('')
            elif not self.frame:
                combo.set('')
        self.fill_pins()
        if component is not None and not photo:
            self.zoom_part(self.train_view, component)
        else:
            self.after_idle(lambda: self.fit_image(self.train_view, self.reference))
        self.train_view.refresh()

    def set_training_ref(self, ref, zoom=False):
        self.cancel_poly()
        self.preview_rows = {k:r for k,r in self.preview_rows.items() if 'reference_outline' in r}
        self.training_detail.configure(text='')
        self.inspect_ref.set(ref)
        self.use_void_training.set(True)
        self.group_name.set('')
        self.load_rule_fields()
        self.fill_pins()
        if zoom and self.frame:
            self.zoom_part(self.train_view, ref)
        self.train_view.refresh()

    def fill_pins(self):
        self.pin_tree.delete(*self.pin_tree.get_children())
        self.source_info.configure(text='Выберите одну площадку-образец.')
        frame = self.training_frame()
        p = self.board.parts.get(self.inspect_ref.get())
        if not frame or not p:
            self.group_combo.configure(values=())
            return
        active = numbered_pins(self.board, frame, self.inspect_ref.get())
        field = photo_interior(frame['size'], frame['matrix'])
        for n, pin in active:
            rule = frame['rules'].get(pin)
            kind = '—'
            if rule:
                if rule.get('pad_method') == 'roi':
                    kind = 'ROI'
                elif rule.get('pad_method') == 'edge':
                    kind = 'Граница'
                elif 'area_delta' in rule:
                    kind = 'Прежнее'
                else:
                    kind = 'BGA' if rule['bga'] else 'Контакт'
            method = frame.get('training_methods', {}).get(pin, (rule or {}).get('pad_method', 'paste' if rule else 'auto'))
            status = self.preview_rows.get(pin, {}).get('status', '—')
            if not field.contains_properly(pad_geometry(self.board, frame, pin)):
                status = SKIPPED
            self.pin_tree.insert('', 'end', iid=pin, values=(n, frame['groups'].get(pin, ''),
                                 kind, TRAINING_LABELS[method], status), tags=(status,))
        self.pin_tree.refresh_sort()
        self.group_combo.configure(values=sorted({frame['groups'][k] for _, k in active if k in frame['groups']}))

    def default_rule(self, ref=None):
        part = self.board.parts.get(self.inspect_ref.get() if ref is None else ref, {})
        return dict(DEFAULT_RULE, bga='BGA' in part.get('part', '').upper())

    def displayed_rule(self, pin):
        return self.preview_rows.get(pin, {}).get('rule') or self.frame['rules'].get(pin, {})

    def choose_pad_method(self, _event):
        combo = self.method_boxes['pad_method']
        pins = self.pin_tree.selection()
        if self.frame and pins and combo.current() >= 0:
            method = tuple(RULE_METHODS['pad_method'])[combo.current()]
            previous = self.frame.get('training_methods', {})
            if any(previous.get(k) != method for k in pins):
                self.remember_frame()
                self.frame['training_methods'] = previous | dict.fromkeys(pins, method)
                for pin in pins:
                    self.preview_rows.pop(pin, None)
                    self.pin_tree.set(pin, 'Обучение', TRAINING_LABELS[method])
                    if not self.pin_tree.tag_has(SKIPPED, pin):
                        self.pin_tree.set(pin, 'На эталоне', '—')
                        self.pin_tree.item(pin, tags=())
                self.pin_tree.refresh_sort()
                self.touch()
                self.show_training_detail(pins)
                self.train_view.refresh()
                self.status.set(f'Способ обучения выбран для площадок · {len(pins)}. {combo.get()}.')
        self.show_rule_panels()

    def show_rule_panels(self, _event=None):
        mode = self.method_boxes['pad_method'].get()
        void_mode = self.method_boxes['void_method'].get()
        for panel, visible in ((self.paste_panel,mode not in (PAD_METHODS['roi'],'—')),
                               (self.roi_panel,mode == PAD_METHODS['roi']),
                               (self.color_panel,void_mode == VOID_METHODS['color']),
                               (self.edge_panel,void_mode == VOID_METHODS['contour'])):
            if visible:
                panel.grid()
            else:
                panel.grid_remove()
        for key, widgets in self.paste_levels.items():
            for widget in widgets:
                if (key == 'paste_edge') == (mode == PAD_METHODS['edge']):
                    widget.grid()
                else:
                    widget.grid_remove()
        tabs = self.training_tabs
        self.after_idle(lambda: tabs.configure(height=tabs.nametowidget(tabs.select()).winfo_reqheight()))

    def load_rule_fields(self, pins=()):
        defaults = self.default_rule()
        rules = [self.displayed_rule(pin) for pin in pins] or [{}]
        for key, combo in self.method_boxes.items():
            values = {r.get(key,defaults[key]) for r in rules}
            if key == 'pad_method' and pins:
                preferences = self.frame.get('training_methods', {})
                values = {preferences.get(k, r.get(key, 'paste' if r else 'auto')) for k,r in zip(pins, rules)}
            combo.set(RULE_METHODS[key][values.pop()] if len(values) == 1 else '—')
        self.show_rule_panels()
        for key, var in self.param.items():
            values = {rule.get(key, defaults[key]) for rule in rules}
            if key == 'bga':
                var.set(int(values.pop()) if len(values) == 1 else -1)
                self.bga_check.state(['alternate' if var.get() == -1 else '!alternate'])
            else:
                value = values.pop() if len(values) == 1 else '—'
                var.set('' if value is None else value)
        enabled = {'void_contrast' in rule or 'void_contrast' not in self.frame['rules'].get(pin, {})
                   for pin, rule in zip(pins, rules)}
        mode = -1 if len(enabled) > 1 else int(next(iter(enabled), True))
        self.use_void_training.set(mode)
        self.void_check.state(['alternate' if mode == -1 else '!alternate'])

    def pin_selected(self, _event):
        selected = self.pin_tree.selection()
        if self.frame and selected:
            pin = selected[0]
            self.load_rule_fields(selected)
            if len(selected) == 1:
                self.group_name.set(self.frame['groups'].get(pin, ''))
        label = ('Образец — площадка '+str(self.pin_tree.item(selected[0], 'values')[0])
                 if len(selected) == 1 else 'Выберите одну площадку-образец.')
        self.source_info.configure(text=label)
        self.show_training_detail(selected)
        self.train_view.refresh()

    def show_training_detail(self, selected):
        rows = [self.preview_rows[k] for k in selected if k in self.preview_rows]
        if len(selected) == 1 and self.pin_tree.tag_has(SKIPPED, selected[0]):
            self.training_detail.configure(text="Площадка пропущена в этом кадре. Контур касается края или выходит за снимок.")
        elif rows:
            self.training_detail.configure(text=metric_text(rows[0]) if len(rows)==1 else
                ' · '.join(f'{k}: {n}' for k,n in Counter(r['status'] for r in rows).items()))
        else:
            model = self.frame['rules'].get(selected[0], {}) if self.frame and len(selected)==1 else {}
            hint = ('Сравнение ROI с эталоном.' if model.get('pad_method') == 'roi' else
                    'Внешняя граница припоя по перепаду яркости.' if model.get('pad_method') == 'edge' else
                    'Поиск пустот по замкнутым контурам.' if model.get('void_method') == 'contour' else
                    'Распознавание пустот обучено по снимку.' if 'void_contrast' in model else '')
            if model and len(selected) == 1:
                pin = selected[0]
                bank = self.frame.get('examples', ())
                if model.get('pad_method') == 'roi':
                    count = sum(pin in e['roi'] for e in bank)
                else:
                    shapes = [e['contours'][pin] for e in bank if pin in e['contours']]
                    signature = contour_basis(pad_geometry(self.board, self.frame, pin), *paste_setting(model)) if shapes else None
                    count = sum(v['basis'] == signature for v in shapes)
                    if count < len(shapes):
                        hint += f' Повторно обучите контуры после правки · {len(shapes)-count}.'
                if count:
                    hint = f'{hint} Дополнительных образцов {count}.'.strip()
            self.training_detail.configure(text=hint)

    def select_active_pins(self, pins):
        self.pin_tree.selection_set([pin for pin in pins if not self.pin_tree.tag_has(SKIPPED, pin)])

    def select_all_pins(self):
        self.select_active_pins(self.pin_tree.get_children())
        return 'break'

    def selected_pins(self):
        pins = self.pin_tree.selection()
        if not self.frame or not pins:
            raise ValueError("Выберите площадки в таблице или обведите их на снимке.")
        return pins

    def remember_frame(self, whole_group=False, *, indices=None):
        if indices is None:
            indices = range(len(self.frames)) if whole_group else [self.frame_index]
        states = {i: deepcopy(self.frames[i]) if i < len(self.frames) else None for i in indices}
        defaults = deepcopy(self.board.training_defaults) if whole_group else None
        self.frame_history.append((states, defaults))
        del self.frame_history[:-15]

    def after_training(self, text, selection=(), measured=None):
        self.touch()
        self.clear_results()
        if measured is None:
            # A changed outline or exclusion can also affect a neighbour's bridge result.
            saved = self.frame['rules']
            rules = {k: saved.get(k, row['rule'] if row.get('draft') and 'reference_outline' not in row else None)
                     for k, row in self.preview_rows.items()}
            rules.update({k: saved[k] for k in selection if k in saved})
            measured = self.measure_reference(rules) if rules else []
            self.preview_rows.clear()
        self.fill_pins()
        if selection:
            self.pin_tree.selection_set(selection)
            if len(selection) == 1:
                self.pin_tree.see(selection[0])
        self.show_measurements(measured)
        self.status.set(text)

    def assign_group(self):
        pins = self.selected_pins()
        name = self.group_name.get().strip()
        if not name:
            raise ValueError("Введите название группы.")
        self.remember_frame()
        for pin in pins:
            self.frame['groups'][pin] = name
        self.after_training(f"Группа «{name}»: назначено площадок {len(pins)}.", pins)

    def select_group(self):
        if not self.frame:
            return
        name = self.group_name.get().strip()
        pins = [k for k in self.pin_tree.get_children() if self.frame['groups'].get(k) == name]
        if not pins:
            raise ValueError("Выберите существующую группу этого компонента.")
        self.select_active_pins(pins)
        self.status.set(f"Выделена группа «{name}». Задайте общие параметры и нажмите «Обучить».")

    def single_pad(self):
        selected = self.selected_pins()
        if len(selected) != 1:
            raise ValueError("Щёлкните без Ctrl по одной изменённой площадке в таблице или на снимке.")
        return selected[0]

    def apply_to_pads(self):
        pin = self.single_pad()
        ref, name = self.inspect_ref.get(), self.group_name.get().strip()
        rule = None
        if self.copy_limits.get():
            source = self.rules_from_form([pin], modern=True)[pin]
            keys = GROUP_PARAMETERS[self.rule_choice.get()] or DEFAULT_RULE.keys()
            rule = {k: source[k] for k in keys}
        self.remember_frame()
        try:
            updated = apply_pad_group(self.board, self.frame, ref, pin, name, contour=self.copy_contour.get(),
                                      rule=rule, voids=self.copy_voids.get())
        except ValueError:
            self.frame_history.pop()
            raise
        self.after_training(f"{ref} · группа «{name}» · обновлено других площадок {len(updated)}. Доступна отмена.", [pin])

    def preview_group(self):
        ref, name = self.inspect_ref.get(), self.group_name.get().strip()
        if not self.frame or not name:
            raise ValueError("Выберите группу площадок.")
        pins = [k for _, k in numbered_pins(self.board,self.frame,ref) if self.frame['groups'].get(k) == name]
        if not pins:
            raise ValueError("В этой группе нет площадок выбранного компонента.")
        self.check_saved(pins, f'{ref} · группа «{name}»')
        self.select_active_pins(pins)

    def check_reference(self):
        pins = self.pin_tree.get_children()
        if not pins:
            raise ValueError("Выберите эталонный кадр и компонент с площадками.")
        self.check_saved(pins, self.inspect_ref.get())

    def check_saved(self, pins, title):
        rows = self.measure_reference({k: self.frame['rules'].get(k) for k in pins})
        self.show_measurements(rows)
        counts = Counter(r['status'] for r in rows)
        self.status.set(f"{title} · эталон по сохранённым правилам · " + ' · '.join(f'{k} {n}' for k,n in counts.items()))

    def next_deviation(self):
        pins = self.pin_tree.get_children()
        selected = self.pin_tree.selection()
        start = pins.index(selected[0]) + 1 if len(selected) == 1 else 0
        for pin in pins[start:] + pins[:start]:
            if self.preview_rows.get(pin, {}).get('status') == 'Отклонение':
                self.pin_tree.selection_set(pin)
                self.pin_tree.focus(pin)
                self.pin_tree.see(pin)
                bounds = affine_transform(pad_geometry(self.board, self.training_frame(), pin), self.frame['matrix']).bounds
                x0, y0, x1, y1 = bounds
                margin = max(x1-x0, y1-y0, 4) * 1.5
                self.train_view.fit((x0-margin, y0-margin, x1+margin, y1+margin))
                return
        self.status.set("Среди измеренных площадок отклонений нет." if self.preview_rows else
                        "Нажмите «Проверить» для проверки компонента по его обучению.")

    def train_photo(self, sample=False):
        if sample:
            selected = self.result_tree.selection()
            if not selected or self.sample_matrix is None:
                raise ValueError("Выполните проверку и выберите одну площадку в результатах.")
            pin = selected[0]
            row = next(r for r in self.results if r['pin'] == pin)
            ref, index = row['ref'], row['index']
            photo, matrix, name = self.sample, self.sample_matrix, self.sample_name
            saved = self.frame['rules'].get(pin, {})
            values = {k:v for k,v in saved.items() if k in DEFAULT_RULE or k == 'void_contrast'}
            rule = contact_rule(**values)
        else:
            pin = self.single_pad()
            ref = self.inspect_ref.get()
            index = self.pin_tree.item(pin, 'values')[0]
            photo, matrix, name = self.reference, self.frame['matrix'], self.frame['name']
            rule = self.rules_from_form([pin], modern=True)[pin]
        if rule.get('pad_method') == 'roi':
            raise ValueError("Для сравнения ROI задайте область во вкладке «Площадки» и допуски разницы яркости. Для поиска пустот выберите «Контур пасты».")
        contact = PhotoContact(self.board, self.frame, ref, pin, photo, matrix, rule)
        dialog = PhotoDialog(self, contact, f'{ref} · площадка {index} · {name}')
        self.wait_window(dialog)
        if dialog.result is None:
            return
        fitted, outline, voids = dialog.result
        self.remember_frame()
        if ref not in self.frame['targets']:
            self.frame['targets'].append(ref)
        if outline is not None:
            self.frame['outlines'][pin] = outline
        self.frame['rules'][pin] = fitted
        if fitted['pad_method'] != rule['pad_method']:
            self.frame.setdefault('training_methods', {})[pin] = fitted['pad_method']
        if sample:
            if self.inspect_ref.get() != ref:
                self.set_training_ref(ref)
            self.tabs.select(self.train_tab)
        self.use_void_training.set(True)
        self.copy_contour.set(outline is not None)
        self.copy_limits.set(outline is not None or contact.auto_paste)
        self.copy_voids.set(voids)
        contour_setting = 'Контур по границе' if fitted['pad_method'] == 'edge' else 'Порог припоя'
        self.rule_choice.set(contour_setting if outline is not None or contact.auto_paste else 'Все пороги и допуски')
        self.after_training(f"{ref} · площадка {index} обучена по {name}. Перенос доступен во вкладке «Группы площадок».", [pin])
        self.pin_tree.see(pin)

    def rules_from_form(self, pins, modern=False, *, auto_paste=False):
        # A dash in a multiple selection keeps that field individual to each pad.
        fields = {k: v.get() for k, v in self.param.items() if k != 'bga' and v.get() != '—'}
        if auto_paste:
            for key in ('threshold', 'paste_edge'):
                if key in fields:
                    try:
                        contact_rule(**{key:fields[key]})
                    except ValueError:
                        del fields[key]
        bga = self.param['bga'].get()
        if bga != -1:
            fields['bga'] = bool(bga)
        defaults = self.default_rule()
        methods = {k:tuple(RULE_METHODS[k])[c.current()] for k,c in self.method_boxes.items() if c.current() >= 0}
        mode = self.use_void_training.get()
        rules = {}
        for pin in pins:
            previous = self.displayed_rule(pin)
            settings = {**defaults, **{k:v for k,v in previous.items() if k in defaults}}
            values = {**training_rule(self.frame, pin, defaults, settings), **methods}
            if values['pad_method'] == 'auto':
                values['pad_method'] = settings['pad_method']
            if values['pad_method'] == 'roi':
                values.update({k:v for k,v in fields.items() if k in ('roi_min','roi_delta')})
            else:
                unused = {'roi_min','roi_delta'}
                unused.add('threshold' if values['pad_method'] == 'edge' else 'paste_edge')
                unused.update(('void_threshold','void_high') if values['void_method'] == 'contour' else ('void_edge',))
                values.update({k:v for k,v in fields.items() if k not in unused})
            contrast = previous.get('void_contrast')
            if mode == 1 and contrast is None:
                contrast = self.frame['rules'].get(pin, {}).get('void_contrast')
            if contrast is not None and (mode != 0 or values['void_method'] == 'contour' or values['pad_method'] == 'roi'):
                values['void_contrast'] = contrast
            rule = contact_rule(**values)
            if not modern and 'area_delta' in previous and rule == contact_rule(**settings):
                rules[pin] = previous.copy()
                continue
            rules[pin] = rule
        return rules

    def training_frame(self, omit=()):
        outlines = {k:r['reference_outline'] for k,r in self.preview_rows.items() if r.get('reference_outline') and k not in omit}
        return dict(self.frame, outlines={**self.frame['outlines'], **outlines}) if outlines else self.frame

    def toggle_reference_training(self):
        self.discard_reference_preview()
        self.status.set("Выделите нужные площадки или щёлкните по свободному месту для обучения всего кадра."
                        if self.reference_training.get() else "Замер по текущим контурам площадок.")

    def discard_reference_preview(self):
        if any('reference_outline' in r for r in self.preview_rows.values()):
            selected = self.pin_tree.selection()
            self.preview_rows = {k:r for k,r in self.preview_rows.items() if 'reference_outline' not in r}
            self.fill_pins()
            self.pin_tree.selection_set(selected)
            self.load_rule_fields(selected)
            self.show_training_detail(selected)
            self.train_view.refresh()

    def measure_reference(self, rules, frame=None, *, capture_outlines=False):
        frame = self.frame if frame is None else frame
        return inspect_frame(self.board, frame, self.reference, self.reference, frame['matrix'],
                             preview_ref=self.inspect_ref.get(), preview_rules=rules, capture_outlines=capture_outlines)

    def show_measurements(self, rows):
        for row in rows:
            pin = row['pin']
            row['draft'] = row['rule'] != self.frame['rules'].get(pin)
            self.preview_rows[pin] = row
            if self.pin_tree.exists(pin):
                self.pin_tree.set(pin, 'На эталоне', row['status'])
                self.pin_tree.item(pin, tags=(row['status'],))
        self.pin_tree.refresh_sort()
        self.show_training_detail(self.pin_tree.selection())
        self.train_view.refresh()

    def preview(self, auto_paste=False):
        if auto_paste and self.reference_training.get():
            return self.preview_reference_shapes()
        pins = self.selected_pins()
        rules = self.rules_from_form(pins, auto_paste=auto_paste)
        text = "Пробный замер с параметрами из «Допуски»."
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            if auto_paste:
                fitted, errors = suggest_paste_thresholds(self.board, self.frame, self.reference, self.inspect_ref.get(), rules)
                for pin, threshold in fitted.items():
                    key = 'paste_edge' if rules[pin].get('pad_method') == 'edge' else 'threshold'
                    rules[pin][key] = threshold
            rows = self.measure_reference(rules, self.training_frame(), capture_outlines=self.reference_training.get())
        finally:
            self.configure(cursor='')
        if auto_paste:
            for row in rows:
                if row['pin'] in errors:
                    row['paste_fit_error'] = errors[row['pin']]
            paste_count = sum(rule.get('pad_method') != 'roi' for rule in rules.values())
            if paste_count:
                for key in ('threshold','paste_edge'):
                    thresholds = {paste_setting(r)[0] for r in rules.values() if r.get('pad_method') != 'roi'
                                  and (key == 'paste_edge') == (r.get('pad_method') == 'edge')}
                    if thresholds:
                        self.param[key].set(thresholds.pop() if len(thresholds) == 1 else '—')
                text = f"Авто измерение · площадок с подобранным порогом пасты {len(fitted)} из {paste_count}."
                if errors:
                    text += f" Замер по текущему порогу у {len(errors)}. Выберите строку, чтобы увидеть причину."
        if self.reference_training.get():
            for row in rows:
                if not row.get('reference_outline'):
                    row['reference_outline'] = None
                    if not row.get('reasons'):
                        row['reasons'] = [row['status']]
            text = f"Ручной замер · контуров для обучения {sum(bool(r['reference_outline']) for r in rows)} из {len(rows)}."
        self.show_measurements(rows)
        text += " Нажмите «Обучить», чтобы принять правки."
        if any(r.get('roi_match') is not None for r in rows):
            text += " ROI сравнивается с эталоном. Для другой платы откройте снимок во вкладке «Проверка»."
        self.status.set(text)

    def preview_reference_shapes(self):
        if not self.frame:
            raise ValueError("Добавьте эталонный кадр и совместите его с картой.")
        selected = self.pin_tree.selection()
        guides = gerber_guides(self.board, self.frame, selected)
        if not guides:
            self.status.set("В выбранной области нет привязанных площадок Gerber с полным контуром в кадре.")
            return
        if selected:
            rules = self.rules_from_form(guides, auto_paste=True)
        else:
            rules = {k:training_rule(self.frame, k, self.default_rule(ref), self.displayed_rule(k)) for k,ref in guides.items()}
        self.configure(cursor='watch')
        self.status.set(f"Поиск связных областей пасты на эталоне · площадок {len(guides)}.")
        self.update_idletasks()
        try:
            frame = self.training_frame(omit=guides) if selected else self.frame
            rows = fit_reference_outlines(self.board, frame, self.reference, guides, rules)
        finally:
            self.configure(cursor='')
        if not selected:
            self.discard_reference_preview()
        self.show_measurements(rows)
        if selected:
            self.load_rule_fields(selected)
        count = sum(bool(r['reference_outline']) for r in rows)
        self.status.set(f"По эталону найдено контуров {count} из {len(guides)}. "
                        + ("Проверьте оранжевые контуры и нажмите «Обучить»." if count else
                           "Выберите строку площадки, чтобы увидеть причину."))

    def accept_reference_shapes(self):
        selected = self.pin_tree.selection()
        pending = {k:self.preview_rows[k] for k in (selected or self.preview_rows)
                   if self.preview_rows.get(k, {}).get('reference_outline')}
        if not pending:
            rows = [self.preview_rows[k] for k in selected if k in self.preview_rows]
            why = ', '.join(rows[0].get('reasons') or [rows[0]['status']]) if rows else 'Сначала выполните замер'
            self.status.set(f"Контур для обучения не найден. {why}.")
            return
        guides = {k:r['ref'] for k,r in pending.items()}
        rules = self.rules_from_form(pending) if selected else {k:r['rule'] for k,r in pending.items()}
        outlines = {k:r['reference_outline'] for k,r in pending.items()}
        self.configure(cursor='watch')
        self.status.set(f"Проверка выбранных контуров перед обучением · площадок {len(pending)}.")
        self.update_idletasks()
        try:
            rows = measure_reference_outlines(self.board, self.frame, self.reference, guides, rules, outlines)
        finally:
            self.configure(cursor='')
        valid = [r for r in rows if r['reference_outline']]
        for row in rows:
            if not row['reference_outline']:
                # A neighbour's saved outline can block a single acceptance even when the batch fits.
                row['reference_outline'] = outlines[row['pin']]
        if not valid:
            self.show_measurements(rows)
            self.status.set("Выбранные контуры не приняты. Проверьте причину в строке или примите весь набор без выделения.")
            return
        self.remember_frame()
        frame = self.frame
        for row in valid:
            pin = row['pin']
            frame['outlines'][pin] = row.pop('reference_outline')
            frame['rules'][pin] = row['rule']
            if row['ref'] not in frame['targets']:
                frame['targets'].append(row['ref'])
        self.preview_rows = {k:r for k,r in self.preview_rows.items() if 'reference_outline' in r}
        self.after_training(f"Обучено по эталону площадок {len(valid)}. Для записи рецепта нажмите «Сохранить».",
                            selected, rows)

    def train_series(self, automatic=False, *, check_only=None, selected_only=False):
        ref = self.inspect_ref.get()
        if not self.frame or ref not in self.board.parts:
            raise ValueError("Выберите эталонный кадр и компонент на вкладке «Обучение».")
        selected = self.pin_tree.selection()
        if selected_only:
            pins = self.selected_pins()
        else:
            pins = self.pin_tree.get_children() if automatic or check_only else (selected or self.pin_tree.get_children())
        pins = [k for k in pins if not self.pin_tree.tag_has(SKIPPED, k)]
        if not pins:
            raise ValueError("В кадре нет доступных площадок выбранного компонента.")
        if selected and (selected_only or not (automatic or check_only)):
            rules = self.rules_from_form(pins, modern=True)
        elif not check_only:
            rules = {k:training_rule(self.frame, k, self.default_rule(ref)) for k in pins}
        else:
            rules = {k: self.frame['rules'].get(k, self.default_rule(ref)) for k in pins}
        rules = {k: r for k, r in rules.items() if 'overlap_min' in r}
        if not rules:
            raise ValueError("Выберите площадки в режиме ROI или контура пасты.")
        if automatic or check_only:
            name = capture_name(self.frame)
            min_success = success_threshold(self.success_limit.get()) if automatic else DEFAULT_SUCCESS
            paths,folder = (),None
            if check_only=='files':
                paths = filedialog.askopenfilenames(parent=self,title=f'Контрольные снимки · {name}',filetypes=IMAGES)
            elif check_only=='folder':
                paths = choose_board_photos(self,name,f'Контрольные платы · {name}')
            else:
                folder = filedialog.askdirectory(parent=self,title=f'Годные платы · подпапки с {name} или снимки одной позиции')
            if not (folder or paths):
                return
            board, frames, index = self.board, list(self.frames), self.frame_index
            auto_light = self.auto_light.get()
            def job(progress, *, pause, observe=None):
                photos = board_photos(folder,name,single_position_folder=True) if folder else paths
                if check_only:
                    return check_only_component(board,frames,index,ref,rules,photos,progress,auto_light=auto_light)
                return automatic_component(board,frames,index,ref,rules,photos,progress,min_success=min_success,pause=pause,
                                           observe=observe)
            self.open_review(ref, rules, job=job, check_only=bool(check_only))
            return
        dialog = SeriesDialog(self, self.board, self.frame, ref, rules, IMAGES, self.auto_light.get())
        self.wait_window(dialog)
        if dialog.result:
            result = dialog.result
            self.remember_frame()
            self.frames[self.frame_index] = result.frame
            self.preview_rows.clear()
            self.after_training(f"Обучение по серии · добавлено образцов {result.added}, убрано {result.removed}. "
                                "Для записи рецепта нажмите «Сохранить».", selected, measured=[])

    def train_board(self):
        if not self.frames:
            raise ValueError('Добавьте эталонные кадры и совместите их с картой платы.')
        limit = success_threshold(self.success_limit.get())
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            plan = board_training_plan(self.board, self.frames)
        finally:
            self.configure(cursor='')
        if not plan:
            raise ValueError('В карте нет компонентов с привязанными площадками.')
        choice = ComponentPicker(self, plan, self.frames).result
        if not choice:
            return
        tasks, folder = choice
        board, frames = self.board, list(self.frames)
        def job(progress, *, pause, observe=None):
            names = dict.fromkeys(capture_name(frames[t['index']]) for t in tasks)
            paths = {}
            for name in names:
                progress(f'Загрузка серии · {name}')
                paths[name] = list(map(str, board_photos(folder, name)))
            missing = [name for name, files in paths.items() if not files]
            if missing:
                raise ValueError('В папках годных плат нет снимков для эталонов · '+', '.join(missing))
            batch = BoardRun(frames, tasks, paths, limit, SeriesResult(frames[0]))
            return continue_board(board, batch, progress, pause=pause, observe=observe)
        self.open_review(self.inspect_ref.get(), {}, job=job, board_wide=True)

    def open_review(self, ref, rules, *, job=None, check_only=False, restored=None, session_path=None, run=None, board_wide=False):
        index, selected = self.frame_index, self.pin_tree.selection()
        pause = Event() if not check_only else None
        resume = (partial(continue_board, self.board, pause=pause) if board_wide else
                  partial(continue_automatic, self.board, list(self.frames), pause=pause))
        if run is not None:
            job = partial(resume, run)
        elif job is not None:
            job = partial(job, pause=pause)
        def apply_frames(profiles, message):
            self.remember_frame(indices=profiles)
            for i, trained in profiles.items():
                if i == len(self.frames):
                    self.frames.append(trained)
                else:
                    self.frames[i] = trained
            self.preview_rows.clear()
            self.refresh_lists()
            if not board_wide and index not in profiles and ref not in self.frame['targets']:
                self.select_frame(next(iter(profiles)), keep_history=True)
            self.after_training(message,[k for k in selected if self.pin_tree.exists(k)],measured=[])
        def apply_result(result):
            title = 'Общее автообучение' if board_wide else ref
            apply_frames(result.profiles,f'{title} · автообучение применено. Для записи рецепта нажмите «Сохранить».')
        def apply_pad(key,trial):
            i = session_frame_index(key)
            if self.frames[i] is not trial.original:
                raise ValueError('Рецепт изменился. Откройте проверку серии заново.')
            sessions = dialog.review_pane.sessions
            apply_frames({i:trial.frame},f'{sessions[key].ref} · изменено площадок {len(trial.pins)}. Для записи рецепта нажмите «Сохранить».')
            if board_wide:
                update_board_reviews({k:s for k,s in sessions.items() if k != key}, self.frames, dialog.info.set)
        def defer(path, sessions, state, pending):
            missing = save_session(path, self.board, self.frames, sessions, state, run=pending)
            self.remember_reference_folder(path)
            message = f'Автообучение отложено в {path}. Для возврата нажмите «Продолжить автообучение…».'
            if missing:
                message += f' Недоступных исходных снимков для дообучения {missing}. Сохранены их пути.'
            self.status.set(message)
        dialog = SeriesDialog(self, self.board, self.frame, ref, rules, IMAGES, auto_job=job, on_trained=apply_result,
                              on_pad=apply_pad, check_only=check_only, restored=restored, session_path=session_path,
                              on_defer=defer, pause=pause, resume_job=resume, board_wide=board_wide)
        self.wait_window(dialog)

    def teach(self):
        if self.reference_training.get():
            selected = self.pin_tree.selection()
            if selected and all('reference_outline' not in self.preview_rows.get(pin, {}) for pin in selected):
                self.preview()
            return self.accept_reference_shapes()
        pins = self.selected_pins()
        rules = self.rules_from_form(pins)
        rows = self.measure_reference(rules)
        frame, ref = self.frame, self.inspect_ref.get()
        valid = [r['pin'] for r in rows if r['status'] in ('В допуске','Отклонение','Досмотр')]
        if not valid:
            self.show_measurements(rows)
            self.status.set("Площадки недоступны для обучения. Проверьте положение на кадре, размеры и исключения.")
            return
        self.remember_frame()
        if ref not in frame['targets']:
            frame['targets'].append(ref)
        for pin in valid:
            frame['rules'][pin] = rules[pin]
        self.after_training(f"{ref} · обучено {len(valid)} из {len(pins)}. Бирюзовый — найденный контур, розовый — пустоты.", pins, rows)

    def apply_to_group(self):
        ref = self.inspect_ref.get()
        if not self.frame or not ref:
            raise ValueError("Выберите обученный компонент.")
        self.remember_frame(whole_group=True)
        try:
            matched, count, skipped = apply_component_group(self.board, self.frames, self.frame, ref)
        except Exception:
            self.restore_training_step()
            raise
        if not matched:
            self.frame_history.pop()
            self.status.set(f"{ref}: других позиций с тем же наименованием, стороной и рисунком площадок не найдено.")
            return
        self.after_training(f"{self.board.parts[ref]['part']} · перенесено на {len(matched)} позиций, "
                            f"применено в кадрах {count} раз. Несовпадающих корпусов: {len(skipped)}. Доступна отмена.")

    def restore_training_step(self):
        states, defaults = self.frame_history.pop()
        for i in sorted(states, reverse=True):
            if states[i] is None:
                self.frames.pop(i)
            else:
                self.frames[i] = states[i]
        if defaults is not None:
            self.board.training_defaults = defaults
        if self.frame is None:
            self.select_frame(next((i for i in states if states[i] is not None), len(self.frames)-1), keep_history=True)
        if any(frame is None for frame in states.values()):
            self.refresh_lists()
        self.reference = adjust_photo(self.raw_reference, self.frame.get('photo'))
        if self.raw_sample is not None:
            self.sample = self.process_sample(self.sample_tone)

    def undo_training(self):
        if self.poly_mode:
            if self.points:
                self.points.pop()
                self.train_view.refresh()
            else:
                self.cancel_poly()
        elif self.frame_history:
            self.restore_training_step()
            self.after_training("Последняя правка обучения отменена.")

    def start_poly(self, mode):
        if not self.frame or not self.inspect_ref.get():
            raise ValueError("Выберите эталонный кадр и компонент.")
        if mode == 'pad':
            pins = self.selected_pins()
            if len(pins) != 1:
                raise ValueError("Для построения контура выберите одну площадку.")
            self.poly_pin = pins[0]
        self.poly_mode, self.points = mode, []
        self.train_view.focus_set()
        if mode == 'circle':
            self.status.set("Протяните мышью от центра новой площадки до её края.")
        elif mode == 'rect':
            self.status.set("Обведите новую площадку прямоугольником на снимке.")
        else:
            self.status.set("Щёлкните вершины на эталоне. Enter завершает полигон, Esc отменяет построение.")

    def finish_poly(self):
        if self.poly_mode not in ('pad', 'new', 'ignore'):
            return
        poly = checked_polygon(self.points)
        self.remember_frame()
        if self.poly_mode == 'pad':
            self.frame['outlines'][self.poly_pin] = poly
            selection = [self.poly_pin]
        elif self.poly_mode == 'new':
            selection = [add_pad(self.frame, self.inspect_ref.get(), poly)]
        else:
            self.frame['local_ignore'].setdefault(self.inspect_ref.get(), []).append(poly)
            selection = []
        self.cancel_poly()
        self.after_training(f"Полигон сохранён для {self.inspect_ref.get()}.", selection)

    def start_move(self):
        self.move_pins = self.selected_pins()
        self.poly_mode, self.points = 'move', []
        self.status.set("Перетащите выделенные площадки левой кнопкой. Esc отменяет перенос.")

    def resize_selected(self):
        pins = self.selected_pins()
        raw = simpledialog.askstring("Размер выделенных площадок", "Линейный размер в % от текущего (100 сохраняет размер)",
                                     initialvalue='100', parent=self)
        if raw is None:
            return
        factor = float(raw.replace(',', '.')) / 100
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Размер должен быть положительным числом.")
        if factor != 1:
            self.remember_frame()
            for pin in pins:
                geom = pad_geometry(self.board, self.frame, pin)
                self.frame['outlines'][pin] = mapping(scale(geom, factor, factor, origin='centroid'))
            self.after_training(f"Размер выделенных площадок умножен на {factor:g}.", pins)

    def edit_pad_outline(self):
        pin = self.single_pad()
        frame = self.training_frame()
        dialog = OutlineDialog(self, f'Форма площадки · {self.inspect_ref.get()} · {frame["name"]}',
                               self.reference, frame['matrix'], frame, pad_geometry(self.board, frame, pin),
                               self.board.pads.get(pin))
        if dialog.result is not None:
            self.cancel_poly()
            self.remember_frame()
            self.frame['outlines'][pin] = dialog.result
            self.after_training(f"Форма площадки {self.inspect_ref.get()} изменена.", [pin])

    def edit_dimensions(self):
        pin = self.single_pad()
        current = pad_geometry(self.board, self.frame, pin)
        dialog = PadDimensionsDialog(self, pad_dimensions(current))
        if dialog.result is not None:
            outline = set_pad_dimensions(current, *dialog.result)
            self.remember_frame()
            self.frame['outlines'][pin] = mapping(outline)
            self.after_training(f"Обновлены положение и размер площадки {self.inspect_ref.get()}.", [pin])

    def delete_selected(self):
        pins = self.selected_pins()
        self.cancel_poly()
        self.remember_frame()
        remove_pads(self.board, self.frame, self.inspect_ref.get(), pins)
        self.after_training(f"У {self.inspect_ref.get()} в этом кадре удалено площадок: {len(pins)}.")

    def cancel_poly(self):
        self.poly_mode, self.points = '', []
        self.pad_drag = None
        self.press = None
        self.train_view.delete('drag-pads')
        self.train_view.refresh()

    def restore_contours(self):
        pins = self.selected_pins()
        if any(k not in self.board.pads for k in pins):
            raise ValueError("Выберите площадки, у которых есть исходный контур Gerber.")
        self.remember_frame()
        for pin in pins:
            self.frame['outlines'].pop(pin, None)
        self.after_training("Для выделенных площадок восстановлены контуры Gerber.", pins)

    def remove_exclusion(self):
        frame, ref = self.frame, self.inspect_ref.get()
        masks = visible_exclusions(frame, ref) if frame else []
        if not masks:
            raise ValueError("Для этого компонента нет зон исключения.")
        n = simpledialog.askinteger("Исключения", "Номер зоны на снимке:", minvalue=1,
                                    maxvalue=len(masks), parent=self)
        if n:
            self.remember_frame()
            old_index, _ = masks[n-1]
            if old_index is not None:
                frame.setdefault('disabled_ignore', {}).setdefault(ref, []).append(old_index)
            else:
                local_index = sum(i is None for i, _ in masks[:n-1])
                frame['local_ignore'][ref].pop(local_index)
            self.after_training(f"Исключение {n} удалено у {ref}.")

    def draw_train(self, view):
        if not self.reference:
            self.empty(view, 'Добавьте эталонный снимок и укажите общие точки с картой платы')
            return
        view.raster(self.reference)
        if self.pending_key:
            photo = self.board.references['photos'][self.pending_key]
            for p in photo['positions']:
                if p['ref'] and p['bounds']:
                    l, t, r, b = crop_box(photo['size'], p['bounds'])
                    view.create_rectangle(*view.screen((l,t)), *view.screen((r,b)),
                                          outline=SELECT if p['ref'] == self.inspect_ref.get() else PNP)
                    view.create_text(*view.screen((l,t)), text=p['ref'], anchor='nw', fill=SELECT)
            return
        frame = self.frame
        m = frame['matrix']
        selected = set(self.pin_tree.selection())
        if self.overlay.get():
            self.draw_overlay(view, m, selected=selected)
            for pin in selected:
                if pin in self.preview_rows:
                    row = self.preview_rows[pin]
                    draw_measurement(view, row, show_observed=not row.get('reference_outline'))
            if len(selected) == 1 and not self.poly_mode:
                for (sx, sy), pt in self.resize_handles(next(iter(selected))).items():
                    x, y = view.screen(pt)
                    view.create_rectangle(x-3, y-3, x+3, y+3, fill='white', outline=SELECT)
        for n, (_, data) in enumerate(visible_exclusions(frame, self.inspect_ref.get()), 1):
            geom = shape(data)
            view.outline(geom, '#fd839c', m, 2, (4, 3))
            cx, cy = view.screen(xy(m, geom.representative_point().coords[0]))
            view.create_text(cx, cy, text=f'×{n}', fill='#ffbac6')
        if self.points:
            coords = [view.screen(xy(m, p)) for p in self.points]
            if len(coords) > 1:
                view.create_line(*coords, fill=SELECT, width=2)
            for x, y in coords:
                view.create_oval(x-3, y-3, x+3, y+3, fill=SELECT, outline='')

    def training_map_pads(self):
        if self.map_training is None:
            colors, extra = {}, {}
            for profile in self.board.training_defaults.values():
                for pin in profile['rules']:
                    colors[pin] = GROUP_COLOR
                    if pin not in self.board.pads:
                        extra[pin] = shape(profile['outlines'][pin])
            for frame in self.frames:
                field = inspection_field(frame, frame['size'], frame['matrix'])
                for pin in frame['rules']:
                    geom = pad_geometry(self.board, frame, pin)
                    if field.contains_properly(geom):
                        colors[pin] = PNP
                        if pin not in self.board.pads:
                            extra[pin] = geom
            self.map_training = colors, extra
        return self.map_training

    def draw_overlay(self, view, matrix, selected=(), results=None):
        frame = self.training_frame() if view is self.train_view else self.frame
        image = self.sample if view is self.test_view else self.reference
        field = inspection_field(frame, image.size, matrix)
        visible = affine_transform(view.visible(), inverse(matrix))
        own = owners(self.board, frame)
        keys = set(self.board.query(visible))
        keys.update(frame['outlines'])
        colors, extra = self.training_map_pads() if view is self.train_view else ({}, {})
        keys.update(extra)
        for pin in (sorted(keys, key=lambda k: not k.startswith(BOTTOM_PIN)) if self.board.face_setup else keys):
            ref = own.get(pin)
            both_layers = self.board.face_setup is not None and view is self.train_view
            if (not both_layers and not ref and pin not in colors) or (results is not None and pin not in results):
                continue
            record = results.get(pin) if results is not None else None
            if record and record.get('example_outline'):
                geom = shape(record['example_outline'])
            elif pin in extra and pin not in frame['outlines']:
                geom = extra[pin]
            else:
                geom = pad_geometry(self.board, frame, pin)
            if not visible.intersects(geom):
                continue
            if pin in colors:
                color = colors[pin]
            elif not field.contains_properly(geom):
                view.outline(geom, SKIPPED_COLOR, matrix)
                continue
            elif results is not None:
                color = RESULT_COLORS.get(record.get('status') if record else '', PAD)
            elif ref == self.inspect_ref.get():
                color = PNP if pin in frame['rules'] else PAD
            else:
                color = BOUND
            bot = both_layers and (pin.startswith(BOTTOM_PIN) or ref and self.board.parts[ref]['side'] == 'BOTTOM')
            if bot:
                color = BOTTOM_BOUND if pin in colors or pin in frame['rules'] else BOTTOM_PAD
            proposed = view is self.train_view and self.preview_rows.get(pin, {}).get('reference_outline')
            view.outline(geom, SELECT if pin in selected or proposed else color, matrix,
                         3 if pin in selected else 2 if proposed or bot else 1, dash=(5, 2) if bot else ())


    def resize_handles(self, pin):
        geom = pad_geometry(self.board, self.training_frame(), pin)
        l,t,r,b = affine_transform(geom, self.frame['matrix']).bounds
        return {(sx, sy): (x, y) for sx,x in enumerate((l,(l+r)/2,r), -1)
                for sy,y in enumerate((t,(t+b)/2,b), -1) if sx or sy}

    def dragged_pads(self, end):
        shapes, origin, anchor, axes = self.pad_drag
        dx, dy = end[0]-origin[0], end[1]-origin[1]
        if anchor is None:
            return {pin:translate(g, dx, dy) for pin,g in shapes.items()}
        geom, = shapes.values()
        l,t,r,b = geom.bounds
        fx = max(.5/(r-l), 1+axes[0]*dx/(r-l)) if axes[0] else 1
        fy = max(.5/(b-t), 1+axes[1]*dy/(b-t)) if axes[1] else 1
        return {pin:scale(g, fx, fy, origin=anchor) for pin,g in shapes.items()}

    def train_start(self, e):
        if not self.frame:
            return
        self.train_view.focus_set()
        if self.poly_mode in ('circle', 'rect'):
            self.press = e.x, e.y
            return
        if self.poly_mode == 'move':
            self.press = self.last_drag = (e.x, e.y)
            for pin in self.move_pins:
                self.train_view.outline(pad_geometry(self.board, self.frame, pin), SELECT,
                                        self.frame['matrix'], 2, (4, 2), tags='drag-pads')
            return
        if self.poly_mode:
            pt = self.train_view.world(e.x, e.y)
            if 0 <= pt[0] < self.reference.width and 0 <= pt[1] < self.reference.height:
                self.points.append(xy(inverse(self.frame['matrix']), pt))
                self.train_view.refresh()
            return
        self.press = e.x, e.y
        self.pad_drag = None
        selected = self.pin_tree.selection()
        if selected and not e.state & 4 and self.overlay.get():
            pt = self.train_view.world(e.x, e.y)
            frame = self.training_frame()
            shapes = {k:affine_transform(pad_geometry(self.board, frame, k), frame['matrix']) for k in selected}
            if len(selected) == 1:
                handles = self.resize_handles(selected[0])
                axes = min(handles, key=lambda a: math.dist(self.train_view.screen(handles[a]), self.press))
                if math.dist(self.train_view.screen(handles[axes]), self.press) <= 5:
                    self.pad_drag = shapes, pt, handles[-axes[0], -axes[1]], axes
                    return
            if any(g.covers(Point(pt)) for g in shapes.values()):
                self.pad_drag = shapes, pt, None, None

    def train_drag(self, e):
        if self.poly_mode == 'circle' and self.press is not None:
            x, y = self.press
            radius = math.dist((x, y), (e.x, e.y))
            self.train_view.delete('rubber')
            self.train_view.create_oval(x-radius, y-radius, x+radius, y+radius, outline=SELECT, width=2, tags='rubber')
        elif self.poly_mode == 'move' and self.press is not None:
            x, y = self.last_drag
            self.train_view.move('drag-pads', e.x-x, e.y-y)
            self.last_drag = (e.x, e.y)
        elif self.pad_drag and self.press is not None:
            self.train_view.delete('drag-pads')
            for geom in self.dragged_pads(self.train_view.world(e.x,e.y)).values():
                self.train_view.outline(geom, SELECT, width=2, dash=(4,2), tags='drag-pads')
        elif self.poly_mode in ('', 'rect'):
            self.rubber(self.train_view, e)

    def train_release(self, e):
        if not self.frame or self.poly_mode not in ('', 'move', 'circle', 'rect') or not getattr(self, 'press', None):
            return
        start, end, rect, click = self.drag_region(self.train_view, e)
        frame, inv = self.frame, inverse(self.frame['matrix'])
        if self.pad_drag:
            self.train_view.delete('drag-pads')
            changed = self.dragged_pads(end) if not click else {}
            self.pad_drag = None
            if changed:
                self.remember_frame()
                frame['outlines'].update({k:mapping(affine_transform(g, inv)) for k,g in changed.items()})
                self.after_training(f"Изменена геометрия площадок · {len(changed)}.", list(changed))
                return
        if self.poly_mode in ('circle', 'rect'):
            if click or (self.poly_mode == 'rect' and not rect.area):
                return
            geom = Point(start).buffer(math.dist(start, end), quad_segs=32) if self.poly_mode == 'circle' else rect
            if not box(0, 0, *self.reference.size).covers(geom):
                raise ValueError("Проведите контур внутри эталонного кадра.")
            self.remember_frame()
            ref = self.inspect_ref.get()
            pin = add_pad(frame, ref, mapping(affine_transform(geom, inv)))
            self.cancel_poly()
            self.after_training(f"Добавлена площадка {ref}.", [pin])
            return
        if self.poly_mode == 'move':
            self.cancel_poly()
            if not click:
                a, b = xy(inv, start), xy(inv, end)
                self.remember_frame()
                for pin in self.move_pins:
                    geom = pad_geometry(self.board, frame, pin)
                    frame['outlines'][pin] = mapping(translate(geom, b[0]-a[0], b[1]-a[1]))
                self.after_training(f"Сдвинуты площадки {self.inspect_ref.get()}: {len(self.move_pins)}.", self.move_pins)
            return
        frame = self.training_frame()
        own = owners(self.board, frame)
        if click:
            point = Point(xy(inv, end))
            keys = set(self.board.query(point)) | set(frame['outlines'])
            hits = [k for k in keys if k in own and pad_geometry(self.board, frame, k).covers(point)]
            field = photo_interior(frame['size'], frame['matrix'])
            hits = [k for k in hits if field.contains_properly(pad_geometry(self.board, frame, k))]
            if not hits:
                if self.reference_training.get() and not e.state & 4:
                    self.pin_tree.selection_remove(self.pin_tree.selection())
                return
            key = min(hits, key=lambda k: (self.board.face_setup is not None and own[k] != self.inspect_ref.get(),
                                           pad_geometry(self.board, frame, k).area, k))
            if self.inspect_ref.get() != own[key]:
                self.set_training_ref(own[key])
            if e.state & 4:
                self.pin_tree.selection_toggle(key)
            else:
                self.pin_tree.selection_set(key)
            self.pin_tree.see(key)
        else:
            region = affine_transform(rect, inv)
            selected = [k for k in self.pin_tree.get_children() if region.covers(pad_geometry(self.board, frame, k).centroid)]
            self.select_active_pins(selected)

    def clear_results(self):
        self.results = []
        self.sample_matrix = None
        self.pose_info = self.exposure_info = ''
        self.registration_label.configure(text='')
        self.result_tree.delete(*self.result_tree.get_children())
        self.test_summary.configure(text="Откройте снимок и подтвердите его положение." if self.frame else "Добавьте обученный эталон.")
        self.result_detail.configure(text='')
        self.test_view.refresh()

    def open_sample(self):
        if not self.frame:
            raise ValueError("Для сравнения добавьте эталонный кадр во вкладке «Обучение».")
        path = filedialog.askopenfilename(parent=self, title='Снимок проверяемой платы', filetypes=IMAGES)
        if path:
            self.raw_sample, _ = load_image(path, self.frame['levels'])
            self.sample_tone = NEUTRAL.copy()
            self.manual_light = False
            self.sample = self.process_sample(self.sample_tone)
            self.sample_name = Path(path).name
            self.clear_results()
            self.fit_image(self.test_view, self.sample)
            self.status.set(f"{self.sample_name} · укажите положение относительно эталона {self.frame['name']}.")
            if self.auto_pose.get():
                self.auto_sample()

    def process_sample(self, tone):
        return adjust_photo(adjust_photo(self.raw_sample, tone), self.frame.get('photo'))

    def exposure_fit(self, matrix):
        reg = compose(matrix, inverse(self.frame['matrix']))
        fit = automatic_exposure if self.frame.get('auto_capture') else match_exposure
        return fit(self.raw_reference, self.raw_sample, reg, exposure_exclusions(self.board, self.frame))

    def tune_reference(self):
        if not self.frame:
            raise ValueError("Добавьте эталонный снимок.")
        previous = checked_tone(self.frame.get('photo'))
        dialog = ToneDialog(self, self.raw_reference, self.raw_reference, previous)
        self.wait_window(dialog)
        if dialog.result is None or dialog.result == previous:
            return
        self.remember_frame()
        matrix, pose = self.sample_matrix, self.pose_info
        self.frame['photo'] = dialog.result
        self.reference = adjust_photo(self.raw_reference, dialog.result)
        if self.raw_sample is not None:
            self.sample = self.process_sample(self.sample_tone)
        self.after_training("Параметры эталона применены. Для записи в рецепт нажмите «Сохранить».",
                            self.pin_tree.selection())
        if matrix is not None:
            self.run_check(matrix, pose, fit_light=False)
        self.train_view.refresh()

    def tune_sample(self):
        if self.raw_sample is None:
            raise ValueError("Откройте снимок следующей платы.")
        matrix = self.sample_matrix
        reg = compose(matrix, inverse(self.frame['matrix'])) if matrix is not None else None
        dialog = ToneDialog(self, self.raw_sample, self.reference, self.sample_tone, sample=True,
                            registration=reg, common=self.frame.get('photo'),
                            fit=(lambda:self.exposure_fit(matrix)) if matrix is not None else None)
        self.wait_window(dialog)
        if dialog.result is None:
            return
        self.manual_light = True
        if matrix is None:
            self.sample_tone = dialog.result
            self.sample = self.process_sample(self.sample_tone)
            self.test_view.refresh()
            self.status.set("Параметры снимка применены. Совместите кадры для проверки.")
        else:
            self.run_check(matrix, self.pose_info, fit_light=False, tone=dialog.result)

    def toggle_exposure(self):
        self.manual_light = False
        if self.sample_matrix is not None:
            self.run_check(self.sample_matrix, self.pose_info, tone=NEUTRAL.copy())
        elif self.raw_sample is not None:
            self.sample_tone = NEUTRAL.copy()
            self.sample = self.process_sample(self.sample_tone)
            self.test_view.refresh()

    def auto_sample(self):
        if self.raw_sample is None:
            raise ValueError("Откройте снимок следующей платы.")
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            group = [self.frame_index]
            if self.frame.get('auto_capture'):
                group = related_profiles(self.frames, self.frame_index, enrolled_only=True)
            def original(i):
                return self.raw_reference if i == self.frame_index else reference_image(self.frames[i], original=True)
            try:
                i, _, reg, quality = register_profiles(self.frames, group, self.raw_sample, original)
            except ValueError as error:
                reason = str(error)
                if self.sample_matrix is None:
                    self.registration_label.configure(text=reason)
                    self.test_summary.configure(text="Положение снимка не подтверждено.")
                self.status.set(reason)
                return
            if i != self.frame_index:
                sample, name, tone = self.raw_sample, self.sample_name, self.sample_tone
                self.select_frame(i, keep_history=True)
                self.raw_sample, self.sample_name, self.sample_tone = sample, name, tone
                self.sample = self.process_sample(tone)
            text = (f"Автосовмещение · поворот {math.degrees(math.atan2(reg[2],reg[0])):.2f}° · "
                    f"масштаб {math.hypot(reg[0],reg[2]):.3f} · корреляция {quality:.2f}")
            if len(group) > 1:
                text += f" · профиль {self.frame['name']}"
            self.run_check(compose(reg,self.frame['matrix']), text)
            self.status.set(f"Проверен {self.sample_name}. {text}")
        finally:
            self.configure(cursor='')

    def register_sample(self):
        if not self.sample:
            raise ValueError("Откройте снимок следующей платы.")
        dlg = AlignmentDialog(self, self.board, self.sample, source_image=self.reference, source_matrix=self.frame['matrix'])
        self.wait_window(dlg)
        if dlg.result:
            reg, _, err = dlg.result
            self.run_check(compose(reg, self.frame['matrix']), f"По точкам · СКО {err:.2f} пикс.")
            self.status.set(f"Проверен {self.sample_name}. СКО совмещения с эталоном {err:.2f} пикс.")

    def same_pose(self):
        if not self.sample:
            raise ValueError("Откройте снимок следующей платы.")
        if self.reference.size != self.sample.size:
            raise ValueError("Размер снимка изменился. Выполните совмещение по точкам.")
        self.run_check(self.frame['matrix'], 'Положение как у эталона')
        self.status.set(f"Проверен {self.sample_name} в положении эталонного кадра.")

    def run_check(self, matrix, pose='', *, fit_light=None, tone=None):
        tone = self.sample_tone if tone is None else tone
        light = 'Настройки снимка'
        if fit_light is None:
            fit_light = self.auto_light.get() and not self.manual_light
        if fit_light and self.raw_sample is not None:
            try:
                tone = self.exposure_fit(matrix)
                light = 'Автоподбор'
            except ValueError as error:
                tone = NEUTRAL.copy()
                light = f'Без автокоррекции. {error}'
        sample = self.process_sample(tone) if self.raw_sample is not None else self.sample
        rows = inspect_frame(self.board, self.frame, self.reference, sample, matrix)
        previous = self.result_tree.selection()
        self.clear_results()
        self.sample_tone, self.sample = tone, sample
        self.sample_matrix, self.results = matrix, rows
        self.pose_info, self.exposure_info = pose, light
        self.registration_label.configure(text=(pose+'\n'+light+f" · яркость {tone['brightness']:+.1f}, "
                                                f"контраст {tone['contrast']:.2f}, гамма {tone['gamma']:.2f}").strip())
        counts = Counter(r['status'] for r in rows)
        summary = " · ".join(f"{k}: {n}" for k, n in counts.items()) or "Кадры совмещены. Для контроля обучите площадки."
        self.test_summary.configure(text=f"{self.sample_name}\n" + summary)
        for r in rows:
            fill = '—' if r.get('fill') is None else f"{r['fill']:.1f}"
            roi = '—' if r.get('roi_match') is None else f"{r['roi_match']:.1f}"
            self.result_tree.insert('', 'end', iid=r['pin'], values=(r['ref'], r['index'], r['status'], fill, roi),
                                    tags=(r['status'].lower(),))
        self.result_tree.refresh_sort()
        if rows:
            first = next((r for r in rows if r['status'] in ('Отклонение', 'Досмотр')), rows[0])
            selected = previous[0] if previous and self.result_tree.exists(previous[0]) else first['pin']
            self.result_tree.selection_set(selected)
            self.result_tree.see(selected)
        self.test_view.refresh()
        if rows:
            name = self.sample_name or 'Снимок'
            note = self.registration_label.cget('text')
            try:
                save_single(self.board, self.frame, name, sample, matrix, rows, note)
            except Exception as error:
                self.test_summary.configure(text=f'{name}\n{summary}\nНе удалось сохранить результат в архив.')
                raise ValueError(f'Не удалось сохранить результат проверки. {error}') from error
            self.test_summary.configure(text=f'{name}\n{summary}\nСохранено в архиве проверок.')

    def show_result(self, _event):
        selected = self.result_tree.selection()
        if not selected:
            return
        row = next((r for r in self.results if r['pin'] == selected[0]), None)
        if row is None:
            return
        self.result_detail.configure(text='\n'.join([*violations(row), metric_text(row)]))
        self.test_view.refresh()

    def open_test_reference(self):
        selected = self.result_tree.selection()
        row = next((r for r in self.results if r['pin'] in selected and r['status'] != SKIPPED), None)
        pad, label = None, ''
        if row is not None and self.sample_matrix is not None:
            geom = pad_geometry(self.board, self.frame, row['pin'])
            pad = affine_transform(geom, self.sample_matrix)
            label = f"{row['ref']} · площадка {row['index']}"
        ReferenceDialog(self, self.frame, self.reference, self.sample, self.sample_name, self.sample_matrix,
                        pad=pad, label=label)

    def draw_test(self, view):
        if not self.sample:
            self.empty(view, 'Откройте снимок следующей платы')
            return
        view.raster(self.sample)
        if self.sample_matrix is not None:
            selected = set(self.result_tree.selection())
            self.draw_overlay(view, self.sample_matrix, selected,
                              {r['pin']: r for r in self.results})
            for row in self.results:
                if row['pin'] in selected:
                    draw_measurement(view, row)
        elif self.reference.size == self.sample.size:
            preview = {p: None for ref in self.frame['targets'] for _, p in numbered_pins(self.board, self.frame, ref)}
            self.draw_overlay(view, self.frame['matrix'], results=preview)

    def export_results(self):
        if not self.results:
            raise ValueError("Сначала выполните проверку кадра.")
        path = filedialog.asksaveasfilename(parent=self, defaultextension='.csv',
                    initialfile=Path(self.sample_name).stem+'-контроль.csv', filetypes=[('Результат', '*.csv')])
        if path:
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f, delimiter=';')
                limits = {'threshold':'Порог пасты', 'paste_edge':'Порог границы припоя', 'void_threshold':'Порог пустоты', 'overlap_min':'Мин. совпадение %',
                          'void_max':'Макс. пустоты %', 'fill_min':'Мин. заполнение %', 'fill_max':'Макс. заполнение %',
                          'shift_max':'Макс. смещение %', 'bridge_max':'Макс. перемычка %',
                          'bga':'Контроль BGA', 'round_min':'Мин. округлость BGA %',
                          'void_contrast':'Обученный контраст пустоты', 'single_void_max':'Допуск крупнейшей пустоты %',
                          'min_void_pixels':'Мин. площадь пустоты пикс.', 'void_high':'Макс. яркость пустоты',
                          'void_edge':'Порог границы пустоты','void_margin':'Отступ пустот от края пикс.',
                          'roi_delta':'Допуск разницы яркости ROI','roi_min':'Мин. совпадение ROI %'}
                writer.writerow(('Снимок', 'Эталон', 'Позиция', 'Площадка', 'Группа', 'Результат',
                                 *(TITLES[k]+' %' for k in METRICS), 'Причины', 'Связанные площадки', *limits.values(),
                                 'Применённый порог пустот', 'Число пустот', 'Тёмная площадь эталона %', 'Тёмная площадь %',
                                 'Яркость эталона', 'Яркость',
                                 'Допуск площади п.п.', 'Допуск яркости','Режим площадки','Поиск пустот','Средняя разница яркости ROI',
                                 'Совмещение','Подбор экспозиции','Коррекция яркости','Контраст снимка','Гамма снимка','Шумоподавление снимка',
                                 'Лучший образец','Сравнено образцов'))
                for r in self.results:
                    rule = r['rule'] or {}
                    reported = rule
                    if 'overlap_min' in rule:
                        reported = {**DEFAULT_RULE, **rule}
                        if reported['pad_method'] == 'roi':
                            reported = {k:reported[k] for k in ('roi_delta','roi_min')}
                        else:
                            unused = ['roi_delta','roi_min']
                            unused.append('threshold' if reported['pad_method'] == 'edge' else 'paste_edge')
                            unused.extend(('void_threshold','void_high','void_contrast') if reported['void_method'] == 'contour'
                                          else ('void_edge',))
                            for key in unused:
                                reported.pop(key, None)
                    writer.writerow([self.sample_name, self.frame['name'],
                                     *(r[k] for k in ('ref', 'index', 'group', 'status')),
                                     *(round(r[k], 3) if r.get(k) is not None and
                                       (k != 'roundness' or rule.get('bga')) else '' for k in METRICS),
                                     ', '.join(r.get('reasons', ())), ', '.join(r.get('connected', ())),
                                     *(reported.get(k) for k in limits), r.get('void_level'), r.get('void_count'),
                                     *(r[k] for k in ('ref_area', 'area', 'ref_gray', 'gray')),
                                     rule.get('area_delta'), rule.get('gray_delta'),
                                     PAD_METHODS[rule.get('pad_method','paste')] if 'overlap_min' in rule else '',
                                     VOID_METHODS[rule.get('void_method','color')] if 'overlap_min' in rule and rule.get('pad_method') != 'roi' else '',
                                     r.get('roi_difference'), self.pose_info, self.exposure_info,
                                     *(self.sample_tone[k] for k in ('brightness','contrast','gamma','denoise')),
                                     r.get('example_name'), r.get('example_count')])
            self.status.set(f"Сохранён результат проверки: {Path(path).name}.")


if __name__ == '__main__':
    studio = Studio()
    if len(sys.argv) == 2:
        # A restored modal review needs a mapped parent before it enters wait_window.
        studio.update_idletasks()
        studio.after_idle(lambda: studio.open_path(sys.argv[1]))
    studio.mainloop()
