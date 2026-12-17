# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Обучение формы контакта и пустот по примерам на одном рентгеновском снимке."""

import math
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import Point, mapping

from cad import compose, inverse
from contacts import (DEFAULT_RULE, PAD_METHODS, VOID_METHODS, ContactImage, Segmentation, anchored_component, class_threshold,
                      contact_rule, contours, detect_voids, fit_paste_edge, mask_polygon, paste_setting, paste_threshold,
                      solder_baseline, void_domain)
from training import exclusions, pad_geometry
from views import PAD, Viewport, button


SOLDER, BACKGROUND, VOID, ADD, CUT, VOID_BACKGROUND = 1, 2, 3, 4, 5, 6
COLORS = {SOLDER: (76, 220, 110), BACKGROUND: (101, 153, 255), VOID: (255, 210, 55),
          ADD: (46, 245, 226), CUT: (255, 120, 65), VOID_BACKGROUND: (174, 120, 246)}


class PhotoContact:
    def __init__(self, board, frame, ref, pin, image, matrix, rule):
        self.rule = rule.copy()
        self.initial_setting = paste_setting(rule)
        self.auto_paste = self.auto_void = False
        self.min_pixels = rule.get('min_void_pixels', 1)
        self.void_method = rule.get('void_method', 'color')
        self.void_edge = rule.get('void_edge', DEFAULT_RULE['void_edge'])
        self.void_margin = rule.get('void_margin', DEFAULT_RULE['void_margin'])
        self.shape_kind = 'По контуру'
        self.board, self.frame, self.pin, self.frame_matrix = board, frame, pin, matrix
        self.excluded = exclusions(frame, ref)
        self.layout = ContactImage(board, frame, np.asarray(image), matrix, self.excluded, board.contact_side(ref))
        self.pad = self.layout.pads.get(pin)
        if self.pad is None or self.pad.issue:
            raise ValueError("Для обучения нужен видимый контакт целиком, минимум из 9 пикселей.")
        self.origin, self.values, self.nominal, self.available = self.layout.pad_window(self.pad)
        x, y = self.origin
        self.matrix = compose((1,0,0,1,-x,-y), matrix)
        self.local_geom = affine_transform(pad_geometry(board, frame, pin), self.matrix)
        self.marks = np.zeros(self.values.shape, 'uint8')
        self.last_setting = None
        self.void_key = None
        self.observed = np.zeros(self.values.shape, bool)
        self.inside = np.zeros_like(self.observed)
        self.update()

    def paint(self, start, end, label, diameter):
        cv2.line(self.marks, start, end, int(label), int(diameter), cv2.LINE_8)
        if label not in (BACKGROUND, VOID_BACKGROUND):
            self.marks[(self.marks == label) & ~self.available] = 0

    def slices(self, sl):
        x,y = self.origin
        h,w = self.values.shape
        top,left = sl[0].start, sl[1].start
        l,t = max(x,left), max(y,top)
        r,b = min(x+w,sl[1].stop), min(y+h,sl[0].stop)
        return np.s_[t-y:b-y,l-x:r-x], np.s_[t-top:b-top,l-left:r-left]

    def find_contact(self, setting):
        level, method = setting
        self.original_masks = Segmentation(self.layout, level, [self.pin], method=method).masks(self.pad)
        sl, _, silhouette, _ = self.original_masks
        display, signal = self.slices(sl)
        self.observed.fill(False)
        self.observed[display] = silhouette[signal]
        self.last_setting = setting

    def update_domain(self):
        key = self.last_setting, self.prototype.wkb if self.prototype is not None else None
        if key != self.void_key:
            masks = self.original_masks
            self.domain_issue = 'Пересечение площадок. Уточните контур.' if self.pad.index in self.layout.collisions else ''
            if self.prototype is not None:
                # Use exactly the outline that will be written, including its effects on neighbouring deposits.
                outline = mapping(affine_transform(self.prototype, inverse(self.matrix)))
                draft = dict(self.frame, outlines={**self.frame['outlines'], self.pin:outline})
                layout = ContactImage(self.board, draft, self.layout.values, self.frame_matrix, self.excluded, self.layout.side)
                pad = layout.pads.get(self.pin)
                if pad is None or pad.issue or pad.index in layout.collisions:
                    self.domain_issue = "Уточните контур площадки. Она должна целиком помещаться в кадр и не пересекать соседние площадки."
                else:
                    self.domain_issue = ''
                    level, method = self.last_setting
                    masks = Segmentation(layout, level, [self.pin], method=method).masks(pad)
            sl, _, silhouette, nominal = masks
            self.signal = self.layout.values[sl]
            self.domain = void_domain(silhouette, nominal)
            if self.domain_issue:
                self.domain.fill(False)
            self.contact_area = int(self.domain.sum())
            self.display_slice, self.signal_slice = self.slices(sl)
            self.inside.fill(False)
            self.inside[self.display_slice] = self.domain[self.signal_slice]
            self.void_key = key
        if self.domain_issue:
            self.errors.append(self.domain_issue)

    def update(self):
        self.errors = []
        self.fitted = self.rule.copy()
        self.fitted['min_void_pixels'] = self.min_pixels
        self.fitted.update(void_method=self.void_method, void_edge=self.void_edge, void_margin=self.void_margin)
        solid, background, void = (self.marks == k for k in (SOLDER, BACKGROUND, VOID))
        added, cut = self.marks == ADD, self.marks == CUT
        brushed = bool(added.any() or cut.any())
        edge = self.rule.get('pad_method') == 'edge'
        setting_changed = paste_setting(self.rule) != self.initial_setting
        self.learn_shape = bool(background.any() or brushed or self.shape_kind != 'По контуру'
                                or (edge and (self.auto_paste or setting_changed))
                                or (not edge and self.initial_setting[1] == 'edge'))
        self.learn_void = bool(void.any())
        if background.any() and not edge:
            try:
                self.fitted['threshold'] = class_threshold(self.values[solid], self.values[background])
            except ValueError:
                self.errors.append("Для формы отметьте тёмный припой и более светлый фон.")
        setting = paste_setting(self.fitted)
        if self.last_setting != setting:
            self.find_contact(setting)

        self.outline = (self.nominal if brushed and not background.any() else self.observed).copy()
        self.prototype = None
        if self.learn_shape:
            # Brush corrections define the expected shape on the reference only.
            self.outline[solid | added] = True
            self.outline[background | cut | ~self.available] = False
            self.outline = anchored_component(self.outline, self.nominal | solid | added)
            if (not self.outline.any() or self.outline[[0,-1],:].any() or self.outline[:,[0,-1]].any()
                    or np.any((solid | added) & ~self.outline)):
                self.errors.append("Уточните припой и фон. Нужен один полный контур внутри окна.")
            elif not self.errors:
                try:
                    self.prototype = mask_polygon(self.outline)
                except ValueError as err:
                    self.errors.append(str(err))
                else:
                    if self.shape_kind == 'Круг':
                        yy, xx = np.nonzero(self.outline)
                        center = Point(xx.mean()+.5, yy.mean()+.5)
                        self.prototype = center.buffer(math.sqrt(len(xx)/math.pi), quad_segs=48)
                    elif self.shape_kind == 'Прямоугольник':
                        self.prototype = self.prototype.minimum_rotated_rectangle
        self.update_domain()
        if self.learn_void and self.void_method == 'color':
            try:
                examples = self.values[void & self.inside]
                threshold = class_threshold(self.values[solid & self.inside], examples) + 1
            except ValueError:
                self.errors.append("Для пустот отметьте светлую пустоту и сплошной припой внутри найденного контакта.")
            else:
                exterior = self.values[(background | (self.marks == VOID_BACKGROUND)) & ~self.inside]
                lo, hi = int(examples.min()), int(examples.max())
                if ((exterior >= lo) & (exterior <= hi)).any():
                    self.errors.append("Яркость примеров пустоты и фона пересекается. Уточните мазки или выберите «По контурам».")
                darker, lighter = exterior[exterior < lo], exterior[exterior > hi]
                if darker.size:
                    threshold = max(threshold, (int(darker.max()) + lo)//2 + 1)
                if lighter.size:
                    self.fitted['void_high'] = (hi + int(lighter.min())) // 2
                self.fitted['void_threshold'] = threshold
                self.fitted['void_contrast'] = threshold - solder_baseline(self.signal, self.domain)
        if self.void_method == 'color' and np.any(self.marks == VOID_BACKGROUND):
            if np.any((self.marks == VOID_BACKGROUND) & self.inside):
                self.errors.append("Кистью «Фон пустот» отметьте фон за границей корпуса.")
            if not self.learn_void:
                self.errors.append("Добавьте пример пустоты для сравнения с фоном.")
        self.cavities = np.zeros_like(self.observed)
        self.level = None
        self.areas = None
        self.void_examples = None
        if self.contact_area:
            mask, self.level, self.areas = detect_voids(self.signal, self.domain, self.fitted)
            self.cavities[self.display_slice] = mask[self.signal_slice]
        if self.areas is None and self.void_changed:
            self.errors.append("Внутренняя область пуста. Проверьте положение площадки и отступ от края.")
        if self.learn_void and not self.errors:
            marked = int(np.count_nonzero(void))
            found = int(np.count_nonzero(void & self.cavities))
            self.void_examples = (found, marked)
            if not found:
                self.errors.append("Метки пустоты вне найденных областей. Проверьте способ поиска, отступ и минимальную площадь.")

    def fit_edges(self):
        positive = (self.marks == VOID) & self.inside
        negative = (self.marks == SOLDER) & self.inside
        if not positive.any():
            raise ValueError("Отметьте кистью «Пустота» пример внутри площадки.")
        trials = sorted({self.void_edge, 4, 8, 12, 16, 20, 24, 32, 40, 55, 75, 100, 150, 220},
                        key=lambda n: abs(n-self.void_edge))
        best_score, best_edge = -2., self.void_edge
        for edge in trials:
            rule = dict(self.fitted, void_method='contour', void_edge=edge)
            mask, _, _ = detect_voids(self.signal, self.domain, rule)
            found = np.zeros_like(positive)
            found[self.display_slice] = mask[self.signal_slice]
            score = found[positive].mean() - (found[negative].mean() if negative.any() else 0.)
            if score > best_score:
                best_score, best_edge = score, edge
            if score == 1:
                break
        self.void_edge = best_edge
        self.update()

    def suggest_paste(self):
        if self.rule.get('pad_method') == 'edge':
            level = fit_paste_edge([(self.values, self.nominal, self.available)], paste_setting(self.rule)[0])
            if level is None:
                raise ValueError('У площадки не найдена замкнутая внешняя граница припоя.')
            self.rule['paste_edge'] = level
        else:
            self.rule['threshold'] = paste_threshold(self.values, self.nominal, self.available,
                                                     self.values[self.marks == SOLDER], self.values[self.marks == BACKGROUND])
        self.auto_paste = True
        self.update()

    def suggest_voids(self):
        kernel = np.ones((3,3),'uint8')
        core = cv2.erode(self.domain.astype('uint8'),kernel,iterations=self.void_margin,
                         borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
        if core.sum() < 5:
            raise ValueError("Мало видимого металла внутри контура. Уточните выделение пасты и отступ.")
        values = self.signal[core]
        residual = self.signal.astype('float32') - cv2.medianBlur(self.signal,3)
        noise = 1.4826 * float(np.median(np.abs(residual[core])))
        # A granule of sensor noise should not set the lower size limit for a small BGA ball.
        self.min_pixels = max(1, min(9, round(math.sqrt(core.sum())/16), 2+round(noise)))
        if self.void_method == 'contour':
            # Estimate the gradient noise floor away from the boundary to the board.
            smooth = cv2.GaussianBlur(self.signal, (5,5), 1.)
            dx = cv2.Sobel(smooth,cv2.CV_32F,1,0)
            dy = cv2.Sobel(smooth,cv2.CV_32F,0,1)
            deep = cv2.erode(core.astype('uint8'),kernel,iterations=2,
                             borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            gradients = cv2.magnitude(dx,dy)[deep if deep.sum() >= 9 else core]
            median = np.median(gradients)
            self.void_edge = int(np.clip(round(median + 1.5*1.4826*np.median(np.abs(gradients-median))),6,180))
        else:
            otsu, _ = cv2.threshold(values.reshape(-1,1),0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            dark, light = values[values <= otsu], values[values > otsu]
            baseline = solder_baseline(self.signal, self.domain)
            low = baseline + max(6.,3.5*noise)
            if dark.size and light.size and np.median(light)-float(np.median(dark)) >= max(5.,3*noise):
                low = max(low, class_threshold(dark,light)+1)
            low = int(np.clip(math.ceil(low),1,255))
            self.rule.update(void_threshold=low, void_high=255, void_contrast=low-baseline)
            background = self.values[self.available & ~self.nominal]
            bright = values[values >= low]
            if bright.size and background.size:
                top, outside = np.percentile(bright,98), np.percentile(background,25)
                if outside > top + max(4.,2*noise):
                    self.rule['void_high'] = int((top+outside)/2)
        self.auto_void = True
        self.update()
        if self.void_method == 'contour' and self.learn_void:
            self.fit_edges()

    @property
    def void_changed(self):
        saved = self.frame['rules'].get(self.pin, {})
        return self.auto_void or self.learn_void or any(self.fitted.get(k, DEFAULT_RULE[k]) != saved.get(k, DEFAULT_RULE[k])
                                      for k in ('min_void_pixels','void_method','void_edge','void_margin','void_high','void_threshold'))

    def result(self):
        if self.errors:
            raise ValueError('\n'.join(self.errors))
        if not (self.auto_paste or self.learn_shape or self.void_changed):
            raise ValueError("Добавьте к примеру припоя фон для формы или пустоту для её распознавания.")
        outline = None
        if self.learn_shape:
            outline = mapping(affine_transform(self.prototype, inverse(self.matrix)))
        return contact_rule(**self.fitted), outline, self.void_changed


class PhotoDialog(tk.Toplevel):
    def __init__(self, parent, contact, title):
        super().__init__(parent)
        self.transient(parent)
        self.title('Форма и пустоты · '+title)
        self.geometry(f'{min(980, self.winfo_screenwidth()-60)}x{min(735, self.winfo_screenheight()-85)}')
        self.contact, self.result = contact, None
        self.history, self.previous = [], None
        self.view = Viewport(self, self.draw)
        self.view.pack(side='left', expand=True, fill='both')
        side = ttk.Frame(self, padding=10)
        side.pack(side='right', fill='y')
        ttk.Label(side, text=title, wraplength=235, font=('Segoe UI', 10, 'bold')).pack(anchor='w')
        suggest = ttk.LabelFrame(side,text='Автоподбор по площадке',padding=4)
        suggest.pack(fill='x',pady=3)
        for name, action in [('Паста','paste'),('Пустоты','void'),('Оба','both')]:
            button(suggest,name,lambda kind=action:self.suggest(kind)).pack(side='left',expand=True,fill='x')
        self.brush = tk.IntVar(self, SOLDER)
        brushes = ttk.LabelFrame(side, text='Кисть', padding=5)
        brushes.pack(fill='x')
        for i, (name, value) in enumerate([('Припой',SOLDER),('Фон',BACKGROUND),('Ластик',0),
                                           ('Пустота',VOID),('Фон пустот',VOID_BACKGROUND),('Контур +',ADD),('Контур −',CUT)]):
            ttk.Radiobutton(brushes,text=name,value=value,variable=self.brush).grid(row=i//3,column=i%3,sticky='w')
        ttk.Label(brushes,text='Диаметр, пикс.').grid(row=3,column=0,sticky='w')
        self.diameter = tk.IntVar(self, 1)
        ttk.Combobox(brushes,textvariable=self.diameter,values=(1,3,5,9),width=5,state='readonly').grid(row=3,column=1)
        ttk.Label(brushes, text='Образец формы').grid(row=4,column=0,sticky='w')
        self.kind = ttk.Combobox(brushes, values=('По контуру','Круг','Прямоугольник'), width=14, state='readonly')
        self.kind.current(0)
        self.kind.grid(row=4,column=1)
        self.kind.bind('<<ComboboxSelected>>',self.choose_kind)
        ttk.Label(brushes, text='Контур припоя').grid(row=5,column=0,sticky='w')
        self.paste_method = ttk.Combobox(brushes, values=(PAD_METHODS['paste'], PAD_METHODS['edge']), width=17, state='readonly')
        self.paste_method.set(PAD_METHODS[contact.rule.get('pad_method', 'paste')])
        self.paste_method.grid(row=5,column=1,columnspan=2,sticky='ew')
        self.paste_method.bind('<<ComboboxSelected>>', self.choose_method)
        self.paste_edge_label = ttk.Label(brushes, text='Граница припоя')
        self.paste_edge_label.grid(row=6,column=0,sticky='w')
        self.paste_edge = tk.StringVar(self, str(contact.rule.get('paste_edge', DEFAULT_RULE['paste_edge'])))
        self.paste_edge_box = ttk.Spinbox(brushes, from_=1, to=255, width=6, textvariable=self.paste_edge)
        self.paste_edge_box.grid(row=6,column=1,sticky='w')
        self.show_marks = tk.BooleanVar(self, True)
        ttk.Checkbutton(side,text='Показать мазки',variable=self.show_marks,command=self.view.refresh).pack(anchor='w')
        button(side, 'Отменить мазок', self.undo).pack(fill='x')
        area = ttk.LabelFrame(side, text='Поиск пустот', padding=4)
        area.pack(fill='x')
        self.method = ttk.Combobox(area,values=tuple(VOID_METHODS.values()),state='readonly',width=15)
        self.method.set(VOID_METHODS[contact.void_method])
        self.method.grid(row=0,column=0,columnspan=2,sticky='ew')
        self.method.bind('<<ComboboxSelected>>', self.choose_method)
        ttk.Label(area, text='Мин. пятно, пикс.').grid(row=1,column=0,sticky='w')
        self.minimum_area = tk.StringVar(self, str(contact.min_pixels))
        self.valid_area = True
        ttk.Spinbox(area, from_=1, to=contact.values.size, width=6, textvariable=self.minimum_area).grid(row=1,column=1,sticky='e')
        ttk.Label(area, text='Отступ от края, пикс.').grid(row=2,column=0,sticky='w')
        self.margin = tk.StringVar(self, str(contact.void_margin))
        ttk.Spinbox(area, from_=1, to=30, width=6, textvariable=self.margin).grid(row=2,column=1,sticky='e')
        self.edge_label = ttk.Label(area, text='Порог границы')
        self.edge_label.grid(row=3,column=0,sticky='w')
        self.edge = tk.StringVar(self, str(contact.void_edge))
        self.edge_box = ttk.Spinbox(area, from_=1, to=255, width=6, textvariable=self.edge)
        self.edge_box.grid(row=3,column=1,sticky='e')
        self.fit_button = button(area, 'Подобрать по меткам', self.fit_edge_value)
        self.fit_button.grid(row=4,column=0,columnspan=2,sticky='ew')
        for var in (self.minimum_area, self.edge, self.margin, self.paste_edge):
            var.trace_add('write', self.filter_changed)
        ttk.Label(side, text='Жёлтый — заданный контур, бирюзовый — форма по снимку, розовый — пустоты.',
                  wraplength=275, padding=(0,3)).pack(anchor='w')
        self.info = ttk.Label(side, wraplength=275, justify='left')
        self.info.pack(fill='x')
        button(side, 'Закрыть', self.destroy).pack(side='bottom', fill='x', pady=2)
        self.apply_button = button(side, 'Применить обучение', self.accept)
        self.apply_button.pack(side='bottom',fill='x',pady=2)
        self.view.bind('<ButtonPress-1>',self.start)
        self.view.bind('<B1-Motion>',self.drag)
        self.view.bind('<ButtonRelease-1>',self.end)
        self.bind('<Control-z>',lambda e:self.undo())
        self.bind('<Escape>',lambda e:self.destroy())
        h,w = contact.values.shape
        self.view.fit((0, 0, w, h))
        self.choose_method()
        self.grab_set()

    def point(self, event):
        return tuple(math.floor(v) for v in self.view.world(event.x,event.y))

    def start(self, event):
        pt = self.point(event)
        h,w = self.contact.values.shape
        if not (0 <= pt[0] < w and 0 <= pt[1] < h):
            return
        self.history.append(self.contact.marks.copy())
        del self.history[:-15]
        self.previous = pt
        self.drag(event)

    def drag(self, event):
        if self.previous is not None:
            pt = self.point(event)
            self.contact.paint(self.previous, pt, self.brush.get(), self.diameter.get())
            self.previous = pt
            self.view.refresh()

    def end(self, event):
        if self.previous is not None:
            self.drag(event)
            self.previous = None
            self.contact.update()
            self.refresh_info()

    def undo(self):
        if self.history:
            self.contact.marks = self.history.pop()
            self.contact.update()
            self.refresh_info()

    def choose_kind(self, _event):
        self.contact.shape_kind = self.kind.get()
        self.contact.update()
        self.refresh_info()

    def choose_method(self, _event=None):
        self.contact.void_method = tuple(VOID_METHODS)[self.method.current()]
        by_edge = self.paste_method.get() == PAD_METHODS['edge']
        self.contact.rule['pad_method'] = 'edge' if by_edge else 'paste'
        for control in (self.paste_edge_label, self.paste_edge_box):
            if by_edge:
                control.grid()
            else:
                control.grid_remove()
        for control in (self.edge_label, self.edge_box, self.fit_button):
            if self.contact.void_method == 'contour':
                control.grid()
            else:
                control.grid_remove()
        self.filter_changed()

    def fit_edge_value(self):
        try:
            self.contact.fit_edges()
        except ValueError as err:
            self.info.configure(text=str(err))
            return
        self.edge.set(str(self.contact.void_edge))

    def suggest(self, kind):
        c = self.contact
        self.configure(cursor='watch')
        self.update_idletasks()
        try:
            if kind in ('both','paste'):
                c.suggest_paste()
                if c.rule['pad_method'] == 'edge':
                    self.paste_edge.set(str(c.rule['paste_edge']))
            if kind in ('both','void'):
                c.suggest_voids()
                # Traces update the contact, so snapshot both suggested values first.
                minimum, edge = c.min_pixels, c.void_edge
                self.minimum_area.set(str(minimum))
                self.edge.set(str(edge))
            self.refresh_info()
        except ValueError as error:
            self.refresh_info()
            self.info.configure(text=str(error))
        finally:
            self.configure(cursor='')

    def filter_changed(self, *_):
        try:
            value = int(self.minimum_area.get())
            margin = int(self.margin.get())
            edge = int(self.edge.get()) if self.contact.void_method == 'contour' else self.contact.void_edge
            paste_edge = (int(self.paste_edge.get()) if self.contact.rule['pad_method']=='edge'
                          else self.contact.rule.get('paste_edge', DEFAULT_RULE['paste_edge']))
            if value < 1 or not 1 <= margin <= 30 or not 1 <= edge <= 255 or not 1 <= paste_edge <= 255:
                raise ValueError
        except ValueError:
            self.valid_area = False
            self.info.configure(text='Укажите целые числа. Площадь от 1, отступ 1–30, порог границы 1–255.')
            self.apply_button.configure(state='disabled')
            return
        self.valid_area = True
        self.contact.min_pixels = value
        self.contact.rule['paste_edge'] = paste_edge
        self.contact.void_margin, self.contact.void_edge = margin, edge
        self.contact.update()
        self.refresh_info()

    def refresh_info(self):
        c = self.contact
        if not self.valid_area:
            self.view.refresh()
            return
        level, method = paste_setting(c.fitted)
        lines = [f'{"Граница припоя" if method == "edge" else "Порог припоя"} {level}']
        if c.areas is not None:
            unit = 100 / c.contact_area
            method = (f"Яркость пустот {c.level:.1f}…{c.fitted.get('void_high',255)}"
                      if c.level is not None else f"Порог границы {c.void_edge}")
            lines.append(f"{method} · найдено {len(c.areas)}\n"
                         f"Сумма {unit*c.areas.sum():.1f}% · крупнейшая {unit*c.areas.max(initial=0):.1f}%")
        if c.void_examples is not None:
            found, marked = c.void_examples
            lines.append(f"Распознано пикселей примера пустоты {found} из {marked}.")
        if np.any((c.marks == ADD) | (c.marks == CUT)) and not np.any(c.marks == BACKGROUND):
            lines.append("Кисти ± правят заданный контур.")
        learned = [s for s, ok in [('порог пасты',c.auto_paste),('форма',c.learn_shape),('пустоты',c.void_changed)] if ok]
        if c.auto_void and c.areas is not None and not len(c.areas):
            lines.append('На этом примере пустоты не выделены.')
        lines.extend(c.errors or (['Будет сохранено — '+', '.join(learned)] if learned else []))
        self.info.configure(text='\n'.join(lines))
        self.apply_button.configure(state='normal' if learned and not c.errors else 'disabled')
        self.view.refresh()

    def draw(self, view):
        c = self.contact
        rgb = np.repeat(c.values[:,:,None], 3, axis=2)
        rgb[c.cavities] = (rgb[c.cavities]*.35 + np.array((255,96,175))*.65).astype('uint8')
        if self.show_marks.get():
            for code, color in COLORS.items():
                brush = c.marks == code
                rgb[brush] = rgb[brush]*.35 + np.array(color)*.65
        view.raster(Image.fromarray(rgb), resample=Image.Resampling.NEAREST)
        view.outline(c.local_geom, PAD, width=2, dash=(4,3))
        if c.prototype is not None:
            view.outline(c.prototype, '#26efe9', width=2)
            return
        for contour in contours(c.outline):
            points = [view.screen((x+.5,y+.5)) for x,y in contour.reshape(-1,2)]
            if len(points) >= 2:
                view.create_line(*points,points[0],fill='#26efe9',width=2)

    def accept(self):
        if not self.valid_area:
            return
        try:
            self.result = self.contact.result()
        except ValueError as err:
            messagebox.showerror('Обучение по снимку', str(err), parent=self)
            return
        self.destroy()
