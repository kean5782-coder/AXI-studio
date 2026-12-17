# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Проверочный прогон ручной правки на уже совмещённых платах."""

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import box

from cad import inverse
from contacts import DEFAULT_RULE, contact_rule, crop_bounds
from inspection import inspect_frame, load_image, reference_image
from training import pad_geometry


DEFAULT_SUCCESS = 70


def success_threshold(value):
    try:
        percent = float(str(value).replace(',','.'))
    except ValueError as error:
        raise ValueError('Введите процент успеха от 0 до 100.') from error
    if not 0 <= percent <= 100:
        raise ValueError('Процент успеха должен быть от 0 до 100.')
    return percent


def required_passes(total, percent):
    # The cutoff is strict. Setting 100 explicitly requests all boards.
    cutoff = Decimal(str(success_threshold(percent)))
    return min(total, int(total*cutoff/100)+1)


def uses_parameter(rule, key):
    if key == 'pad_method':
        return True
    if key.startswith('roi_') or rule.get('pad_method') == 'roi':
        return key.startswith('roi_') and rule.get('pad_method') == 'roi'
    if key in ('threshold', 'paste_edge'):
        return (key == 'paste_edge') == (rule.get('pad_method') == 'edge')
    if key == 'round_min':
        return rule.get('bga', False)
    color = rule.get('void_method', 'color') == 'color'
    if key == 'void_edge':
        return not color
    if key == 'void_threshold':
        return color and rule.get('void_contrast') is None
    if key in ('void_high', 'void_contrast'):
        return color
    return True


@dataclass
class CheckedPhoto:
    name: str
    image: Image.Image
    matrix: tuple
    key: str
    rows: dict
    enrolled: bool = False


@dataclass
class PadTrial:
    pins: tuple[str, ...]
    original: dict
    frame: dict
    rows: list
    note: str = ''

    @property
    def pin(self):
        return self.pins[0] if len(self.pins) == 1 else None


def read_series_image(path, levels, *, files):
    if str(path) not in files:
        return load_image(path, levels)
    data = files[str(path)]
    if data is None:
        raise FileNotFoundError(f'Исходный снимок отсутствует в сеансе. Добавьте его через «Обучающие снимки…».\n{path}')
    with BytesIO(data) as source:
        return load_image(source, levels)


def affected_neighbours(photo, edited_bounds, paste_pads):
    """Include collisions and pads on the same connected metal, even across a long bridge."""
    values = np.asarray(photo.image)
    l, t, r, b = crop_bounds(affine_transform(edited_bounds, photo.matrix), *photo.image.size)
    if l >= r or t >= b:
        return
    to_board = inverse(photo.matrix)
    for threshold, neighbours in paste_pads.items():
        # Ignoring exclusion masks here only enlarges the area that gets rechecked.
        dark = (values <= threshold).astype('uint8')
        dark[t:b, l:r] = 1
        _, _, _, (x,y,w,h) = cv2.floodFill(dark, None, (l,t), 2, flags=8)
        x0,y0,x1,y1 = affine_transform(box(x,y,x+w,y+h), to_board).bounds
        for pin, (left,top,right,bottom) in neighbours:
            if left <= x1 and right >= x0 and top <= y1 and bottom >= y0:
                yield pin


@dataclass
class PadSeries:
    board: object
    frame: dict
    ref: str
    defaults: dict
    photos: list
    training: tuple = ()
    reserved: frozenset = frozenset()
    notes: dict = field(default_factory=dict)
    auto_light: bool = True
    expected_controls: int = 0
    min_success: float | None = None
    training_files: dict = field(default_factory=dict, repr=False)

    def read_training(self, path, levels):
        return read_series_image(path, levels, files=self.training_files)

    def rule(self, pin):
        return contact_rule(**self.frame['rules'].get(pin, self.defaults[pin]))

    def with_rule(self, pin, rule, draft=None):
        if pin not in self.defaults:
            raise ValueError('Площадка за пределами выбранного компонента.')
        frame = self.frame if draft is None else draft
        targets = list(dict.fromkeys([*frame['targets'], self.ref]))
        candidate = dict(frame, rules=frame['rules'] | {pin:contact_rule(**rule)}, targets=targets)
        if rule['pad_method'] != self.rule(pin)['pad_method']:
            candidate['training_methods'] = frame.get('training_methods', {}) | {pin:rule['pad_method']}
        return candidate

    def check(self, pin, rule, *, progress, draft=None):
        return self.compare(pin, self.with_rule(pin, rule, draft), progress=progress)

    def check_parameter(self, key, value, *, progress):
        if key not in DEFAULT_RULE and key != 'void_contrast':
            raise ValueError('Выберите один параметр площадки.')
        if not self.photos:
            raise ValueError('Для проверки нужны совмещённые снимки плат.')
        updates = {}
        eligible = 0
        for pin in self.defaults:
            saved = self.frame['rules'].get(pin)
            if not saved or 'overlap_min' not in saved or not uses_parameter(saved, key):
                continue
            eligible += 1
            try:
                checked = contact_rule(**(saved | {key:value})).get(key)
            except (ValueError, TypeError) as error:
                number = self.photos[0].rows[pin]['index']
                raise ValueError(f'Площадка № {number} · {error} Массовая правка не применена.') from error
            if checked != saved.get(key, DEFAULT_RULE.get(key)):
                rule = saved.copy()
                if key == 'void_contrast' and checked is None:
                    rule.pop(key, None)
                else:
                    rule[key] = checked
                updates[pin] = rule
        if not eligible:
            raise ValueError('В этом профиле нет обученных площадок, использующих выбранный параметр.')
        candidate = dict(self.frame, rules=self.frame['rules'] | updates) if updates else self.frame
        if key == 'pad_method' and updates:
            candidate['training_methods'] = self.frame.get('training_methods', {}) | dict.fromkeys(updates, value)
        trial = self.compare(tuple(updates), candidate, progress=progress, all_pads=True)
        trial.note = f'Изменено {len(updates)} из {eligible} подходящих площадок. Всего в компоненте {len(self.defaults)}.'
        return trial

    def compare(self, pins, candidate, *, progress, all_pads=False):
        if not self.photos:
            raise ValueError('Для проверки нужны совмещённые снимки плат.')
        original = self.frame
        pins = (pins,) if isinstance(pins, str) else pins
        reference = reference_image(candidate)
        edited_bounds = None
        paste_pads = defaultdict(list)
        edge_pads = set()
        if not all_pads:
            for pin in pins:
                if candidate['outlines'].get(pin) != original['outlines'].get(pin):
                    old = pad_geometry(self.board, original, pin)
                    new = pad_geometry(self.board, candidate, pin)
                    bounds = old.envelope.union(new.envelope).envelope
                    edited_bounds = bounds if edited_bounds is None else edited_bounds.union(bounds).envelope
        if edited_bounds is not None:
            for pin in self.defaults:
                rule = candidate['rules'].get(pin, {})
                if rule.get('pad_method') == 'edge':
                    # A closed metal outline can span several guides, independently of absolute grey.
                    edge_pads.add(pin)
                elif pin not in pins and 'overlap_min' in rule and rule.get('pad_method') != 'roi':
                    paste_pads[rule['threshold']].append((pin, pad_geometry(self.board, candidate, pin).bounds))
        checked = []
        for photo in self.photos:
            progress(f'{"Пересчёт компонента" if all_pads else "Проверка площадки"} · {photo.name}')
            measured = set(self.defaults if all_pads else pins)
            measured.update(edge_pads)
            if paste_pads:
                measured.update(affected_neighbours(photo, edited_bounds, paste_pads))
            rules = {k:candidate['rules'].get(k) for k in measured}
            rows = inspect_frame(self.board, candidate, reference, photo.image, photo.matrix,
                                 preview_ref=self.ref, preview_rules=rules)
            checked.append(photo.rows | {r['pin']:r for r in rows})
        return PadTrial(pins, original, candidate, checked)

    def accept(self, trial):
        if trial.original is not self.frame or len(trial.rows) != len(self.photos):
            raise ValueError('Настройки изменились. Повторите проверку серии.')
        self.frame = trial.frame
        for photo, rows in zip(self.photos, trial.rows):
            photo.rows = rows
        for pin in trial.pins:
            self.notes.pop(self.photos[0].rows[pin]['index'], None)
