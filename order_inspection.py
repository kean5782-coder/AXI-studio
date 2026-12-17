# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Проверка каталога заказа по всем кадрам действующего рецепта."""

import os
import re
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image

from cad import compose, photo_interior
from contacts import SKIPPED, TITLES
from imaging import NEUTRAL, adjust_photo, auto_register, automatic_exposure, capture_detail, match_exposure
from inspection import exposure_exclusions, inspect_frame, load_image, reference_image
from series_training import capture_name, profile_distance, related_profiles
from training import exclusions, numbered_pins, pad_geometry


IMAGE_TYPES = {'.png', '.bmp', '.jpg', '.jpeg', '.tif', '.tiff'}
PASS = 'В допуске'
FAIL = 'Отклонение'
PHOTO_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError, cv2.error)


def natural_key(path):
    return [int(piece) if piece.isdecimal() else piece.casefold() for piece in re.split(r'(\d+)', path.name)]


def contents(folder):
    photos, dirs = [], []
    with os.scandir(folder) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                continue
            path = Path(entry.path)
            if stat.S_ISDIR(info.st_mode):
                dirs.append(path)
            elif stat.S_ISREG(info.st_mode) and path.suffix.lower() in IMAGE_TYPES:
                photos.append(path)
    return sorted(photos, key=natural_key), sorted(dirs, key=natural_key)


def order_sources(folder, single_capture):
    """One directory per board, or flat images of one board / one capture per board."""
    photos, dirs = contents(folder)
    boards = [(p.name, [p], '') for p in photos] if single_capture else (
        [(folder.name, photos, '')] if photos else [])
    for directory in dirs:
        try:
            images, children = contents(directory)
            if not images:
                scans = [p for p in children if re.fullmatch(r'Сканирование\s+\d+', p.name, re.IGNORECASE)]
                if len(scans) == 1:
                    images, _ = contents(scans[0])
                elif len(scans) > 1:
                    boards.append((directory.name, [], 'У платы несколько сканирований. Выберите нужную папку.'))
                    continue
            boards.append((directory.name, images, ''))
        except OSError as error:
            boards.append((directory.name, [], str(error)))
    if not boards:
        raise ValueError('В папке нет снимков или подпапок плат.')
    return boards


def capture_groups(frames):
    groups, used = [], set()
    for index, frame in enumerate(frames):
        if index not in used and frame['targets']:
            indices = [i for i in related_profiles(frames, index, enrolled_only=True) if i not in used]
            groups.append(indices)
            used.update(indices)
    return groups


def capture_rules(board, frames, groups):
    """Keep edge observations only when no other capture covers the pad better."""
    scores, best = {}, {}
    for indices in groups:
        for i in indices:
            frame = frames[i]
            field = photo_interior(frame['size'], frame['matrix'])
            border = field.boundary
            span = field.area ** .5
            scores[i] = {}
            for ref in frame['targets']:
                pads = {pin: pad_geometry(board, frame, pin) for _, pin in numbered_pins(board, frame, ref)}
                visible = {pin for pin, geom in pads.items() if field.contains_properly(geom)}
                complete = len(visible) == len(pads)
                mask = exclusions(frame, ref)
                for pin, geom in pads.items():
                    score = (0, 0.)
                    if pin in visible and pin in frame['rules'] and not mask.covers(geom):
                        clearance = round(border.distance(geom) / span, 8)
                        score = (2 if complete else 1, clearance)
                    scores[i][ref, pin] = score
        # A different photo can replace this one only if every selectable profile covers the pin.
        for key in scores[indices[0]]:
            guaranteed = min(scores[i].get(key, (0, 0.)) for i in indices)
            best[key] = max(best.get(key, (0, 0.)), guaranteed)
    return {i: {pin: frames[i]['rules'].get(pin) for (ref, pin), score in ranked.items()
                if score >= best.get((ref, pin), (0, 0.))} for i, ranked in scores.items()}


def match_photo(images, name, single_capture):
    if single_capture and len(images) == 1:
        return images[0]
    exact = [p for p in images if p.name.casefold() == name.casefold()]
    candidates = exact or [p for p in images if p.stem.casefold() == Path(name).stem.casefold()]
    if len(candidates) != 1:
        raise ValueError(f'Найдено несколько снимков для {name}.' if candidates else f'Нет кадра {name}.')
    return candidates[0]


def register_profiles(frames, indices, sample, get_reference, cache=None):
    if len(indices) > 1:
        detail = capture_detail(sample)
        indices = sorted(indices, key=lambda i: profile_distance(detail, frames[i]['auto_capture']['detail']))
    for index in indices:
        raw = get_reference(index)
        try:
            features = None if cache is None else cache[index].setdefault('features', {})
            registration, quality = auto_register(raw, sample, reference_features=features)
        except ValueError as error:
            reason = str(error)
        else:
            return index, raw, registration, quality
    raise ValueError(reason)


@dataclass
class Capture:
    index: int
    path: Path | None = None
    matrix: tuple | None = None
    tone: dict | None = None
    note: str = ''
    photo: Image.Image | None = None


def file_stamp(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def check_capture(board, frames, indices, images, single_capture, auto_light, get_reference, rules_by_frame,
                  cache=None, *, observe=None):
    capture = Capture(indices[0])
    frame = frames[capture.index]
    try:
        capture.path = match_photo(images, capture_name(frame), single_capture)
        stamp = file_stamp(capture.path)
        sample, _ = load_image(capture.path, frame['levels'])
        if file_stamp(capture.path) != stamp:
            raise ValueError('Файл изменился во время чтения.')
        capture.photo = sample
        if observe:
            observe('Совмещение с эталоном', sample)
        capture.index, original, registration, _ = register_profiles(frames, indices, sample, get_reference, cache)
        frame = frames[capture.index]
        active = rules_by_frame[capture.index]
        if not active:
            return capture, []
        capture.matrix = compose(registration, frame['matrix'])
        capture.tone = NEUTRAL
        if auto_light:
            if observe:
                observe('Подбор яркости', sample)
            fit = automatic_exposure if frame.get('auto_capture') else match_exposure
            try:
                capture.tone = fit(original, sample, registration, exposure_exclusions(board, frame))
            except ValueError as error:
                capture.note = f'Без автокоррекции яркости. {error}'
        sample = adjust_photo(adjust_photo(sample, capture.tone), frame.get('photo'))
        capture.photo = sample
        measured = None
        if observe:
            total = len(active)
            done = 0
            observe('Измерение площадок', sample, done, total)
            def measured(row, bounds):
                nonlocal done
                done += 1
                observe('Измерение площадок', sample, done, total, row, bounds)
        rows = inspect_frame(board, frame, adjust_photo(original, frame.get('photo')), sample, capture.matrix,
                             preview_rules=active, on_measured=measured,
                             reference_cache=None if cache is None else cache[capture.index])
        if not rows:
            raise ValueError('В кадре нет площадок для проверки.')
    except PHOTO_ERRORS as error:
        rows = [dict(status='Не проверен', reasons=[str(error)])]
    return capture, rows


def board_summary(results):
    # A component may span multiple frames. Count each pad once, retaining its worst measured result.
    statuses, errors = {}, 0
    for _, rows in results:
        for row in rows:
            if 'pin' not in row:
                errors += 1
                continue
            statuses.setdefault((row['ref'], row['pin']), set()).add(row['status'])
    counts = Counter()
    for values in statuses.values():
        measured = values - {SKIPPED, 'Исключена', 'Не обучена'}
        if FAIL in measured:
            counts[FAIL] += 1
        elif measured - {PASS}:
            counts['Досмотр'] += 1
        elif PASS in measured:
            counts[PASS] += 1
        elif values != {'Исключена'}:
            counts['Без замера'] += 1
        else:
            counts['Исключена'] += 1
    if errors:
        counts['Кадры без проверки'] = errors
    return ' · '.join(f'{label}: {counts[label]}' for label in
                      (FAIL, 'Досмотр', 'Кадры без проверки', 'Без замера', PASS, 'Исключена') if counts[label])


LIMITS = {'overlap': ('overlap_min', None), 'void': (None, 'void_max'), 'max_void': (None, 'single_void_max'),
          'fill': ('fill_min', 'fill_max'), 'shift': (None, 'shift_max'), 'bridge': (None, 'bridge_max'),
          'roundness': ('round_min', None), 'roi_match': ('roi_min', None)}


def violations(row):
    rule = row.get('rule') or {}
    lines = []
    for metric, (minimum, maximum) in LIMITS.items():
        value = row.get(metric)
        if value is None or (metric == 'roundness' and not rule.get('bga')):
            continue
        lo, hi = rule.get(minimum), rule.get(maximum)
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            limit = f'{lo:g}–{hi:g}' if lo is not None and hi is not None else (
                f'≥ {lo:g}' if lo is not None else f'≤ {hi:g}')
            lines.append(f'{TITLES[metric]} {value:.2f}% (допуск {limit}%)')
    if 'area_delta' in rule and row.get('area') is not None and row.get('ref_area') is not None:
        for field, label, unit in [('area', 'Тёмная площадь', ' п.п.'), ('gray', 'Яркость', '')]:
            diff = abs(row[field] - row['ref_' + field])
            limit = rule[field + '_delta']
            if diff > limit:
                lines.append(f'{label} · разница {diff:.2f}{unit} (допуск ≤ {limit:g}{unit})')
    return lines
