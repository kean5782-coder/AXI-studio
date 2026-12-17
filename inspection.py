# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Эталонные кадры, области измерения и проверка следующей платы."""

import base64
import io
import json
import math
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageOps
from shapely import contains_xy
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, mapping, shape

from cad import Board, compose, inverse, xy
from contour_masks import ContourBank
from contacts import (DEFAULT_RULE, PAD_METHODS, SKIPPED, ContactImage, Segmentation, anchored_component, contact_rule,
                      contour_basis, contours, crop_bounds, fit_paste_edge, paste_setting, paste_threshold, paths, raster)
from imaging import adjust_photo, checked_tone, prepare_registration
from geometry_storage import convert_tables, freeze_polygon, pack_polygons, polygon_geometry, unpack_polygons
from training import exclusions, init_layout, inspection_field, install_profile, numbered_pins, owners, pad_geometry


MAP_FORMAT = "pcb-xray-map/1"
COMPACT_RECIPE = "pcb-xray-recipe/8"
RECIPE_FORMAT = "pcb-xray-recipe/7"
SERIES_RECIPE = "pcb-xray-recipe/6"
TONE_RECIPE = "pcb-xray-recipe/5"
ROI_RECIPE = "pcb-xray-recipe/4"
PHOTO_RECIPE = "pcb-xray-recipe/3"
CONTACT_RECIPE = "pcb-xray-recipe/2"
OLD_RECIPE = "pcb-xray-recipe/1"


def load_image(path, levels=None):
    """Use the reference intensity window for all subsequent high-bit-depth images."""
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original)
        high = image.mode in ("I", "F") or image.mode.startswith("I;16")
        if levels is not None and high != (levels['kind'] == 'high'):
            raise ValueError("Разрядность эталона и проверочного снимка различается.")
        if not high:
            return image.convert("L"), {"kind": "8bit"}
        values = np.asarray(image, dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("В снимке есть неопределённые значения яркости.")
        if levels is None:
            low, high_value = (float(v) for v in np.percentile(values, [.1, 99.9]))
            if high_value <= low:
                low, high_value = float(values.min()), float(values.max())
            if high_value <= low:
                raise ValueError("У эталона нет перепада яркости.")
            levels = dict(kind='high', low=low, high=high_value)
        scaled = (values - levels['low']) * (255.0/(levels['high']-levels['low']))
        return Image.fromarray(np.uint8(np.clip(scaled, 0, 255))), levels


def checked_rule(threshold, area_delta, gray_delta):
    vals = tuple(float(str(v).replace(",", ".")) for v in (threshold, area_delta, gray_delta))
    if not all(0 <= v <= top for v, top in zip(vals, (255, 100, 255))) or not vals[0].is_integer():
        raise ValueError("Порог — целое 0…255, допуск площади — 0…100 п.п., допуск яркости — 0…255.")
    return dict(threshold=int(vals[0]), area_delta=vals[1], gray_delta=vals[2])


def checked_polygon(points):
    if len(points) < 3:
        raise ValueError("Укажите хотя бы три вершины полигона.")
    poly = Polygon(points)
    if not poly.is_valid or poly.area < 1e-10:
        raise ValueError("Полигон должен иметь площадь и простой контур без пересечений.")
    return mapping(poly)


def encode_image(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return base64.b64encode(stream.getvalue()).decode('ascii')


def make_frame(name, image, levels, matrix, anchors):
    return dict(name=name, image=encode_image(image),
                size=list(image.size), levels=levels, matrix=matrix, anchors=anchors,
                targets=[], rules={}, groups={}, outlines={}, ignore=[], added={}, removed=[], local_ignore={})


def reference_image(frame, *, original=False):
    with Image.open(io.BytesIO(base64.b64decode(frame['image'], validate=True))) as image:
        if image.mode != 'L' or list(image.size) != frame['size']:
            raise ValueError("Повреждён эталонный кадр в программе.")
        raw = image.copy()
    return raw if original else adjust_photo(raw, frame.get('photo'))


def exposure_exclusions(board, frame):
    matrix = frame['matrix']
    for ref in frame['targets']:
        for _, pin in numbered_pins(board, frame, ref):
            yield affine_transform(pad_geometry(board, frame, pin), matrix)
        for polygon in frame['local_ignore'].get(ref, ()):
            yield affine_transform(shape(polygon), matrix)
    for polygon in frame['ignore']:
        yield affine_transform(shape(polygon), matrix)


def measure(values, region, matrix, threshold):
    if region.is_empty:
        return None, "Исключена"
    px = affine_transform(region, matrix)
    x0, y0, x1, y1 = px.bounds
    h, w = values.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None, "Вне кадра"
    left, top, right, bottom = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    xx = np.arange(left, right, dtype=float)[None, :] + .5
    yy = np.arange(top, bottom, dtype=float)[:, None] + .5
    mask = contains_xy(px, xx, yy)
    data = values[top:bottom, left:right][mask]
    if data.size < 9:
        return None, "Мало пикселей"
    return (float(np.mean(data <= threshold)*100), float(data.mean())), ""


def roi_tile(image, region, matrix):
    polygon = affine_transform(region, matrix)
    height, width = image.shape
    x, y, right, bottom = polygon.bounds
    if not (0 <= x and 0 <= y and right <= width and bottom <= height):
        return 'Вне кадра'
    bounds = crop_bounds(polygon, width, height)
    mask = raster(polygon, bounds)
    if mask.sum() < 9:
        return 'Мало пикселей'
    l,t,r,b = bounds
    # A retained tile must not keep the full training photograph in memory.
    return mask, image[t:b,l:r].copy(), l, t


def difference_paths(details):
    wrong, left, top, target = details
    return [[xy(target, point) for point in path] for path in paths(contours(wrong), left, top)]


def compare_tiles(reference, sample, ref_matrix, sample_matrix, rule, *, defer_paths=False):
    if isinstance(reference, str):
        return {}, reference + ' (эталон)'
    if isinstance(sample, str):
        return {}, sample
    # Interpolate only pixels inside the corresponding sample ROI.
    mask, base, left, top = reference
    sample_mask, values, sample_left, sample_top = sample
    target = compose(sample_matrix, inverse(ref_matrix))
    h, w = mask.shape
    y,x = np.ogrid[:h,:w]
    sx,sy = xy(target, (x+left+.5,y+top+.5))
    mx = (sx-sample_left-.5).astype('float32')
    my = (sy-sample_top-.5).astype('float32')
    weight = sample_mask.astype('float32')
    support = cv2.remap(weight, mx, my, cv2.INTER_LINEAR)
    valid = mask & (support > 0)
    if valid.sum() < 9 or np.any(mask & ~valid):
        return {'reasons':['Недостаточно соответствующих пикселей ROI']}, 'Досмотр'
    actual = cv2.remap(values * weight, mx, my, cv2.INTER_LINEAR)
    diff = np.abs(base[valid] - actual[valid] / support[valid])
    wrong = np.zeros_like(valid)
    wrong[valid] = diff > rule.get('roi_delta', DEFAULT_RULE['roi_delta'])
    match = 100 * (len(diff) - int(wrong.sum())) / len(diff)
    regions = wrong, left, top, target
    ok = match >= rule.get('roi_min', DEFAULT_RULE['roi_min'])
    return dict(roi_match=match, roi_difference=float(diff.mean()), differences=regions if defer_paths else difference_paths(regions),
                reasons=[] if ok else ['Совпадение ROI']), 'В допуске' if ok else 'Отклонение'


def compare_roi(reference, sample, region, ref_matrix, sample_matrix, rule):
    return compare_tiles(roi_tile(reference, region, ref_matrix), roi_tile(sample, region, sample_matrix),
                         ref_matrix, sample_matrix, rule)


def suggest_paste_thresholds(board, frame, reference, ref, rules):
    pins = [pin for pin, rule in rules.items() if rule.get('pad_method') != 'roi']
    fitted, errors = {}, {}
    if pins:
        layout = ContactImage(board, frame, np.asarray(reference), frame['matrix'], exclusions(frame, ref), board.contact_side(ref))
        for pin in pins:
            pad = layout.pads.get(pin)
            if pad is None or pad.issue or pad.index in layout.collisions:
                continue
            _, values, nominal, available = layout.pad_window(pad)
            try:
                if rules[pin].get('pad_method') == 'edge':
                    fitted[pin] = guide_edge(layout, pad, rules[pin])
                else:
                    fitted[pin] = paste_threshold(values, nominal, available)
            except ValueError as error:
                errors[pin] = str(error)
    return fitted, errors


def gerber_guides(board, frame, selection):
    field = inspection_field(frame, frame['size'], frame['matrix'])
    owner = owners(board, frame)
    pins = selection or board.query(field)
    return {pin: owner[pin] for pin in pins if pin in owner and pin in board.pads
            and field.contains_properly(board.pads[pin])}


def exclusion_scope(board, frame, ref):
    local = ref if frame['local_ignore'].get(ref) or frame.get('disabled_ignore', {}).get(ref) else None
    return local, board.contact_side(ref)


def guide_threshold(layout, pad):
    _, values, nominal, available = layout.pad_window(pad)
    try:
        return paste_threshold(values, nominal, available)
    except ValueError:
        # The opening may lie inside a larger deposit or include mostly background.
        _, values, nominal, available = layout.pad_window(pad, margin_factor=2)
        distance = cv2.distanceTransform((~nominal).astype('uint8'), cv2.DIST_L2, 5)
        l,t,r,b = pad.bounds
        background = values[available & (distance >= max(5, max(r-l, b-t) * .75))]
        if not background.size:
            raise ValueError("Вокруг площадки недостаточно свободного фона.") from None
        middle = float(np.median(background))
        noise = 1.4826 * np.median(np.abs(background - middle))
        seed = nominal & available & (values <= middle - max(5., 3 * noise))
        solid = values[anchored_component(seed, nominal)]
        if solid.size < 9:
            raise ValueError("На площадке Gerber нет различимого связного припоя.") from None
        return paste_threshold(values, nominal, available, solid, background)


def guide_edge(layout, pad, rule):
    level = fit_paste_edge([layout.pad_window(pad)[1:]], paste_setting(rule)[0])
    if level is None:
        raise ValueError('У площадки не найдена замкнутая внешняя граница припоя.')
    return level


def fit_reference_outlines(board, frame, reference, guides, rules):
    # Start every fit from the original Gerber. Keep manually drawn pads as neighbours.
    guide_frame = dict(frame, outlines={k:v for k,v in frame['outlines'].items() if k not in board.pads})
    scopes = defaultdict(list)
    for pin, ref in guides.items():
        scopes[exclusion_scope(board, frame, ref)].append(pin)
    values = np.asarray(reference)
    to_board = inverse(frame['matrix'])
    outlines, errors, fitted = {}, {}, rules.copy()
    for (scope, side), pins in scopes.items():
        layout = ContactImage(board, guide_frame, values, frame['matrix'], exclusions(frame, scope), side)
        batches = defaultdict(list)
        for pin in pins:
            pad = layout.pads[pin]
            if pad.issue or pad.index in layout.collisions:
                errors[pin] = pad.issue or 'Пересечение площадок Gerber'
                continue
            try:
                rule = rules[pin]
                method = 'edge' if rule.get('pad_method') == 'edge' else 'paste'
                threshold = guide_edge(layout, pad, rule) if method == 'edge' else guide_threshold(layout, pad)
            except ValueError as error:
                errors[pin] = str(error)
            else:
                batches[threshold, method].append(pin)
        for (threshold, method), batch in batches.items():
            segmented = Segmentation(layout, threshold, batch, method=method)
            for pin in batch:
                try:
                    outlines[pin] = segmented.reference_outline(layout.pads[pin], to_board)
                except ValueError as error:
                    errors[pin] = str(error)
                else:
                    if rules[pin].get('pad_method') != 'roi':
                        key = 'paste_edge' if method == 'edge' else 'threshold'
                        fitted[pin] = {**rules[pin], key: threshold}
    return measure_reference_outlines(board, frame, reference, guides, fitted, outlines, errors)


def measure_reference_outlines(board, frame, reference, guides, rules, outlines, errors=None):
    outlines = outlines.copy()
    errors = dict(errors or {})
    values = np.asarray(reference)
    draft = dict(frame, targets=list(dict.fromkeys(guides.values())))
    # Removing a conflicting proposal restores that pad's previous outline.
    # Recheck the resulting layout, also when accepting only part of a preview.
    while True:
        draft['outlines'] = {**frame['outlines'], **outlines}
        scopes = defaultdict(list)
        for pin in outlines:
            scopes[exclusion_scope(board, frame, guides[pin])].append(pin)
        invalid = {}
        for (scope, side), pins in scopes.items():
            layout = ContactImage(board, draft, values, frame['matrix'], exclusions(frame, scope), side)
            for pin in pins:
                pad = layout.pads.get(pin)
                if pad is None or pad.issue or pad.index in layout.collisions:
                    invalid[pin] = (pad.issue or 'Контур пересекает другую площадку') if pad else 'Контур на границе кадра'
        if not invalid:
            break
        errors.update(invalid)
        for pin in invalid:
            del outlines[pin]
    active = {pin: rules[pin] if pin in outlines else None for pin in guides}
    rows = inspect_frame(board, draft, reference, reference, frame['matrix'], preview_rules=active)
    for row in rows:
        pin = row['pin']
        row['reference_outline'] = outlines.get(pin)
        if pin in errors:
            row.update(status='Контур не обучен', reasons=[errors[pin]], rule=rules[pin])
    return rows


def trained_contours(outline, rule, examples, *, validated=False):
    basis = contour_basis(outline, *paste_setting(rule))
    matches = [(name, variant['shape']) for name, variant in examples if variant['basis'] == basis]
    bank = ContourBank([polygon_geometry(poly) for _, poly in matches], validated=validated)
    # An open recipe's prepared bank also survives a concurrent edit to the editor.
    return (deepcopy(matches) if validated else matches), bank


def inspect_frame(board, frame, reference, sample, sample_matrix, *, preview_ref=None, preview_rules=None,
                  capture_outlines=False, on_measured=None, reference_cache=None):
    ref_values = np.asarray(reference)
    sample_values = np.asarray(sample)
    result = []
    batches = defaultdict(lambda: defaultdict(list))
    roi_examples, contour_examples = defaultdict(list), defaultdict(list)
    example_pixels = {}
    # An order owns one cache per frozen recipe frame. Interactive edits get a fresh one.
    cache = {} if reference_cache is None else reference_cache
    roi_tiles = cache.setdefault('roi', {})
    baselines = cache.setdefault('baselines', {})
    variants_by_pin = cache.setdefault('variants', {})
    for idx, example in enumerate(frame.get('examples', ())):
        for pin in example['roi']:
            roi_examples[pin].append((idx, example))
        for pin, contour in example['contours'].items():
            contour_examples[pin].append((example['name'], contour))
    field = inspection_field(frame, sample.size, sample_matrix)
    for ref in ([preview_ref] if preview_ref is not None else frame['targets']):
        excluded = exclusions(frame, ref)
        for index, pin in numbered_pins(board, frame, ref):
            if preview_rules is not None and pin not in preview_rules:
                continue
            rule = (preview_rules if preview_rules is not None else frame['rules']).get(pin)
            row = dict(ref=ref, index=index, pin=pin, group=frame['groups'].get(pin, ''),
                       status="", ref_area=None, area=None, ref_gray=None, gray=None, rule=rule)
            outline = pad_geometry(board, frame, pin)
            if not field.contains_properly(outline):
                row.update(status=SKIPPED, reasons=['Контур на границе или за пределами снимка'])
                result.append(row)
                if on_measured:
                    on_measured(row, None)
                continue
            region = outline.difference(excluded)
            if region.is_empty:
                row['status'] = "Исключена"
            elif rule is None:
                row['status'] = "Не обучена"
            elif rule.get('pad_method') == 'roi':
                sample_tile = roi_tile(sample_values, region, sample_matrix)
                if (pin, -1) not in roi_tiles:
                    roi_tiles[pin, -1] = roi_tile(ref_values, region, frame['matrix'])
                metrics, row['status'] = compare_tiles(roi_tiles[pin, -1], sample_tile, frame['matrix'], sample_matrix,
                                                       rule, defer_paths=True)
                if pin in roi_examples:
                    winner = frame['name']
                    score = metrics.get('roi_match', -1.)
                    compared = int(score >= 0)
                    for idx, example in roi_examples[pin]:
                        matrix = compose(example['registration'], frame['matrix'])
                        if (pin, idx) not in roi_tiles:
                            if idx not in example_pixels:
                                photo = adjust_photo(reference_image(example, original=True), example.get('tone'))
                                example_pixels[idx] = np.asarray(adjust_photo(photo, frame.get('photo')))
                            roi_tiles[pin, idx] = roi_tile(example_pixels[idx], region, matrix)
                        candidate, status = compare_tiles(roi_tiles[pin, idx], sample_tile, matrix, sample_matrix,
                                                          rule, defer_paths=True)
                        match = candidate.get('roi_match')
                        if match is not None:
                            compared += 1
                            if match > score:
                                metrics, row['status'], score, winner = candidate, status, match, example['name']
                    metrics.update(example_count=compared, example_total=1+len(roi_examples[pin]))
                    if compared:
                        metrics['example_name'] = winner
                if 'differences' in metrics:
                    metrics['differences'] = difference_paths(metrics['differences'])
                row.update(metrics)
                if capture_outlines and metrics.get('roi_match') is not None:
                    row['reference_outline'] = mapping(outline)
            elif rule.get('pad_method') == 'edge':
                batches[exclusion_scope(board, frame, ref)][paste_setting(rule)].append(row)
            else:
                if pin not in baselines:
                    baselines[pin] = measure(ref_values, region, frame['matrix'], rule['threshold'])
                baseline, reason = baselines[pin]
                if baseline:
                    row['ref_area'], row['ref_gray'] = baseline
                if 'overlap_min' in rule:
                    if reason:
                        row['status'] = reason+' (эталон)'
                    else:
                        scope = exclusion_scope(board, frame, ref)
                        batches[scope][paste_setting(rule)].append(row)
                else:
                    actual, sample_reason = measure(sample_values, region, sample_matrix, rule['threshold'])
                    if actual:
                        row['area'], row['gray'] = actual
                    row['status'] = (reason+" (эталон)") if reason else sample_reason
                    if not row['status']:
                        ok = abs(actual[0]-baseline[0]) <= rule['area_delta'] and abs(actual[1]-baseline[1]) <= rule['gray_delta']
                        row['status'] = "В допуске" if ok else "Отклонение"
            result.append(row)
            if on_measured and row['status']:
                on_measured(row, crop_bounds(affine_transform(outline, sample_matrix), *sample.size))
    for (scope, side), thresholds in batches.items():
        layout = ContactImage(board, frame, sample_values, sample_matrix, exclusions(frame, scope), side)
        for (threshold, method), rows in thresholds.items():
            segmented = Segmentation(layout, threshold, (row['pin'] for row in rows), method=method)
            for row in rows:
                pin = row['pin']
                variants, geometries = (), ()
                if pin in contour_examples:
                    if pin not in variants_by_pin:
                        variants_by_pin[pin] = trained_contours(pad_geometry(board, frame, pin), row['rule'], contour_examples[pin])
                    variants, geometries = variants_by_pin[pin]
                metrics, row['status'] = segmented.inspect(pin, row['rule'], variants, frame['name'],
                                                          capture_outline=capture_outlines, geometries=geometries)
                if len(variants) < len(contour_examples.get(pin, ())):
                    metrics['example_stale'] = len(contour_examples[pin]) - len(variants)
                row.update(metrics)
                if on_measured:
                    pad = layout.pads.get(pin)
                    on_measured(row, pad.bounds if pad else None)
    return result


def recipe_document(board, frames=None, bound_only=False):
    version = SERIES_RECIPE if frames and any(f.get('examples') for f in frames) else TONE_RECIPE
    if frames and any(f.get('auto_capture') for f in frames):
        version = RECIPE_FORMAT
    doc = dict(format=MAP_FORMAT if frames is None else version, unit="mm",
               board=board.to_dict(bound_only=bound_only))
    if frames is not None:
        doc['frames'] = frames
        doc['component_defaults'] = board.training_defaults
        if board.references:
            photos = dict(board.references['photos'])
            for frame in frames:
                key = frame.get('reference_key')
                if key in photos and photos[key].get('image') == frame['image']:
                    photos[key] = {k:v for k,v in photos[key].items() if k != 'image'}
            doc['board']['references'] = dict(board.references, photos=photos)
    return doc


@contextmanager
def atomic_output(path, mode, **kwargs):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix="."+path.stem+"-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, mode, **kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def save_document(path, board, frames=None, bound_only=False):
    if Path(path).suffix.lower() == '.axitrain':
        raise ValueError('Для карты или готового рецепта выберите файл JSON. Сеанс сохраняется кнопкой «Отложить…».')
    with atomic_output(path, 'w', encoding='utf-8') as f:
        document = recipe_document(board, frames, bound_only)
        if frames and any(e['contours'] for frame in frames for e in frame.get('examples', ())):
            document = convert_tables(document, pack_polygons)
            document['format'] = COMPACT_RECIPE
        json.dump(document, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def validate_layout(board, frame, inspection_cache=None):
    init_layout(frame)
    if 'auto_capture' in frame:
        profile = frame['auto_capture']
        if (not isinstance(profile, dict) or not isinstance(profile.get('source'), str)
                or not profile['source'] or Path(profile['source']).name != profile['source']
                or type(profile.get('detail')) not in (int,float) or not 0 <= profile['detail'] <= 255
                or ('min_success' in profile and (type(profile['min_success']) not in (int,float)
                                                  or not 0 <= profile['min_success'] <= 100))):
            raise ValueError("Повреждён профиль автообучения кадра.")
    extra = [k for pins in frame['added'].values() for k in pins]
    bindings = frame.get('bindings', {})
    local_base = [k for pins in bindings.values() for k in pins]
    cad_owners = board.owners()
    if (any(ref not in board.parts or board.parts[ref]['pins'] for ref in bindings)
            or len(local_base) != len(set(local_base)) or not set(local_base) <= board.pads.keys()
            or set(local_base) & cad_owners.keys()):
        raise ValueError("Нарушена локальная привязка Gerber.")
    if (len(extra) != len(set(extra)) or set(extra) & board.pads.keys()
            or not set(extra) <= frame['outlines'].keys()
            or not set(frame['removed']) <= (cad_owners.keys() | set(local_base))
            or not (frame['added'].keys() | frame['local_ignore'].keys() | set(frame['targets'])) <= board.parts.keys()):
        raise ValueError("Нарушены связи локальных площадок программы.")
    own = owners(board, frame)
    methods = frame.get('training_methods', {})
    if not isinstance(methods, dict) or not methods.keys() <= own.keys() or any(m not in (*PAD_METHODS, 'auto') for m in methods.values()):
        raise ValueError('Неизвестная площадка или способ автообучения.')
    for ref, indices in frame.get('disabled_ignore', {}).items():
        if ref not in board.parts or any(type(i) is not int or not 0 <= i < len(frame['ignore']) for i in indices):
            raise ValueError("Неизвестная зона исключения в кадре.")
    if (not frame['rules'].keys() <= {k for k, ref in own.items() if ref in frame['targets']}
            or not (frame['outlines'].keys() | frame['groups'].keys()) <= own.keys()):
        raise ValueError("Обучение ссылается на отсутствующие площадки.")
    for rule in frame['rules'].values():
        if 'area_delta' in rule:
            checked_rule(**rule)
        elif {'threshold','void_threshold','overlap_min','void_max','fill_min','fill_max','shift_max',
              'bridge_max','bga','round_min'} <= rule.keys():
            contact_rule(**rule)
        else:
            raise ValueError("Неизвестные параметры контроля.")
    masks = [p for items in frame['local_ignore'].values() for p in items]
    for poly in [*frame['outlines'].values(), *frame['ignore'], *masks]:
        g = polygon_geometry(poly)
        if g.geom_type != 'Polygon' or not g.is_valid or g.is_empty:
            raise ValueError("Повреждён полигон обучения.")
        freeze_polygon(poly, g)
    seen = set()
    roi_regions = {}
    contour_examples = defaultdict(list)
    for idx, example in enumerate(frame.get('examples', ())):
        key = example['id']
        if (not isinstance(key, str) or len(key) != 64 or key in seen or not example['name']
                or not (set(example['roi']) | example['contours'].keys()) <= own.keys()):
            raise ValueError("Повреждены привязки образцов обучения.")
        seen.add(key)
        registration = example['registration']
        if len(registration) != 6 or not all(math.isfinite(v) for v in registration):
            raise ValueError("Повреждено совмещение образца обучения.")
        inverse(registration)
        checked_tone(example.get('tone'))
        if example['roi']:
            raw = reference_image(example, original=True)
            # The PNG is already decoded for validation. Retain only the trained
            # regions needed for inspection, with the recipe's exact tone and pose.
            if inspection_cache is not None:
                photo = adjust_photo(adjust_photo(raw, example.get('tone')), frame.get('photo'))
                pixels = np.asarray(photo)
                matrix = compose(example['registration'], frame['matrix'])
                tiles = inspection_cache.setdefault('roi', {})
                for pin in example['roi']:
                    if frame['rules'].get(pin, {}).get('pad_method') == 'roi':
                        if pin not in roi_regions:
                            roi_regions[pin] = pad_geometry(board, frame, pin).difference(exclusions(frame, own[pin]))
                        if not roi_regions[pin].is_empty:
                            tiles[pin, idx] = roi_tile(pixels, roi_regions[pin], matrix)
        for pin, variant in example['contours'].items():
            geom = polygon_geometry(variant['shape'])
            if geom.geom_type != 'Polygon' or geom.is_empty or not geom.is_valid or len(variant['basis']) != 64:
                raise ValueError("Повреждён контур образца обучения.")
            freeze_polygon(variant['shape'], geom)
            if inspection_cache is not None:
                contour_examples[pin].append((example['name'], variant))
    if inspection_cache is not None:
        banks = inspection_cache.setdefault('variants', {})
        for pin, samples in contour_examples.items():
            rule = frame['rules'].get(pin, {})
            if 'overlap_min' in rule and rule.get('pad_method') != 'roi':
                banks[pin] = trained_contours(pad_geometry(board, frame, pin), rule, samples, validated=True)


def load_document(path, *, inspection_cache=None):
    return parse_document(json.loads(Path(path).read_text(encoding='utf-8-sig')), inspection_cache=inspection_cache)


def parse_document(doc, *, inspection_cache=None):
    formats = (COMPACT_RECIPE, RECIPE_FORMAT, SERIES_RECIPE, TONE_RECIPE, ROI_RECIPE, PHOTO_RECIPE, CONTACT_RECIPE)
    if doc.get('format') not in (MAP_FORMAT, OLD_RECIPE, *formats) or doc.get('unit') != 'mm':
        raise ValueError("Выберите JSON карты или программы, сохранённый в AXI Studio.")
    if doc['format'] == COMPACT_RECIPE:
        doc = convert_tables(doc, unpack_polygons)
    board = Board.from_dict(doc['board'])
    frames = doc['frames'] if doc['format'] != MAP_FORMAT else []
    photos = board.references.get('photos', {})
    for frame in frames:
        if frame.get('reference_key') in photos:
            photos[frame['reference_key']].setdefault('image', frame['image'])
    # Extract features while validating the remaining geometry and training PNGs.
    # One outstanding image keeps preparation memory independent of recipe length.
    with ThreadPoolExecutor(max_workers=1) as pool:
        features = None
        for i, frame in enumerate(frames):
            inverse(frame['matrix'])
            raw = reference_image(frame, original=True)
            checked_tone(frame.get('photo'))
            cache = inspection_cache.setdefault(i, {}) if inspection_cache is not None and frame['targets'] else None
            if cache is not None:
                if features is not None:
                    previous['features'] = features.result()
                previous, features = cache, pool.submit(prepare_registration, raw)
            validate_layout(board, frame, cache)
        if features is not None:
            previous['features'] = features.result()
    if doc['format'] in formats:
        board.training_defaults = doc.get('component_defaults', {})
        # Old recipes wrote 20/90 even for pads which had never used ROI.
        for layout in [*frames, *board.training_defaults.values()]:
            for rule in layout['rules'].values():
                if (rule.get('pad_method') == 'paste'
                        and (rule.get('roi_delta'), rule.get('roi_min')) == (20, 90)):
                    rule.update(roi_delta=DEFAULT_RULE['roi_delta'], roi_min=DEFAULT_RULE['roi_min'])
        probe = dict(targets=[], rules={}, groups={}, outlines={}, ignore=[])
        init_layout(probe)
        for ref, profile in board.training_defaults.items():
            if ref not in board.parts:
                raise ValueError("В групповом обучении указана неизвестная позиция.")
            base = set(board.parts[ref]['pins'] or profile.get('bindings', []))
            scope = base.union(profile['added'])
            if (not set(profile['removed']) <= base or
                    not (profile['outlines'].keys() | profile['rules'].keys() | profile['groups'].keys()
                         | profile.get('training_methods', {}).keys()) <= scope):
                raise ValueError("Правки в групповом обучении относятся к другой позиции.")
            install_profile(board, probe, ref, profile)
        validate_layout(board, probe)
    return board, frames
