# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Измерения по порогу яркости в зарегистрированном рентгеновском кадре."""

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from shapely import box as pixel_boxes, union_all
from shapely.affinity import affine_transform
from shapely.geometry import Polygon, mapping, shape

from cad import compose, inverse
from contour_masks import ContourBank, raster
from training import inspection_field, numbered_pins, owners, pad_geometry


PAD_METHODS = {'paste': 'Контур пасты', 'roi': 'Сравнение ROI', 'edge': 'Контур по границе'}
SKIPPED = 'Пропущена'
VOID_METHODS = {'color': 'По цвету', 'contour': 'По контурам'}
DEFAULT_RULE = dict(threshold=128, void_threshold=129, overlap_min=70., void_max=30.,
                    fill_min=70., fill_max=105., shift_max=30., bridge_max=0.,
                    bga=False, round_min=70., min_void_pixels=1, single_void_max=None,
                    void_method='color', void_high=255, void_edge=20, void_margin=1,
                    pad_method='paste', paste_edge=20, roi_delta=30, roi_min=69.)
METRICS = ('overlap', 'void', 'max_void', 'fill', 'shift', 'bridge', 'roundness', 'roi_match')
TITLES = dict(overlap='Совпадение контура', void='Пустоты', fill='Заполнение',
              max_void='Крупнейшая пустота', shift='Смещение', bridge='Перемычка', roundness='Округлость BGA',
              roi_match='Совпадение ROI')


def contact_rule(**settings):
    contrast = settings.pop('void_contrast', None)
    rule = {**DEFAULT_RULE, **settings}
    if rule.keys() != DEFAULT_RULE.keys() or type(rule['bga']) is not bool:
        raise ValueError("Некорректные параметры контроля контакта.")
    if rule['pad_method'] not in PAD_METHODS or rule['void_method'] not in VOID_METHODS:
        raise ValueError("Неизвестный способ проверки площадки или поиска пустот.")
    for key in rule:
        if key in ('bga', 'pad_method', 'void_method'):
            continue
        if key == 'single_void_max' and (rule[key] is None or str(rule[key]).strip() == ''):
            rule[key] = None
            continue
        value = float(str(rule[key]).replace(',', '.'))
        if not math.isfinite(value) or value < 0:
            raise ValueError("Введите конечные неотрицательные допуски.")
        if key == 'min_void_pixels':
            if not value.is_integer() or value < 1:
                raise ValueError("Минимальная площадь пустоты должна быть целым числом от 1 пикселя.")
            value = int(value)
        elif key in ('threshold', 'void_threshold', 'void_high', 'roi_delta', 'void_edge', 'paste_edge'):
            if not value.is_integer() or value > 255:
                raise ValueError("Пороги яркости и разности должны быть целыми от 0 до 255.")
            if key in ('void_edge', 'paste_edge') and value < 1:
                raise ValueError("Порог границы должен быть от 1 до 255.")
            value = int(value)
        elif key == 'void_margin':
            if not value.is_integer() or not 1 <= value <= 30:
                raise ValueError("Отступ пустот от края должен быть от 1 до 30 пикселей.")
            value = int(value)
        elif key not in ('fill_min', 'fill_max', 'shift_max') and value > 100:
            raise ValueError("Проверьте процентный допуск: допустимо от 0 до 100.")
        rule[key] = value
    if rule['fill_min'] > rule['fill_max']:
        raise ValueError("Минимум заполнения превышает максимум.")
    if (rule['pad_method'] != 'roi' and rule['void_method'] == 'color'
            and rule['void_threshold'] > rule['void_high'] and contrast is None):
        raise ValueError("Нижняя граница яркости пустот превышает верхнюю.")
    if contrast is not None:
        contrast = float(contrast)
        if not math.isfinite(contrast) or not -255 <= contrast <= 255:
            raise ValueError("Некорректное обучение яркости пустот.")
        rule['void_contrast'] = contrast
    return rule


def crop_bounds(geom, w, h):
    x0, y0, x1, y1 = geom.bounds
    return max(0, math.floor(x0)), max(0, math.floor(y0)), min(w, math.ceil(x1)), min(h, math.ceil(y1))


def paste_setting(rule):
    if rule.get('pad_method') == 'edge':
        return rule.get('paste_edge', DEFAULT_RULE['paste_edge']), 'edge'
    return rule['threshold'], 'paste'


def training_rule(frame, pin, default, preview=None):
    rule = preview or frame['rules'].get(pin, default)
    method = frame.get('training_methods', {}).get(pin)
    if method is None:
        return rule
    if 'area_delta' in rule:
        rule = dict(default, threshold=rule['threshold'])
    return rule if method == 'auto' else dict(rule, pad_method=method)


def contour_basis(geometry, threshold, method='paste'):
    # Retain the exact signature of brightness-based examples in existing recipes.
    prefix = b'edge' if method == 'edge' else b''
    return hashlib.sha256(prefix + bytes([int(threshold)]) + geometry.normalize().wkb).hexdigest()


@dataclass
class Pad:
    name: str
    index: int
    geom: object
    bounds: tuple
    mask: np.ndarray
    count: int
    issue: str


class ContactImage:
    """Rasterize the trained layout once per image and exclusion mask."""
    def __init__(self, board, frame, values, matrix, excluded, side=None):
        self.side = side
        self.values = values
        self.matrix = matrix
        h, w = values.shape
        self.seeds = np.zeros((h, w), np.int32)
        self.ignore = np.zeros((h, w), bool)
        ignored = affine_transform(excluded, matrix)
        if not ignored.is_empty:
            l, t, r, b = crop_bounds(ignored, w, h)
            if l < r and t < b:
                self.ignore[t:b, l:r] = raster(ignored, (l,t,r,b))
        self.pads = {}
        self.by_index = [None]
        self.collisions = set()
        owner = owners(board, frame)
        field = inspection_field(frame, (w, h), matrix)
        candidates = set(board.query(field)) | set(frame['outlines'])
        for ref in dict.fromkeys(owner[k] for k in sorted(candidates) if k in owner):
            if side is not None and board.parts[ref]['side'] != side:
                continue
            for n, k in numbered_pins(board, frame, ref):
                if k not in candidates:
                    continue
                outline = pad_geometry(board, frame, k)
                if not field.contains_properly(outline):
                    continue
                geom = affine_transform(outline, matrix)
                effective = geom if ignored.is_empty else geom.difference(ignored)
                bounds = crop_bounds(geom, w, h)
                l, t, r, b = bounds
                mask = raster(effective, bounds)
                count = int(mask.sum())
                issue = ''
                if effective.is_empty:
                    issue = 'Исключена'
                elif count < 9:
                    issue = 'Мало пикселей'
                index = len(self.by_index)
                tile = self.seeds[t:b,l:r]
                conflicts = tile[mask]
                if conflicts.any():
                    self.collisions.update(np.unique(conflicts[conflicts > 0]).tolist())
                    self.collisions.add(index)
                tile[mask] = index
                pad = Pad(f'{ref}/{n}', index, geom, bounds, mask, count, issue)
                self.pads[k] = pad
                self.by_index.append(pad)

    def pad_window(self, pad, *, margin_factor=.65):
        """Crop the pad and its local background for sampling or painting."""
        h, w = self.values.shape
        l, t, r, b = pad.geom.bounds
        margin = max(6, margin_factor * max(r-l, b-t))
        x, y = max(0, math.floor(l-margin)), max(0, math.floor(t-margin))
        crop = np.s_[y:min(h, math.ceil(b+margin)), x:min(w, math.ceil(r+margin))]
        seeds = self.seeds[crop]
        available = ~self.ignore[crop] & ((seeds == 0) | (seeds == pad.index))
        nominal = np.zeros(seeds.shape, bool)
        l, t, r, b = pad.bounds
        nominal[t-y:b-y, l-x:r-x] = pad.mask
        return (x, y), self.values[crop], nominal, available


def contours(mask):
    return cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def filled_silhouette(mask):
    filled = np.zeros(mask.shape, 'uint8')
    cv2.drawContours(filled, contours(mask), -1, 1, cv2.FILLED)
    return filled.astype(bool)


def anchored_component(mask, anchors):
    """Keep the single connected deposit with the most pixels on the guide."""
    count, labels = cv2.connectedComponents(mask.astype('uint8'), connectivity=4)
    overlap = np.bincount(labels[anchors], minlength=count)
    overlap[0] = 0
    return labels == overlap.argmax() if overlap.any() else np.zeros_like(mask, dtype=bool)


def mask_polygon(mask):
    # Runs retain the full area of boundary pixels, including on small BGA pads.
    edges = np.diff(np.pad(mask.astype('int8'), ((0, 0), (1, 1))), axis=1)
    rows, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    poly = union_all(pixel_boxes(starts, rows, ends, rows+1)).simplify(.35, preserve_topology=True)
    if poly.is_empty or poly.geom_type != 'Polygon' or not poly.is_valid:
        raise ValueError("Для одной площадки нужен связный контур.")
    return poly


def paths(outlines, x, y):
    return [(cv2.approxPolyDP(c, .35, True).reshape(-1, 2) + (x+.5, y+.5)).tolist() for c in outlines]


def class_threshold(dark, light):
    """Inclusive upper threshold for the darker class, with equal weight for each class."""
    if not dark.size or not light.size or np.median(dark) >= np.median(light):
        raise ValueError("Отметьте различимые по яркости примеры обоих классов.")
    dark_cdf = np.bincount(dark, minlength=256).cumsum()[:-1] / dark.size
    light_cdf = np.bincount(light, minlength=256).cumsum()[:-1] / light.size
    score = dark_cdf - light_cdf
    candidates = np.flatnonzero(np.isclose(score, score.max(), rtol=0, atol=1e-12))
    midpoint = (float(np.median(dark)) + float(np.median(light))) / 2
    return int(candidates[np.argmin(np.abs(candidates-midpoint))])


def paste_threshold(values, nominal, available, solid=None, background=None):
    """Separate the pad core from nearby free background, or use painted samples."""
    inside = nominal.astype('uint8')
    radius = max(2., math.sqrt(nominal.sum() / math.pi))
    if solid is None or not solid.size:
        depth = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
        core = depth >= max(1., min(depth.max() * .5, radius * .2))
        solid = values[core & available]
    if background is None or not background.size:
        distance = cv2.distanceTransform(1-inside, cv2.DIST_L2, 5)
        ring = (distance >= 2) & (distance <= max(5., radius * .6))
        background = values[ring & available]
    if not solid.size or not background.size:
        raise ValueError("Мало видимого припоя или свободного фона вокруг площадки.")
    if np.median(background) - float(np.median(solid)) >= 5:
        threshold = class_threshold(solid, background)
        if (solid <= threshold).mean() - (background <= threshold).mean() >= .38:
            return threshold
    raise ValueError("Припой слабо отделяется от фона.")


def solder_baseline(values, silhouette):
    return float(np.percentile(values[silhouette], 25))


def void_domain(silhouette, nominal):
    inside = silhouette & nominal
    count, labels, stats, _ = cv2.connectedComponentsWithStats(inside.astype('uint8'), connectivity=8)
    if count <= 2:
        return inside
    # Keep the main deposit in each part of the trained ROI. An exclusion can split it in two.
    sections, zones = cv2.connectedComponents(nominal.astype('uint8'), connectivity=8)
    keep = np.zeros(count, bool)
    areas = stats[:,cv2.CC_STAT_AREA]
    for index in range(1, sections):
        members = np.unique(labels[inside & (zones == index)])
        if len(members):
            keep[members[np.argmax(areas[members])]] = True
    return keep[labels]


def enclosed_spots(candidate, interior, minimum):
    _, spots, stats, _ = cv2.connectedComponentsWithStats(candidate.astype('uint8'), connectivity=8)
    areas = stats[:,cv2.CC_STAT_AREA]
    enclosed = areas >= minimum
    enclosed[0] = False
    enclosed[spots[~interior & candidate]] = False
    return enclosed[spots], areas[enclosed]


def closed_edges(smooth, strength, interior=None, *, join=False):
    edges = cv2.Canny(smooth, .4 * strength, strength, L2gradient=True)
    if interior is not None:
        edges[~interior] = 0
    chains = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3),'uint8')) if join else edges
    loops, hierarchy = cv2.findContours(chains, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not loops:
        return edges, []
    # Internal contrast may split a bridged deposit into faces sharing one enclosing boundary.
    return edges, [c for c, (_, _, child, parent) in zip(loops, hierarchy[0]) if parent >= 0 or (join and child >= 0)]


def edge_metal(values, strength, anchors):
    """Fill closed dark contacts. Keep the outside of a bridge visible past the pad guides."""
    smooth = cv2.GaussianBlur(values, (5,5), 1.)
    fine = cv2.GaussianBlur(values, (3,3), .45)
    _, loops = closed_edges(smooth, strength, join=True)
    metal = np.zeros(values.shape, 'uint8')
    kernel = np.ones((3,3), 'uint8')
    bright_ridges = cv2.morphologyEx(fine, cv2.MORPH_TOPHAT, np.ones((5,5), 'uint8'))
    # At a step, Canny can run one pixel to either side. Use the local half-height on that rim.
    low, high = cv2.erode(smooth, kernel), cv2.dilate(smooth, kernel)
    dark_side = smooth.astype('int16') * 2 < low.astype('int16') + high
    h, w = values.shape
    for loop in loops:
        x, y, width, height = cv2.boundingRect(loop)
        if min(width, height) < 3 or not anchors[y:y+height, x:x+width].any():
            continue
        l, t = max(0, x-2), max(0, y-2)
        sl = np.s_[t:min(h, y+height+2), l:min(w, x+width+2)]
        body = np.zeros(smooth[sl].shape, 'uint8')
        cv2.drawContours(body, [loop], -1, 1, cv2.FILLED, offset=(-l,-t))
        core = cv2.erode(body, kernel)
        outer = cv2.dilate(body, kernel)
        inside, outside = body > core, outer > body
        if not inside.any() or not outside.any():
            continue
        layer = smooth[sl]
        if np.median(layer[outside]) - float(np.median(layer[inside])) < max(2., strength * .1):
            continue
        # A blurred group of fine traces can form a loop. Check the dark-to-light
        # step along the measured boundary at native resolution before filling it.
        yy, xx = np.nonzero(inside)
        dx = cv2.Sobel(body, cv2.CV_32F, 1, 0)[yy,xx]
        dy = cv2.Sobel(body, cv2.CV_32F, 0, 1)[yy,xx]
        norm = np.maximum(1., np.maximum(abs(dx), abs(dy)))
        dx, dy = np.rint(dx/norm).astype(int), np.rint(dy/norm).astype(int)
        xx, yy = xx + l, yy + t
        step = (fine[(yy-dy).clip(0,h-1), (xx-dx).clip(0,w-1)].astype('int16')
                - fine[(yy+dy).clip(0,h-1), (xx+dx).clip(0,w-1)])
        contrast = np.median(step)
        if np.mean(step >= max(2., .12*contrast)) < .82:
            continue
        body = core | (outer & dark_side[sl])
        # Closing edge gaps must not seal a narrow, bright channel between separate leads.
        # Enclosed bright spots still belong to the body and are measured by the void rule.
        metal[sl] |= filled_silhouette(body & (bright_ridges[sl] < max(5., .45*contrast)))
    return metal


def fit_paste_edge(windows, preferred, *, compare_threshold=None):
    """Choose one gradient strength across training views, using the guide only to score the measured metal."""
    def score(level, method):
        overlaps = []
        for values, nominal, available in windows:
            metal = edge_metal(values, level, nominal) if method == 'edge' else values <= level
            deposit = anchored_component(metal, nominal)
            if (not deposit.any() or deposit[[0,-1],:].any() or deposit[:,[0,-1]].any()
                    or (deposit & ~available).any()):
                overlaps.append(0.)
            else:
                body = filled_silhouette(deposit)
                overlaps.append((body & nominal).sum() / (body | nominal).sum())
        return float(np.median(overlaps)) if overlaps else 0.

    previous = score(compare_threshold, 'paste') if compare_threshold is not None else 0.
    if previous >= .94:
        return None
    best_level, best = None, 0.
    for level in dict.fromkeys((preferred, 8, 40, 80)):
        match = score(level, 'edge')
        if match > best:
            best_level, best = level, match
        if match >= .94:
            break
    if best < .15 or (compare_threshold is not None and best <= previous + .06):
        return None
    return best_level


def contour_voids(values, domain, interior, strength):
    # Masked smoothing keeps the surrounding board and cut-outs out of the gradient.
    weights = domain.astype('float32')
    _, _, dw, dh = cv2.boundingRect(domain.astype('uint8'))
    def masked_blur(image, kernel, sigma):
        blur = cv2.GaussianBlur(image * weights, kernel, sigma)
        support = cv2.GaussianBlur(weights, kernel, sigma)
        return blur / np.maximum(support, 1e-6)
    size, sigma = ((7,7), 1.6) if min(dw,dh) >= 40 else ((5,5), 1.)
    smooth = masked_blur(values, size, sigma).round().astype('uint8')
    edges, proposals = closed_edges(smooth, strength, interior)
    result = np.zeros(domain.shape, bool)
    if not edges.any():
        return result
    kernel = np.ones((3,3), 'uint8')
    near_edge = cv2.dilate(edges, kernel).astype(bool)
    # A shadow can interrupt a Canny edge. Propose closed curves after removing slow illumination
    # changes, then require measured edges around their perimeter before accepting the filled area.
    detail = smooth - masked_blur(smooth, (0,0), max(3., min(24., min(dw,dh)*.09)))
    for contrast in (max(2., strength*.15), max(4., strength*.4)):
        proposals.extend(contours((detail >= contrast) & domain))
    h, w = domain.shape
    accepted = []
    for loop in proposals:
        x, y, width, height = cv2.boundingRect(loop)
        if min(width, height) < 3:
            continue
        l, t = max(0,x-3), max(0,y-3)
        sl = np.s_[t:min(h,y+height+3), l:min(w,x+width+3)]
        spot = np.zeros(domain[sl].shape, 'uint8')
        cv2.drawContours(spot, [loop], -1, 1, 1, offset=(-l,-t))
        support = near_edge[sl][spot != 0].mean()
        if support < .85:
            continue
        cv2.drawContours(spot, [loop], -1, 1, cv2.FILLED, offset=(-l,-t))
        inside = spot.astype(bool)
        if np.any(inside & ~interior[sl]):
            continue
        core = cv2.erode(spot, kernel).astype(bool)
        inner = core & ~cv2.erode(spot, kernel, iterations=3).astype(bool)
        outer = cv2.dilate(spot, kernel, iterations=2).astype(bool) & ~inside & domain[sl]
        if not inner.any() or not outer.any():
            continue
        layer = smooth[sl]
        if float(np.median(layer[inner])) - float(np.median(layer[outer])) >= max(1.5, strength * .2):
            accepted.append((support, sl, inside))
    for _, sl, inside in sorted(accepted, key=lambda item: -item[0]):
        if result[sl][inside].mean() < .4:
            result[sl] |= inside
    return result


def detect_voids(values, domain, rule):
    minimum = rule.get('min_void_pixels', 1)
    interior = cv2.erode(domain.astype('uint8'), np.ones((3,3),'uint8'), iterations=rule.get('void_margin',1),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if not interior.any():
        return np.zeros_like(domain), None, None
    if rule.get('void_method') == 'contour':
        candidate = contour_voids(values, domain, interior, rule.get('void_edge', DEFAULT_RULE['void_edge']))
        mask, areas = enclosed_spots(candidate, interior, minimum)
        return mask, None, areas
    level = rule['void_threshold']
    if 'void_contrast' in rule:
        level = solder_baseline(values, domain) + rule['void_contrast']
    candidate = (values >= level) & domain
    if rule.get('void_high', 255) < 255:
        # Remove open bright areas before applying the ceiling, so a bright rim cannot isolate background.
        candidate, _ = enclosed_spots(candidate, interior, 1)
        candidate &= values <= rule['void_high']
    mask, areas = enclosed_spots(candidate, interior, minimum)
    return mask, level, areas


class Segmentation:
    def __init__(self, layout, threshold, pins=None, *, method='paste'):
        self.layout = layout
        values, seeds = layout.values, layout.seeds
        if method == 'edge':
            dark = edge_metal(values, threshold, seeds)
            dark[layout.ignore] = 0
        else:
            dark = ((values <= threshold) & ~layout.ignore).astype('uint8')
        _, self.labels, bounds, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        # Label the whole image so even a bridge going outside the pad and back is retained.
        # Only deposits touching a requested pad need measurements at this threshold.
        needed = set()
        if pins is None:
            pins = layout.pads
        for pin in pins:
            pad = layout.pads.get(pin)
            if pad is not None:
                l, t, r, b = pad.bounds
                needed.update(np.unique(self.labels[t:b,l:r][seeds[t:b,l:r] == pad.index]).tolist())
        needed.discard(0)
        n_pads = len(layout.by_index)
        self.hits = defaultdict(list)
        self.members = {}
        self.assigned = np.zeros_like(self.labels)
        h, w = values.shape
        self.left, self.top = np.full(n_pads, w), np.full(n_pads, h)
        self.right, self.bottom = np.zeros(n_pads, int), np.zeros(n_pads, int)
        for label in sorted(needed):
            left, top, width, height, _ = bounds[label]
            roi = np.s_[top:top+height, left:left+width]
            deposit = self.labels[roi] == label
            anchors = deposit & (seeds[roi] != 0)
            pads, counts = np.unique(seeds[roi][anchors], return_counts=True)
            members = []
            for pad, count in zip(pads.tolist(), counts.tolist()):
                fraction = 100*count/layout.by_index[pad].count
                self.hits[pad].append((label, fraction))
                members.append((fraction, pad))
            self.members[label] = sorted(members, reverse=True)
            if len(pads) == 1:
                pad = pads[0]
                self.assigned[roi][deposit] = pad
                self.left[pad] = min(self.left[pad], left)
                self.top[pad] = min(self.top[pad], top)
                self.right[pad] = max(self.right[pad], left+width)
                self.bottom[pad] = max(self.bottom[pad], top+height)
                continue
            _, nearest = cv2.distanceTransformWithLabels((~anchors).astype('uint8'), cv2.DIST_L2, 5,
                                                         labelType=cv2.DIST_LABEL_PIXEL)
            lookup = np.zeros(int(nearest.max())+1, np.int32)
            lookup[nearest[anchors]] = seeds[roi][anchors]
            ids = lookup[nearest[deposit]]
            self.assigned[roi][deposit] = ids
            yy, xx = np.nonzero(deposit)
            np.minimum.at(self.left, ids, xx+left)
            np.minimum.at(self.top, ids, yy+top)
            np.maximum.at(self.right, ids, xx+left+1)
            np.maximum.at(self.bottom, ids, yy+top+1)

    def deposit_slice(self, pad):
        i = pad.index
        l,t,r,b = pad.bounds
        x,y = min(l,int(self.left[i])), min(t,int(self.top[i]))
        end_x,end_y = max(r,int(self.right[i])), max(b,int(self.bottom[i]))
        return np.s_[y:end_y,x:end_x]

    def reference_outline(self, pad, image_to_board):
        sl = self.deposit_slice(pad)
        seeds = self.layout.seeds[sl]
        deposit = anchored_component(self.assigned[sl] == pad.index, seeds == pad.index)
        if np.count_nonzero(deposit) < 9:
            raise ValueError("На площадке Gerber недостаточно связного припоя.")
        h, w = self.layout.values.shape
        y, x = sl[0].start, sl[1].start
        if ((x == 0 and deposit[:, 0].any()) or (sl[1].stop == w and deposit[:, -1].any())
                or (y == 0 and deposit[0].any()) or (sl[0].stop == h and deposit[-1].any())):
            raise ValueError("Паста касается края снимка.")
        body = filled_silhouette(deposit) & ~self.layout.ignore[sl] & ((seeds == 0) | (seeds == pad.index))
        matrix = compose(image_to_board, (1, 0, 0, 1, x, y))
        return mapping(affine_transform(mask_polygon(body), matrix))

    def masks(self, pad, sl=None):
        i = pad.index
        l,t,r,b = pad.bounds
        sl = self.deposit_slice(pad) if sl is None else sl
        y,x,end_y,end_x = sl[0].start,sl[1].start,sl[0].stop,sl[1].stop
        selected = self.assigned[sl] == i
        allowed = ~self.layout.ignore[sl]
        for hole in pad.geom.interiors:
            allowed &= ~raster(Polygon(hole), (x,y,end_x,end_y))
        silhouette = filled_silhouette(selected) & allowed
        nominal = np.zeros_like(silhouette)
        nominal[t-y:b-y,l-x:r-x] = pad.mask
        return sl, selected & allowed, silhouette, nominal

    def inspect(self, pin, rule, variants=(), reference_name='Эталон', *, capture_outline=False, geometries=None):
        data = {k: None for k in METRICS}
        data.update(reasons=[], connected=[], observed=[], cavities=[])
        pad = self.layout.pads.get(pin)
        if pad is None or pad.issue:
            return data, pad.issue if pad else SKIPPED
        i = pad.index
        if i in self.layout.collisions:
            return data, 'Пересечение площадок'
        hits = self.hits[i]
        if not hits:
            data.update(fill=0., overlap=0., bridge=0., reasons=['Контакт не найден'])
            return data, 'Отклонение'
        sl = self.deposit_slice(pad)
        alternatives = []
        if variants:
            bank = geometries if geometries is not None else ContourBank([shape(p) for _, p in variants])
            alternatives = list(bank.masks(self.layout.matrix, self.layout.ignore))
            for _, l, t, mask, _ in alternatives:
                h,w = mask.shape
                sl = np.s_[min(t,sl[0].start):max(t+h,sl[0].stop), min(l,sl[1].start):max(l+w,sl[1].stop)]
        sl, selected, silhouette, nominal = self.masks(pad, sl)
        if capture_outline:
            selected = anchored_component(selected, nominal)
            silhouette &= filled_silhouette(selected)
            labels = set(np.unique(self.labels[sl][selected]))
            hits = [(label, fraction) for label, fraction in hits if label in labels]
        partners = {}
        for label, fraction in hits:
            for other_fraction, other in self.members[label][:9]:
                if other != i:
                    partners[other] = max(partners.get(other, 0), min(fraction, other_fraction))
        data['bridge'] = max(partners.values(), default=0.)
        data['connected'] = [self.layout.by_index[j].name for j in sorted(partners, key=partners.get, reverse=True)[:8]]
        y, x = sl[0].start, sl[1].start
        end_y, end_x = sl[0].stop, sl[1].stop
        outer_area = np.count_nonzero(silhouette)
        if not outer_area:
            data['reasons'].append('Контакт не выделен')
            return data, 'Отклонение'

        # The nominal pad remains the physical reference for fill, shift and void inspection.
        domain = void_domain(silhouette, nominal)
        def overlap(mask):
            return 100.*np.count_nonzero(mask & silhouette)/np.count_nonzero(mask | silhouette)
        data['overlap'] = overlap(nominal)
        if variants:
            data.update(example_name=reference_name, example_count=1+len(alternatives), example_total=1+len(variants))
        for index, l, t, mask, area in alternatives:
            h, w = mask.shape
            intersection = np.count_nonzero(mask & silhouette[t-y:t-y+h, l-x:l-x+w])
            score = 100.*intersection / (outer_area + area - intersection)
            if score > data['overlap']:
                name, polygon = variants[index]
                data.update(overlap=score, example_name=name, example_outline=polygon)
        voids, data['void_level'], areas = detect_voids(self.layout.values[sl], domain, rule)
        void_area = int(domain.sum())
        if areas is not None:
            data['void_count'] = len(areas)
            data['void'] = 100.*int(areas.sum())/void_area
            data['max_void'] = 100.*int(areas.max(initial=0))/void_area
        data['fill'] = 100.*np.count_nonzero(selected & ~voids)/pad.count
        my, mx = np.nonzero(silhouette)
        ny, nx = np.nonzero(nominal)
        delta = np.array((mx.mean()-nx.mean(), my.mean()-ny.mean()))
        corners = np.array(pad.geom.minimum_rotated_rectangle.exterior.coords)[:3]
        axes = np.diff(corners, axis=0)
        data['shift'] = float(100*np.linalg.norm((axes @ delta)/np.sum(axes*axes, axis=1)))
        measured_contours = contours(silhouette)
        if rule['bga']:
            perimeter = sum(cv2.arcLength(c, True) for c in measured_contours)
            area = sum(cv2.contourArea(c) for c in measured_contours)
            data['roundness'] = min(100., 400*math.pi*area/perimeter**2) if perimeter else 0.
        data['observed'] = paths(measured_contours, x, y)
        data['cavities'] = paths(contours(voids), x, y)
        for metric, bad in (('overlap', data['overlap'] < rule['overlap_min']),
                            ('void', areas is not None and data['void'] > rule['void_max']),
                            ('max_void', areas is not None and rule.get('single_void_max') is not None and data['max_void'] > rule['single_void_max']),
                            ('fill', not rule['fill_min'] <= data['fill'] <= rule['fill_max']),
                            ('shift', data['shift'] > rule['shift_max']),
                            ('bridge', data['bridge'] > rule['bridge_max']),
                            ('roundness', rule['bga'] and data['roundness'] < rule['round_min'])):
            if bad:
                data['reasons'].append(TITLES[metric])
        h, w = self.layout.values.shape
        clipped = ((x == 0 and selected[:,0].any()) or (y == 0 and selected[0].any())
                   or (end_x == w and selected[:,-1].any()) or (end_y == h and selected[-1].any()))
        if clipped:
            data['reasons'].append('Контур касается края снимка')
            return data, 'Досмотр'
        if capture_outline:
            try:
                if np.count_nonzero(selected) < 9:
                    raise ValueError("В зоне нет связного участка припоя размером хотя бы 9 пикселей.")
                contour = mask_polygon(silhouette)
            except ValueError as error:
                data['reasons'].append(str(error))
            else:
                to_board = compose(inverse(self.layout.matrix), (1, 0, 0, 1, x, y))
                data['reference_outline'] = mapping(affine_transform(contour, to_board))
        if areas is None:
            status = 'Отклонение' if data['reasons'] else 'Досмотр'
            data['reasons'].append('После отступа нет области для поиска пустот')
            return data, status
        return data, 'Отклонение' if data['reasons'] else 'В допуске'
