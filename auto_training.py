# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Подбор порога заполнения и проверка воспроизводимости ROI на годных платах."""

import math

import cv2
import numpy as np
from shapely.affinity import affine_transform

from contacts import crop_bounds, detect_voids, edge_metal, filled_silhouette, paste_setting, raster, solder_baseline, void_domain
from imaging import capture_detail
from inspection import compare_roi


def calibration_views(reference, matrix, shots):
    # Fit one acquisition profile at a time. All enrolled images remain available as examples.
    detail = capture_detail(reference)
    views = [(reference, matrix)]
    compatible = []
    for _, _, _, photo, _, pose, _ in shots:
        difference = abs(math.log((capture_detail(photo) + 4.) / (detail + 4.)))
        if difference <= math.log(1.55):
            compatible.append((difference, photo, pose))
    compatible.sort(key=lambda item: item[0])
    for i in np.linspace(0, len(compatible)-1, min(7, len(compatible)), dtype=int):
        _, photo, pose = compatible[i]
        views.append((photo, pose))
    return views


class PasteWindow:
    """Threshold trials use the native pixels and keep neighbouring pads as bridge witnesses."""

    def __init__(self, layout, pad, rule):
        (x, y), self.values, self.nominal, available = layout.pad_window(pad)
        h, w = self.values.shape
        self.ignore = layout.ignore[y:y+h, x:x+w]
        seeds = layout.seeds[y:y+h, x:x+w]
        self.neighbours = (seeds > 0) & (seeds != pad.index)
        self.count = pad.count
        self.rule = rule
        core = cv2.erode(self.nominal.astype('uint8'), np.ones((3,3),'uint8')).astype(bool)
        ring = available & ~self.nominal
        self.low = float(np.percentile(self.values[core if core.any() else self.nominal], 25))
        self.background = float(np.percentile(self.values[ring], 65)) if ring.any() else self.low
        self.cache = {}

    def deposit(self, threshold):
        if self.rule.get('pad_method') == 'edge':
            dark = edge_metal(self.values, threshold, self.nominal)
            dark[self.ignore] = 0
        else:
            dark = ((self.values <= threshold) & ~self.ignore).astype('uint8')
        count, labels = cv2.connectedComponents(dark, connectivity=8)
        hits = np.bincount(labels[self.nominal], minlength=count) > 0
        hits[0] = False
        metal = hits[labels]
        joined = (metal[0].any() or metal[-1].any() or metal[:,0].any() or metal[:,-1].any()
                  or (metal & self.neighbours).any())
        return metal, joined

    def has_long_projection(self, threshold):
        metal, _ = self.deposit(threshold)
        if not metal.any() or (metal & self.neighbours).any():
            return False
        y, x = np.nonzero(filled_silhouette(metal))
        radius_sq = ((x-x.mean())**2 + (y-y.mean())**2).max()
        # A round body can be bigger than its Gerber opening. Compare with its own area.
        return math.pi*radius_sq > 1.6**2 * x.size

    def target_threshold(self, target):
        if self.background - self.low < 9:
            return None
        lo, hi = int(self.low), int(self.background - max(4., .06*(self.background-self.low)))
        while lo < hi:
            middle = (lo + hi)//2
            mask, joined = self.deposit(middle)
            if joined or 100 * mask.sum() >= target * self.count:
                hi = middle
            else:
                lo = middle + 1
        return lo

    def measure(self, threshold):
        if threshold not in self.cache:
            metal, joined = self.deposit(threshold)
            silhouette = filled_silhouette(metal)
            domain = void_domain(silhouette, self.nominal)
            if joined or domain.sum() < 9:
                value = None
            else:
                voids, _, areas = detect_voids(self.values, domain, self.rule)
                overlap = 100.*(silhouette & self.nominal).sum() / (silhouette | self.nominal).sum()
                within_void = (areas is not None and 100.*areas.sum() <= self.rule['void_max'] * domain.sum()
                               and (self.rule.get('single_void_max') is None or
                                    100.*areas.max(initial=0) <= self.rule['single_void_max'] * domain.sum()))
                value = (100.*(metal & ~voids).sum() / self.count
                         if within_void and overlap >= min(70., self.rule['overlap_min']) else None)
            self.cache[threshold] = value
        return self.cache[threshold]


def paste_windows(layouts, pin, rule):
    windows = []
    for layout in layouts:
        pad = layout.pads.get(pin)
        if pad is not None and not pad.issue and pad.index not in layout.collisions and not pad.geom.interiors:
            windows.append(PasteWindow(layout, pad, rule))
    return windows


def learn_solder_contrast(layouts, pin, rule):
    """Learn normal interior greys on different boards; a single bright cavity cannot set the level."""
    levels = []
    for window in paste_windows(layouts, pin, rule):
        metal, joined = window.deposit(paste_setting(rule)[0])
        if joined or not metal.any():
            continue
        domain = void_domain(filled_silhouette(metal), window.nominal)
        core = cv2.erode(domain.astype('uint8'), np.ones((3,3),'uint8'), iterations=rule['void_margin'],
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if core.sum() < 9:
            continue
        values = window.values[core].astype(float)
        base = solder_baseline(window.values, domain)
        middle = np.median(values)
        spread = 1.4826 * np.median(np.abs(values-middle))
        ceiling = min(np.percentile(values, 90)+4, middle+max(8., 3*spread), window.background-5)
        levels.append(max(5., ceiling-base))
    if len(levels) >= max(2, len(layouts)//2+1):
        rule['void_contrast'] = float(np.median(levels))


def calibrate_paste(layouts, pin, rule, *, only_long_projection=False):
    """Pick an absolute grey threshold that centres measured fill within the configured limits."""
    windows = paste_windows(layouts, pin, rule)
    if not windows:
        return rule['threshold']
    lower, upper = rule['fill_min'], rule['fill_max']
    target = (lower+upper)/2
    previous = rule['threshold']
    if only_long_projection and sum(w.has_long_projection(previous) for w in windows) < 2:
        return previous
    margin = .16 * (upper-lower)
    initial = [w.measure(previous) for w in windows]
    if len(windows) >= 2 and all(v is not None and lower+margin <= v <= upper-margin for v in initial):
        return previous
    desired = [level for window in windows if (level := window.target_threshold(target)) is not None]
    if len(desired) < (len(windows)+1)//2:
        return previous
    levels = {previous}
    for percentile in (20, 50, 80):
        value = int(round(np.percentile(desired, percentile)))
        levels.update((value, (value+previous)//2))
    # Never select a background-level threshold just to fill an empty pad.
    ceiling = int(np.median([w.background-max(4., .06*(w.background-w.low)) for w in windows]))
    def score(level):
        fill = [w.measure(level) for w in windows]
        valid = [v for v in fill if v is not None]
        passed = sum(lower <= v <= upper for v in valid)
        distance = float(np.percentile([abs(v-target) for v in valid], 85)) if valid else math.inf
        return passed, len(valid), -distance
    original = score(previous)
    scores = {t:score(t) for t in levels if t == previous or t <= ceiling}
    best = max(scores, key=lambda t: (*scores[t], -abs(t-previous), -t))
    trial = scores[best]
    # A single threshold must describe actual, isolated deposits on a majority of good shots.
    if trial[0] <= len(windows)//2 or (trial[:2] == original[:2] and trial[2] < original[2]+2):
        return previous
    return best


def calibrated_roi(views, geometry, rule):
    """Fit the grey tolerance of a new ROI using a different board for every nearest match."""
    if len(views) < 2 or geometry.is_empty:
        return None
    visible_contrasts = []
    for image, matrix in views:
        polygon = affine_transform(geometry, matrix)
        x, y, r, b = crop_bounds(polygon, *image.size)
        if r <= x or b <= y:
            return None
        mask = raster(polygon, (x,y,r,b))
        if mask.sum() < 9:
            return None
        tile = np.asarray(image)[y:b,x:r]
        detail = cv2.GaussianBlur(tile, (3,3), .8)[mask]
        visible_contrasts.append(np.percentile(np.abs(detail.astype(float)-np.median(detail)), rule['roi_min']))
    start = rule['roi_delta']
    # The normal texture must still be distinguishable from a uniform projection at this tolerance.
    for delta in dict.fromkeys([start, *range(start+4, 41, 4)]):
        if min(visible_contrasts) <= max(8, delta):
            break
        candidate = dict(rule, pad_method='roi', roi_delta=delta)
        for i, (sample, matrix) in enumerate(views):
            if not any(compare_roi(np.asarray(other), np.asarray(sample), geometry, pose, matrix, candidate)[1]
                       == 'В допуске' for j, (other, pose) in enumerate(views) if i != j):
                break
        else:
            return candidate
    return None
