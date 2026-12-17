# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Регистрация двух проекций и общая для кадра коррекция экспозиции."""

import math

import cv2
import numpy as np
from PIL import Image

from cad import polygons


NEUTRAL = dict(brightness=0., contrast=1., gamma=1., denoise=False)
TONE_LIMITS = {'brightness': (-150, 150), 'contrast': (.25, 4.), 'gamma': (.4, 2.5)}
REGISTRATION_SIZE = 1100


def checked_tone(settings=None):
    tone = {**NEUTRAL, **(settings or {})}
    if tone.keys() != NEUTRAL.keys() or type(tone['denoise']) is not bool:
        raise ValueError("Некорректные настройки снимка.")
    for key, (low, high) in TONE_LIMITS.items():
        value = float(tone[key])
        if not low <= value <= high:
            raise ValueError("Параметр яркости, контраста или гаммы вне диапазона.")
        tone[key] = value
    return tone


def adjust_photo(image, settings):
    tone = checked_tone(settings)
    if tone == NEUTRAL:
        return image
    levels = 255 * (np.arange(256) / 255) ** (1 / tone['gamma'])
    lut = np.clip((levels - 128) * tone['contrast'] + 128 + tone['brightness'], 0, 255).round().astype('uint8')
    values = np.asarray(image)
    if tone['denoise']:
        values = cv2.medianBlur(values, 3)
    return Image.fromarray(lut[values])


def capture_detail(image):
    """Strength of fine edges in the exposed part of an X-ray, in grey levels."""
    values = np.asarray(image)
    edges = cv2.absdiff(values, cv2.GaussianBlur(values, (0,0), 1.25))
    visible = (values >= 32) & (values < 248)
    return float(np.percentile(edges[visible] if visible.sum() >= 64 else edges, 90))


def automatic_exposure(reference, sample, registration, excluded=()):
    step = max(1, max(reference.size)//200)
    yy, xx = np.mgrid[0:reference.height:step, 0:reference.width:step].astype('float32')
    a,b,d,e,x,y = registration
    mx, my = a*(xx+.5)+b*(yy+.5)+x-.5, d*(xx+.5)+e*(yy+.5)+y-.5
    paired = cv2.remap(np.asarray(sample), mx.astype('float32'), my.astype('float32'), cv2.INTER_LINEAR)
    base = np.asarray(reference)[::step, ::step]
    valid = (base > 4) & (base < 250) & (paired > 4) & (paired < 250)
    if valid.sum() >= 80:
        levels = (20, 50, 80)
        difference = np.percentile(paired[valid], levels) - np.percentile(base[valid], levels)
        if np.max(np.abs(difference)) <= 8:
            return NEUTRAL.copy()
    return match_exposure(reference, sample, registration, excluded)


def registration_quality(first, second, warp):
    """Check the proposed pose against actual edges throughout the common field."""
    h, w = first.shape
    aligned = cv2.warpAffine(second, warp, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=-1000)
    valid = cv2.erode((aligned >= 0).astype('uint8'), np.ones((9, 9), 'uint8'),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if valid.sum() < max(100, .35 * min(first.size, second.size / (warp[0,0]**2 + warp[1,0]**2))):
        return 0.
    detail1 = first - cv2.GaussianBlur(first, (0, 0), 4)
    sigma = 4 * math.hypot(warp[0,0],warp[1,0])
    detail2 = cv2.warpAffine(second - cv2.GaussianBlur(second,(0,0),sigma), warp, (w,h),
                             flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    for signal in (detail1, detail2):
        edges = (valid & (np.abs(signal) > 3)).view('uint8')
        _, _, span_x, span_y = cv2.boundingRect(edges)
        if cv2.countNonZero(edges) < 48 or span_x-1 < .18*w or span_y-1 < .18*h:
            return 0.
    def correlation(a, b):
        x, y = a[valid], b[valid]
        x, y = x - x.mean(), y - y.mean()
        return float(np.mean(x*y) / max(.001, np.sqrt(np.mean(x*x)*np.mean(y*y))))
    return min(correlation(first, aligned), correlation(detail1, detail2))


def distinctive_translation(first, second, dx, dy, *, distributed=False):
    """Check for unique local matches. An outline-only score needs support across the field."""
    h,w = first.shape
    radius = min(32, min(h,w)//8)
    if radius < 5:
        return False
    confirmed = []
    for fy in (.22,.5,.78):
        for fx in (.22,.5,.78):
            x,y = round(w*fx)-radius, round(h*fy)-radius
            tx,ty = round(x+dx), round(y+dy)
            l,t = max(0,tx-2*radius), max(0,ty-2*radius)
            if tx < l or ty < t or tx+2*radius > w or ty+2*radius > h:
                continue
            tile = first[y:y+2*radius,x:x+2*radius]
            area = second[t:min(h,ty+4*radius), l:min(w,tx+4*radius)]
            if tile.std() < 4 or (distributed and area.min() < 0):
                continue
            scores = cv2.matchTemplate(area,tile,cv2.TM_CCOEFF_NORMED)
            px,py = tx-l, ty-t
            nearby = np.s_[max(0,py-2):py+3,max(0,px-2):px+3]
            peak = scores[nearby].max()
            scores[max(0,py-4):py+5,max(0,px-4):px+5] = -1
            if peak > .78 and peak > scores.max()+.045:
                confirmed.append((x, y))
                if not distributed and len(confirmed) >= 2:
                    return True
                if distributed and len(confirmed) >= 3 and cv2.contourArea(
                        cv2.convexHull(np.int32(confirmed))) >= .03*w*h:
                    return True
    return False


def auto_register(reference, sample, *, reference_features=None):
    """Return reference → sample in edge coordinates (pixel centres are at .5)."""
    longest = max(*reference.size, *sample.size)
    scale = min(1., REGISTRATION_SIZE / longest)
    if min(*reference.size, *sample.size)*scale < 20:
        raise ValueError("Для автосовмещения кадр слишком мал.")
    coarse = 512 / longest
    use_coarse = longest >= 1024 and min(*reference.size, *sample.size)*coarse >= 20
    result = _register_at_scale(reference, sample, scale, .62, reference_features, outlines=not use_coarse)
    if result is None and use_coarse:
        result = _register_at_scale(reference, sample, coarse, .78, reference_features, outlines=True)
    if result is None:
        raise ValueError("Общих деталей недостаточно для надёжного совмещения. Совместите по точкам.")
    return result


def registration_pixels(photo, scale):
    values = np.asarray(photo)
    return cv2.resize(values, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else values


def sift_features(pixels):
    return cv2.SIFT_create(nfeatures=1700, contrastThreshold=.018).detectAndCompute(pixels, None)


def prepare_registration(reference):
    scale = min(1., REGISTRATION_SIZE/max(reference.size))
    if min(reference.size)*scale < 20:
        return {}
    return {scale: sift_features(registration_pixels(reference, scale))}


def _register_at_scale(reference, sample, scale, min_quality, reference_features=None, *, outlines=False):
    first, second = (registration_pixels(photo, scale) for photo in (reference, sample))
    smooth = [cv2.GaussianBlur(im.astype('float32'), (3,3), .7) for im in (first, second)]
    candidates = []
    if reference_features is None:
        keys1, desc1 = sift_features(first)
    else:
        if scale not in reference_features:
            reference_features[scale] = sift_features(first)
        keys1, desc1 = reference_features[scale]
    keys2, desc2 = sift_features(second)
    if desc1 is not None and desc2 is not None and min(len(desc1), len(desc2)) >= 8:
        matcher = cv2.BFMatcher()
        pairs = matcher.knnMatch(desc1, desc2, k=2)
        reverse = matcher.match(desc2, desc1)
        good = [a for a,b in pairs if a.distance < .75*b.distance and reverse[a.trainIdx].trainIdx == a.queryIdx]
        if len(good) >= 8:
            src = np.float32([keys1[m.queryIdx].pt for m in good])
            dst = np.float32([keys2[m.trainIdx].pt for m in good])
            warp, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.2)
            if warp is not None:
                keep = inliers.ravel().astype(bool)
                spread = np.ptp(src[keep], axis=0) if keep.any() else (0, 0)
                zoom = math.hypot(warp[0,0], warp[1,0])
                if (keep.sum() >= max(8, .32*len(good)) and .4 <= zoom <= 2.5
                        and spread[0] > .18*first.shape[1] and spread[1] > .18*first.shape[0]):
                    candidates.append(warp)
    if first.shape == second.shape and min(im.std() for im in smooth) > 3:
        # A translation can be recovered even on frames with few distinctive keypoints.
        window = cv2.createHanningWindow(first.shape[::-1], cv2.CV_32F)
        a, b = [im - im.mean() for im in smooth]
        (dx, dy), response = cv2.phaseCorrelate(a, b, window)
        if response >= .20 and math.isfinite(dx+dy) and distinctive_translation(*smooth, dx, dy):
            candidates.append(np.array([[1.,0.,dx], [0.,1.,dy]]))
    ranked = sorted(((registration_quality(*smooth, w), w) for w in candidates),
                    key=lambda item: item[0], reverse=True)
    check_tiles = outlines and bool(ranked) and ranked[0][0] < min_quality
    if check_tiles:
        # Different boards have different solder voids. Score the larger outlines while
        # keeping the pose fitted at the finer scale for the actual pad measurements.
        coarse = [cv2.pyrDown(im) for im in smooth]
        def outline_score(warp):
            reduced = warp.copy()
            reduced[:, 2] *= .5  # pyrDown samples pixel centres at even indices.
            return registration_quality(*coarse, reduced)
        ranked = sorted(((outline_score(w), w) for _, w in ranked),
                        key=lambda item: item[0], reverse=True)
        min_quality = .82
    if ranked and ranked[0][0] >= min_quality:
        score, warp = ranked[0]
        if len(ranked) > 1 and ranked[1][0] >= score - .035:
            h, w = first.shape
            corners = np.array([[0,0,1], [w,0,1], [0,h,1], [w,h,1]])
            if np.max(np.linalg.norm(corners @ (ranked[1][1]-warp).T, axis=1)) > 4:
                raise ValueError("На снимке несколько похожих положений. Совместите по точкам.")
        if check_tiles:
            aligned = cv2.warpAffine(smooth[1], warp, first.shape[::-1],
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderValue=-1000)
            if not distinctive_translation(smooth[0], aligned, 0, 0, distributed=True):
                return None
        (a,b,x), (d,e,y) = warp
        return (a,b,d,e,(x+.5*(1-a-b))/scale,(y+.5*(1-d-e))/scale), score
    return None


def match_exposure(reference, sample, registration, excluded=()):
    """Fit a single tone curve on corresponding, unsaturated pixels outside inspection pads."""
    w, h = reference.size
    step = max(1, math.ceil(max(w,h)/450))
    yy, xx = np.mgrid[step//2:h:step, step//2:w:step].astype('float32')
    a,b,d,e,dx,dy = registration
    mx, my = a*(xx+.5)+b*(yy+.5)+dx-.5, d*(xx+.5)+e*(yy+.5)+dy-.5
    paired = cv2.remap(np.asarray(sample), mx.astype('float32'), my.astype('float32'), cv2.INTER_LINEAR)
    ref = np.asarray(reference)[step//2::step, step//2::step]
    valid = (mx >= 1) & (my >= 1) & (mx < sample.width-2) & (my < sample.height-2)
    excluded_mask = np.zeros(ref.shape, 'uint8')
    for geom in excluded:
        for p in polygons(geom):
            ring = np.rint((np.asarray(p.exterior.coords) - (.5 + step//2))/step).astype('int32')
            cv2.fillPoly(excluded_mask, [ring], 1)
    valid &= ~cv2.dilate(excluded_mask, np.ones((3,3),'uint8')).astype(bool)
    valid &= (ref > 2) & (ref < 253) & (paired > 2) & (paired < 253)
    x, y = paired[valid], ref[valid]
    if x.size < 80:
        raise ValueError("Мало общих участков вне площадок с измеримой яркостью.")
    # Bin paired intensities rather than matching two unrelated image histograms.
    # Per-bin medians resist local defects and neighbouring layers moving in projection.
    bucket = x // 8
    centers, targets, weights = [], [], []
    for i, count in enumerate(np.bincount(bucket, minlength=32)):
        if count >= max(5, x.size*.0007):
            members = bucket == i
            centers.append(float(np.median(x[members])))
            targets.append(float(np.median(y[members])))
            weights.append(math.sqrt(count))
    v, desired, weights = map(np.asarray, (centers, targets, weights))
    if len(v) < 2 or np.ptp(v) < 22 or np.ptp(desired) < 18:
        raise ValueError("Вне площадок мало различных полутонов для подбора экспозиции.")
    gammas = [1.] if len(v) < 6 or np.ptp(v) < 70 else np.unique(np.r_[1., np.arange(.4, 2.501, .025)])
    best = None
    for gamma in gammas:
        z = 255*(v/255)**(1/gamma)-128
        design = np.column_stack((z, np.ones_like(z)))
        weight = weights.copy()
        for _ in range(3):
            gain, offset = np.linalg.lstsq(design*weight[:,None]**.5, (desired-128)*weight**.5, rcond=None)[0]
            error = np.abs(z*gain + offset + 128 - desired)
            weight = weights / np.maximum(1, error/3)
        if not (.25 <= gain <= 4 and -150 <= offset <= 150):
            continue
        loss = np.average(np.minimum(error, 16), weights=weights) + .65*abs(math.log(gamma))
        if best is None or loss < best[0]:
            best = loss, dict(brightness=round(float(offset),2), contrast=round(float(gain),4),
                              gamma=round(float(gamma),3), denoise=False)
    if best is None or best[0] > 10:
        raise ValueError("Одна кривая яркости слабо описывает эти кадры. Проверьте совмещение и экспозицию.")
    return best[1]
