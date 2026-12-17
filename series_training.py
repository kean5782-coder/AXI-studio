# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Обучающие снимки и независимая проверка вариантов одной позиции."""

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import numpy as np
from shapely.affinity import affine_transform
from shapely.geometry import shape
from auto_training import calibrate_paste, calibrated_roi, calibration_views, learn_solder_contrast
from cad import compose, inverse, photo_interior, xy
from contacts import (ContactImage, Segmentation, TITLES, contact_rule, contour_basis, crop_bounds, fit_paste_edge,
                      paste_setting, training_rule)
from imaging import adjust_photo, auto_register, automatic_exposure, capture_detail, match_exposure
from inspection import (compare_roi, encode_image, exposure_exclusions, guide_threshold, inspect_frame, load_image,
                        reference_image)
from review_series import DEFAULT_SUCCESS, CheckedPhoto, PadSeries, read_series_image, required_passes, success_threshold
from training import exclusions, forget_examples, numbered_pins, owners, pad_geometry

_DEFAULT_EXPOSURE = object()


def progress_span(observe, start, end):
    if observe is None:
        return None
    def update(fraction, *preview):
        observe(start + fraction * (end-start), *preview)
    return update


def photo_id(image):
    digest = hashlib.sha256(np.asarray(image.size, dtype='<u4').tobytes())
    digest.update(image.tobytes())
    return digest.hexdigest()


def photo_name(path):
    path = Path(path)
    return f'{path.parent.name} / {path.name}' if path.parent.name else path.name


@dataclass
class SeriesResult:
    frame: dict
    added: int = 0
    removed: int = 0
    updated: int = 0
    review: dict = field(default_factory=dict)
    profiles: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    photos: list = field(default_factory=list)
    sessions: dict = field(default_factory=dict)


@dataclass
class AutoRun:
    index: int
    ref: str
    min_success: float
    generated: list
    remaining: list
    training: tuple
    reserved: frozenset
    source_ids: dict
    report: SeriesResult
    seed: SeriesResult | None = None
    training_files: dict = field(default_factory=dict, repr=False)

    def needed_paths(self):
        return sorted(set(self.training).union(*(task['checks'] for task in self.remaining)))


def capture_name(frame):
    name = frame['name']
    if name.endswith(')') and ' (' in name:
        name = name.rsplit(' (', 1)[0]
    return frame.get('auto_capture', {}).get('source') or Path(name).name


def related_profiles(frames, index, ref=None, *, enrolled_only=False):
    current = frames[index]
    field = photo_interior(current['size'], current['matrix'])
    indices = [index]
    for i, other in enumerate(frames):
        if i == index or capture_name(other) != capture_name(current) or other['levels'] != current['levels']:
            continue
        if enrolled_only and ('auto_capture' not in other or 'auto_capture' not in current):
            continue
        if set(other['targets']) != set(current['targets']) or (ref and ref not in other['targets']):
            continue
        other_field = photo_interior(other['size'], other['matrix'])
        if field.intersection(other_field).area >= .75 * max(field.area, other_field.area):
            indices.append(i)
    return indices


def profile_distance(first, second):
    return abs(math.log((first+4.) / (second+4.)))


def selected_training(original, trial, pins):
    """Keep the rule, nominal outline and every example of each selected pad together."""
    if not pins:
        return original

    def select(old, new):
        return {k:v for k,v in old.items() if k not in pins} | {k:v for k,v in new.items() if k in pins}

    old_examples = {e['id']:e for e in original.get('examples', ())}
    new_examples = {e['id']:e for e in trial.get('examples', ())}
    examples = []
    for key in old_examples | new_examples:
        old, new = old_examples.get(key, {}), new_examples.get(key, {})
        contours = select(old.get('contours', {}), new.get('contours', {}))
        roi = [pin for pin in old.get('roi', ()) if pin not in pins]
        roi.extend(pin for pin in new.get('roi', ()) if pin in pins)
        if roi or contours:
            example = dict(new | old, roi=roi, contours=contours)
            if not roi and not ('image' in old and not old['roi']):
                example.pop('image', None)
                example.pop('size', None)
            examples.append(example)
    return dict(original, rules=select(original['rules'], trial['rules']),
                training_methods=select(original.get('training_methods',{}), trial.get('training_methods',{})),
                outlines=select(original['outlines'], trial['outlines']), examples=examples, targets=trial['targets'])


def validate_series(board, original, result, ref, reference, pins, controls, *, automatic, complete, progress,
                    photo_ids=(), min_success=DEFAULT_SUCCESS, expected_controls=None, observe=None):
    trial = result.frame
    keys = {n:k for n,k in numbered_pins(board, original, ref) if k in pins}

    def measure(frame, stage, phase):
        stage_progress = progress_span(observe, phase/3, (phase+1)/3)
        active = {k:frame['rules'].get(k) for k in keys.values()}
        checks = []
        for i, (name, sample, matrix) in enumerate(controls):
            progress(f'{stage} · {name}')
            options = {}
            if observe:
                photo_progress = progress_span(stage_progress, i/len(controls), (i+1)/len(controls))
                photo_progress(0, f'{stage} · {name}', sample)
                done = 0
                def measured(row, bounds):
                    nonlocal done
                    done += 1
                    photo_progress(done/len(active), f"{name} · {ref}/{row['index']} · {row['status']}",
                                   sample, bounds, row.get('observed', ()))
                options['on_measured'] = measured
            rows = inspect_frame(board, frame, reference, sample, matrix, preview_ref=ref, preview_rules=active, **options)
            failures = {r['index']:', '.join(r.get('reasons') or [r['status']]) for r in rows if r['status'] != 'В допуске'}
            measured = sum(r['status'] in ('В допуске','Отклонение','Досмотр') for r in rows)
            checks.append(dict(name=name, total=len(rows), measured=measured, failures=failures))
            if photo_ids:
                checks[-1]['rows'] = {row['pin']:row for row in rows}
        return checks

    before = measure(original, 'Проверка исходных правил', 0)
    proposed = measure(trial, 'Проверка предложенных правил', 1)
    final = proposed
    if automatic:
        min_success = success_threshold(min_success)
        total = len(controls) if expected_controls is None else expected_controls
        required = required_passes(total, min_success)
        ready = bool(controls) and (complete or expected_controls is not None)
        proposed_pads = {n for n,k in keys.items() if k in trial['rules']}
        def passes(checks):
            return {n:sum(n not in c['failures'] for c in checks) for n in keys}
        previous, offered = passes(before), passes(proposed)
        eligible = {n for n in proposed_pads if offered[n] >= max(required, previous[n])}
        kept = set()
        retained_passes = previous
        result.frame, final = original, before

        # A changed nominal outline can also change a neighbour's bridge or measured fill.
        # Verify the mixed recipe. Split a conflicting group until independent gains survive.
        if ready and eligible:
            groups = [sorted(eligible)]
            while groups:
                group = groups.pop()
                take = kept.union(group)
                if take == keys.keys():
                    candidate, checked = trial, proposed
                else:
                    candidate = selected_training(original, trial, {keys[n] for n in take})
                    checked = measure(candidate, 'Проверка сохранённых площадок', 2)
                actual = offered if checked is proposed else passes(checked)
                if all(actual[n] >= retained_passes[n] and (n not in take or actual[n] >= required) for n in keys):
                    kept, result.frame, final, retained_passes = take, candidate, checked, actual
                elif len(group) > 1:
                    middle = len(group)//2
                    groups.extend((group[middle:], group[:middle]))

        if ready:
            result.messages.append(f"Профиль «{original['name']}» · для принятия площадки нужно {required} из {total} "
                                   f"контрольных плат в допуске. Порог {min_success:g} %.")
            for n in sorted(proposed_pads - kept):
                if offered[n] < required:
                    reason = f'В допуске {offered[n]} из {total} ({100*offered[n]/total:.1f} %), требуется {required}'
                elif offered[n] < previous[n]:
                    reason = f'С прежним правилом в допуске {previous[n]} из {total}, с предложенным {offered[n]}'
                else:
                    reason = 'Изменение контура ухудшает результат совместной проверки площадок'
                result.review[n] = reason + '. Возвращена исходная настройка.'
            improved = sum(count > previous[n] for n,count in passes(final).items())
            result.messages.append(f'После проверки каждой площадки улучшено {improved}. '
                                   f'Для {len(proposed_pads - kept)} сохранена исходная настройка.')

    for i, (b,p,c) in enumerate(zip(before, proposed, final)):
        check = dict(c, before=b['total']-len(b['failures']), before_failures=b['failures'],
                     after=c['total']-len(c['failures']))
        if photo_ids:
            result.photos.append(CheckedPhoto(*controls[i], photo_ids[i], check.pop('rows')))
        if automatic:
            check['candidate_after'] = p['total']-len(p['failures'])
            check['candidate_measured'] = p['measured']
            check['before_measured'] = b['measured']
        result.checks.append(check)


def automatic_component(board, frames, index, ref, rules, paths, progress=lambda message: None, *,
                        min_success=DEFAULT_SUCCESS, pause=None, observe=None, training_files=None, indices=None):
    """Reserve whole unseen boards before fitting. A control never supplies examples to another profile."""
    min_success = success_threshold(min_success)
    first = frames[index]
    initial_count = len(frames)
    frames = list(frames)
    report = SeriesResult(first)
    indices = list(indices) if indices is not None else related_profiles(frames, index, ref)
    training_files = {} if training_files is None else training_files
    read_image = partial(read_series_image, files=training_files)
    known, details = set(), {}
    for i in indices:
        raw = reference_image(frames[i], original=True)
        details[i] = capture_detail(raw)
        known.add(photo_id(raw))
        known.update(e['id'] for e in frames[i].get('examples', ()))
    sources, signatures = {}, {}
    paths = sorted(map(Path, paths))
    for n, path in enumerate(paths, 1):
        progress(f'Отбор разных плат · {photo_name(path)}')
        try:
            raw, _ = read_image(path, first['levels'])
            if observe:
                observe(.05*n/len(paths), f'Отбор снимков · {n} из {len(paths)} · {photo_name(path)}', raw)
        except (ValueError, OSError) as error:
            report.messages.append(f'{photo_name(path)} — {error}')
            continue
        key = photo_id(raw)
        if key in sources:
            report.messages.append(f'{photo_name(path)} — повтор снимка, учтён один раз.')
            continue
        sources[key] = path
        if key not in known:
            signatures[key] = capture_detail(raw)
    if not sources:
        raise ValueError('В папке нет читаемых снимков выбранного кадра.')
    profile_controls, training_only = {}, set()
    if not first['rules'] and not (set(first['targets']) - {ref}):
        # On a fresh recipe, a repeated, clearly separate acquisition can have its own reference.
        distant = sorted((d, k) for k,d in signatures.items() if min(profile_distance(d,v) for v in details.values()) > math.log(1.7))
        clusters = []
        for detail, key in distant:
            if not clusters or profile_distance(detail, clusters[-1][0][0]) > math.log(1.4):
                clusters.append([])
            clusters[-1].append((detail, key))
        for cluster in clusters:
            if len(cluster) < 3:
                report.messages.append('Для отдельного профиля новой резкости нужны повторные снимки разных плат.')
                continue
            keys = sorted(k for _,k in cluster)
            # The first third stays unseen in model selection, including selection of the new reference photo.
            candidates = keys[math.ceil(len(keys)/3):]
            typical = float(np.median([signatures[k] for k in candidates]))
            old_raw = reference_image(first, original=True)
            for key in sorted(candidates, key=lambda k: abs(signatures[k]-typical)):
                try:
                    photo, _ = read_image(sources[key], first['levels'])
                    reg, _ = auto_register(old_raw, photo)
                except (OSError, ValueError):
                    continue
                matrix = compose(reg, first['matrix'])
                old_field = photo_interior(first['size'], first['matrix'])
                new_field = photo_interior(photo.size, matrix)
                if old_field.intersection(new_field).area < .75*max(old_field.area, new_field.area):
                    continue
                profile = dict(first, name=f"{capture_name(first)} (резкость {signatures[key]:.1f})",
                               size=list(photo.size), image=encode_image(photo), matrix=matrix, examples=[],
                               anchors=[(p, xy(reg, q)) for p,q in first['anchors']])
                i = len(frames)
                frames.append(profile)
                indices.append(i)
                details[i] = signatures[key]
                known.add(key)
                profile_controls[i] = keys[:math.ceil(len(keys)/3)]
                training_only.update(candidates)
                report.messages.append(f"Для нового режима съёмки выбран эталон {photo_name(sources[key])}.")
                break
    novel = defaultdict(list)
    fixed_controls = {k for group in profile_controls.values() for k in group}
    for key, detail in signatures.items():
        if key not in known and key not in fixed_controls and key not in training_only:
            best = min(indices, key=lambda i: profile_distance(details[i], detail))
            novel[best].append(key)
    controls = {}
    for i in indices:
        if i in profile_controls:
            controls[i] = profile_controls[i]
            continue
        # Sorting content hashes makes the split repeatable after moving or renaming files.
        fresh = sorted(novel[i])
        population = len(fresh) + max(1, sum(k in sources for k in
            {e['id'] for e in frames[i].get('examples', ()) if e.get('image')}))
        count = min(len(fresh), max(1, math.ceil(population/3))) if fresh else 0
        if len(indices) == 1 and not frames[i].get('examples') and len(fresh) <= 2:
            count = max(0, len(fresh)-1)
        controls[i] = fresh[:count]
    reserved = {k for group in controls.values() for k in group}
    training = [p for k,p in sources.items() if k not in reserved]
    report.messages.append(f'Разных снимков из папки {len(sources)}. В независимый контроль отложено {len(reserved)}.')
    if not reserved:
        report.messages.append('Для независимой проверки добавьте кадр ещё одной платы, которая не входила в обучение.')
        return report
    requested = {n: (rules[k], first.get('training_methods', {}).get(k))
                 for n,k in numbered_pins(board, first, ref) if k in rules}
    remaining = []
    for i in indices:
        frame = frames[i]
        active, choose_methods = {}, []
        for n, k in numbered_pins(board, frame, ref):
            if n not in requested:
                continue
            supplied, preference = requested[n]
            rule = supplied if i == index else frame['rules'].get(k, supplied)
            preference = frame.get('training_methods', {}).get(k, preference)
            if 'area_delta' in rule and preference is not None:
                rule = contact_rule(threshold=rule['threshold'], bga='BGA' in board.parts[ref].get('part','').upper())
            if 'overlap_min' not in rule:
                continue
            if preference == 'auto' or (preference is None and k not in frame['rules'] and rule.get('pad_method', 'paste') == 'paste'):
                choose_methods.append(k)
                rule = dict(rule, pad_method='paste')
            elif preference is not None:
                rule = dict(rule, pad_method=preference)
            active[k] = rule
        if not active:
            continue
        checks = [sources[k] for k in controls[i]]
        if not checks:
            report.messages.append(f"«{frame['name']}» · для отбора настроек нужна отдельная контрольная плата.")
            continue
        remaining.append(dict(index=i, active=active, choose_methods=choose_methods, detail=details[i], checks=list(map(str, checks))))
    run = AutoRun(index, ref, min_success, frames[initial_count:], remaining, tuple(map(str, training)),
                  frozenset(reserved), {str(path):key for key,path in sources.items()}, report, training_files=training_files)
    return continue_automatic(board, frames[:initial_count], run, progress, pause=pause, observe=observe)


def continue_automatic(board, frames, run, progress, *, pause=None, observe=None):
    """Stop only with a complete board split, a fitted seed, or a fully validated profile."""
    initial_count = len(frames)
    frames = [*frames, *run.generated]
    ref, report = run.ref, run.report
    read_image = partial(read_series_image, files=run.training_files)
    total = len(run.remaining) + len(report.sessions)
    while run.remaining:
        if pause is not None and pause.is_set():
            return run
        task = run.remaining[0]
        i, active, checks = task['index'], task['active'], task['checks']
        frame = frames[i]
        progress(f"Автообучение {ref} · {frame['name']}")
        needs_baseline = False
        start = 1-len(run.remaining)/total
        profile = progress_span(observe, .05+.95*start, .05+.95*(start+1/total))
        choose_methods = task.get('choose_methods')
        if choose_methods or any(k not in frame['rules'] or rule.get('pad_method','paste') !=
                                 frame['rules'][k].get('pad_method','paste') for k, rule in active.items()):
            # First locate repeated deposits from the CAD seeds. Only then centre their physical fill.
            if run.seed is None:
                run.seed = train_series(board, frame, ref, active, run.training, automatic=True, progress=progress,
                                        read_image=read_image, observe=progress_span(profile,0,.5), choose_methods=choose_methods)
                if pause is not None and pause.is_set():
                    return run
            seed = run.seed
            fitted = {k: seed.frame['rules'][k] for k, rule in active.items() if k in seed.frame['rules']
                      and (choose_methods is None or k in choose_methods
                           or seed.frame['rules'][k].get('pad_method','paste') == rule.get('pad_method','paste'))}
            if fitted:
                result = train_series(board, seed.frame, ref, fitted, run.training, checks, automatic=True,
                                      baseline=frame, validation_pins=active, progress=progress,
                                      min_success=run.min_success, read_image=read_image, observe=progress_span(profile,.5,1),
                                      choose_methods=())
                result.review.update(seed.review)
                result.messages = seed.messages + result.messages
            else:
                result = seed
                result.frame = frame
                needs_baseline = True
        else:
            result = train_series(board, frame, ref, active, run.training, checks, automatic=True, progress=progress,
                                  min_success=run.min_success, read_image=read_image, observe=profile)
        # A deferred legacy frame still uses its original exposure correction in normal inspection.
        if i < initial_count and (needs_baseline or (result.photos and result.frame is frame and not frame.get('auto_capture'))):
            checked = check_only_component(board,[frame],0,ref,active,checks,progress,read_image=read_image)
            result.photos = checked.sessions[0].photos if checked.sessions else []
            proposed = {c['name']:c for c in result.checks}
            result.checks = [dict(c,candidate_after=proposed.get(c['name'],{}).get('candidate_after',c['after']),
                                  candidate_measured=proposed.get(c['name'],{}).get('candidate_measured',c['measured']))
                             for c in checked.checks]
            result.messages.extend(checked.messages)
        report.messages.extend(result.messages)
        report.checks.extend(result.checks)
        for n, reason in result.review.items():
            report.review[f"{frame['name']} · № {n}"] = reason
        if len(result.checks) != len(checks):
            report.messages.append(f"«{frame['name']}» · совмещено {len(result.checks)} из {len(checks)} контрольных "
                                   f"плат. Платы без результата учтены при расчёте процента успеха.")
        if result.checks and result.frame is not frame and any(k in result.frame['rules'] for k in active):
            result.frame['auto_capture'] = dict(source=capture_name(frame), detail=task['detail'],min_success=run.min_success)
            report.profiles[i] = result.frame
            report.added += result.added
            report.updated += result.updated
            report.messages.append(f"Профиль «{frame['name']}» · сохранено изменений правил {result.updated}, "
                                   f"новых образцов {result.added}.")
        if result.photos and (i < initial_count or i in report.profiles):
            report.sessions[i] = PadSeries(board, report.profiles.get(i, frame), ref, active, result.photos,
                                          run.training,run.reserved,result.review.copy(), expected_controls=len(checks),
                                          min_success=run.min_success, training_files=run.training_files)
        run.seed = None
        run.remaining.pop(0)
    report.frame = report.profiles.get(run.index, frames[run.index])
    # Provisional profiles that failed validation must not leave gaps in the stored frame list.
    remap = {i:new for new,i in enumerate((i for i in report.profiles if i >= initial_count), initial_count)}
    report.profiles = {remap.get(i,i):f for i,f in report.profiles.items()}
    report.sessions = {remap.get(i,i):s for i,s in report.sessions.items()}
    return report


def board_training_plan(board, frames):
    """Map each component to captures and count pads still missing a full reference."""
    expected, covered, omitted, tasks = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(list)
    cad_owners = board.owners()
    for ref, profile in board.training_defaults.items():
        expected[ref].update(profile['rules'])
    for i, frame in enumerate(frames):
        field = photo_interior(frame['size'], frame['matrix'])
        own = owners(board, frame)
        if frame['removed']:
            bound = cad_owners | {pin:ref for ref,pins in frame.get('bindings', {}).items() for pin in pins}
            for pin in frame['removed']:
                if field.contains_properly(board.pads[pin]):
                    omitted[bound[pin]].add(pin)
        for pin, ref in own.items():
            expected[ref].add(pin)
        visible = defaultdict(list)
        for pin in sorted(set(board.query(field)) | frame['outlines'].keys()):
            if pin in own and field.contains_properly(pad_geometry(board, frame, pin)):
                visible[own[pin]].append(pin)
                covered[own[pin]].add(pin)
        profiles = related_profiles(frames, i)
        for ref, pins in visible.items():
            group = next((g for g in tasks[ref] if g['index'] in profiles and g['pins'] == pins), None)
            if group is None:
                tasks[ref].append(dict(index=i, indices=[i], ref=ref, pins=pins))
            else:
                group['indices'].append(i)
    return {ref:(tasks[ref], len(pins-covered[ref]-omitted[ref])) for ref,pins in sorted(expected.items())
            if tasks[ref] or pins-omitted[ref]}


@dataclass
class BoardRun:
    frames: list
    jobs: list
    paths: dict
    min_success: float
    report: SeriesResult
    done: int = 0
    training_files: dict = field(default_factory=dict, repr=False)

    def needed_paths(self):
        return {p for task in self.jobs[self.done:] for p in self.paths[capture_name(self.frames[task['index']])]}


def session_frame_index(key):
    return int(str(key).split(':', 1)[0])


def update_board_reviews(sessions, frames, progress):
    for key, session in sessions.items():
        current = frames[session_frame_index(key)]
        if current is not session.frame:
            if current['outlines'] != session.frame['outlines']:
                checked = session.compare((), current, progress=progress, all_pads=True)
                session.accept(checked)
            else:
                session.frame = current


def continue_board(board, run, progress, *, pause=None, observe=None):
    frames, report = run.frames, run.report
    total = len(run.jobs)
    images = {photo_id(p.image):p.image for s in report.sessions.values() for p in s.photos}
    while run.done < total:
        if pause is not None and pause.is_set():
            update_board_reviews(report.sessions, frames, progress)
            return run
        task = run.jobs[run.done]
        i, ref = task['index'], task['ref']
        label = f"{run.done+1}/{total} · {ref} · {frames[i]['name']}"
        default = contact_rule(bga='BGA' in board.parts[ref].get('part','').upper())
        rules = {k:training_rule(frames[i], k, default) for k in task['pins']}
        rules = {k:v for k,v in rules.items() if 'overlap_min' in v}
        def stage(message):
            progress(f'{label} · {message}')
        stage('Автообучение')
        try:
            if not rules:
                raise ValueError('Нет площадок с методом ROI или контура пасты.')
            result = automatic_component(board, frames, i, ref, rules, run.paths[capture_name(frames[i])], stage,
                          indices=task['indices'], min_success=run.min_success, training_files=run.training_files,
                          observe=progress_span(observe, run.done/total, (run.done+1)/total))
        except InterruptedError:
            raise
        except (ValueError, OSError) as error:
            report.messages.append(f'{label} · {error}')
        else:
            for index, frame in result.profiles.items():
                if index == len(frames):
                    frames.append(frame)
                    for future in run.jobs[run.done+1:]:
                        if i in future['indices']:
                            future['indices'].append(index)
                else:
                    frames[index] = frame
            report.profiles.update(result.profiles)
            # Several components in one capture often use identical corrected control images.
            for session in result.sessions.values():
                for photo in session.photos:
                    photo.image = images.setdefault(photo_id(photo.image), photo.image)
            report.sessions.update({f'{idx}:{ref}':s for idx,s in result.sessions.items()})
            report.added += result.added
            report.updated += result.updated
            report.messages.extend([label, *result.messages])
            report.review.update({f'{ref} · {k}':v for k,v in result.review.items()})
            for check in result.checks:
                report.checks.append(dict(check, name=f"{ref} · {frames[i]['name']} · {check['name']}",
                           failures={f'{ref}/{n}':v for n,v in check['failures'].items()}))
        run.done += 1
    update_board_reviews(report.sessions, frames, progress)
    return report


def check_only_component(board, frames, index, ref, rules, paths, progress=lambda message: None, *,
                         auto_light=True, read_image=load_image):
    """Run the saved inspection on the selected files, keeping registered photos for manual checks."""
    first = frames[index]
    report = SeriesResult(first)
    group = related_profiles(frames, index, ref, enrolled_only=True)
    requested = {n:rules[k] for n,k in numbered_pins(board, first, ref) if k in rules}
    sources, known, seen = {}, set(), set()
    for i in group:
        frame = frames[i]
        raw = reference_image(frame, original=True)
        known.add(photo_id(raw))
        known.update(e['id'] for e in frame.get('examples', ()))
        defaults = {k:frame['rules'].get(k, requested[n]) for n,k in numbered_pins(board,frame,ref) if n in requested}
        if not defaults:
            continue
        session = PadSeries(board, frame, ref, defaults, [],auto_light=auto_light)
        masks = list(exposure_exclusions(board,frame)) if auto_light else []
        sources[i] = (raw, reference_image(frame), masks, session)
    group = list(sources)
    if not group:
        raise ValueError('В выбранном кадре нет площадок компонента для проверки.')
    for path in paths:
        name = photo_name(path)
        progress(f'Проверка действующего рецепта · {name}')
        assigned = sources[group[0]][-1] if len(group) == 1 else None
        try:
            raw, _ = read_image(path, first['levels'])
            key = photo_id(raw)
            if key in seen:
                report.messages.append(f'{name} · повтор снимка.')
                continue
            seen.add(key)
            order = group
            if len(group) > 1:
                detail = capture_detail(raw)
                order = sorted(group, key=lambda i:profile_distance(detail, frames[i]['auto_capture']['detail']))
            assigned = sources[order[0]][-1]
            for i in order:
                original, reference, masks, session = sources[i]
                try:
                    registration, _ = auto_register(original, raw)
                    assigned = session
                    break
                except ValueError as error:
                    reason = str(error)
            else:
                raise ValueError(reason)
            fit = automatic_exposure if session.frame.get('auto_capture') else match_exposure
            try:
                tone = fit(original, raw, registration, masks) if auto_light else None
            except ValueError as error:
                tone = None
                report.messages.append(f'{name} · исходная яркость. {error}')
            image = adjust_photo(adjust_photo(raw,tone),session.frame.get('photo'))
            matrix = compose(registration, session.frame['matrix'])
            active = {k:session.frame['rules'].get(k) for k in session.defaults}
            rows = inspect_frame(board,session.frame,reference,image,matrix,preview_ref=ref,preview_rules=active)
        except (ValueError, OSError) as error:
            if assigned is not None:
                assigned.expected_controls += 1
            report.messages.append(f'{name} · {error}')
            continue
        session.expected_controls += 1
        session.photos.append(CheckedPhoto(name,image,matrix,key,{r['pin']:r for r in rows}, key in known))
        report.sessions[i] = session
        failures = {r['index']:', '.join(r.get('reasons') or [r['status']]) for r in rows if r['status'] != 'В допуске'}
        passed = len(rows)-len(failures)
        measured = sum(r['status'] in ('В допуске','Отклонение','Досмотр') for r in rows)
        report.checks.append(dict(name=name, total=len(rows), failures=failures, before_failures=failures,
                                  before=passed, after=passed, measured=measured, before_measured=measured))
    for session in report.sessions.values():
        session.reserved = frozenset(seen)
    if not report.checks and not report.messages:
        report.messages.append('В папке нет снимков выбранного кадра.')
    return report


def retrain_review_pad(session, pin, rule, paths, *, progress, draft=None):
    """Only the explicit retrain action can fit models or enrol examples from this window."""
    paths = tuple(dict.fromkeys(paths))
    base = session.frame if draft is None else draft
    seen = {photo_id(reference_image(base, original=True)), *session.reserved}
    training = []
    for path in paths:
        progress(f'Отбор обучающих примеров · {photo_name(path)}')
        raw, _ = session.read_training(path, session.frame['levels'])
        key = photo_id(raw)
        if key not in seen:
            training.append(path)
            seen.add(key)
    if not training:
        raise ValueError('Выберите обучающие снимки, отличные от контрольных плат.')
    if pin in base['rules'] or rule['pad_method'] == 'roi':
        base = session.with_rule(pin, rule, base)
    fit = automatic_exposure if base.get('auto_capture') else match_exposure
    fit = fit if session.auto_light else None
    result = train_series(session.board, base, session.ref, {pin:rule}, training, automatic=True,
                          exclude_ids=session.reserved, exposure_fit=fit, progress=progress, read_image=session.read_training,
                          choose_methods=())
    if pin not in result.frame['rules']:
        raise ValueError(next(iter(result.review.values()), 'Образцы площадки не подтверждены.'))
    if pin not in base['rules'] and result.frame['rules'][pin]['pad_method'] != 'roi':
        result = train_series(session.board, result.frame, session.ref, {pin:result.frame['rules'][pin]}, training,
                              automatic=True, baseline=base, exclude_ids=session.reserved, exposure_fit=fit,
                              progress=progress, read_image=session.read_training)
    candidate = selected_training(session.frame, result.frame, {pin})
    trial = session.compare(pin, candidate, progress=progress)
    bank = candidate.get('examples', ())
    if candidate['rules'][pin]['pad_method'] == 'roi':
        count = sum(pin in e['roi'] for e in bank)
    else:
        signature = contour_basis(pad_geometry(session.board, candidate, pin), *paste_setting(candidate['rules'][pin]))
        count = sum(e['contours'].get(pin, {}).get('basis') == signature for e in bank)
    trial.note = f'Обучающих снимков {len(training)}, дополнительных образцов площадки в проверенном варианте {count}.'
    return trial


def train_series(board, frame, ref, rules, training_paths, control_paths=(), *, auto_light=False, remove_ids=(),
                 automatic=False, baseline=None, validation_pins=None, progress=lambda message: None, exclude_ids=(),
                 exposure_fit=_DEFAULT_EXPOSURE, min_success=DEFAULT_SUCCESS, read_image=load_image, observe=None, choose_methods=None):
    numbers = {key: number for number, key in numbered_pins(board, frame, ref)}
    if not rules or not rules.keys() <= numbers.keys():
        raise ValueError("Выберите площадки одного компонента.")
    rules = {k: contact_rule(**v) for k, v in rules.items() if 'overlap_min' in v}
    if not rules:
        raise ValueError("Для обучения по серии выберите метод ROI или контур пасты.")
    draft = dict(frame, rules=frame['rules'].copy(), outlines=frame['outlines'].copy(), targets=frame['targets'].copy(),
                 examples=[dict(e, roi=e['roi'].copy(), contours=e['contours'].copy()) for e in frame.get('examples', ())])
    result = SeriesResult(draft)
    if remove_ids:
        result.removed = forget_examples(draft, rules.keys(), remove_ids)
    examples = {e['id']: e for e in draft['examples']}
    original = reference_image(frame, original=True)
    reference = adjust_photo(original, frame.get('photo'))
    original_id = photo_id(original)
    seen = {original_id, *exclude_ids}
    shots = []
    excluded = exclusions(frame, ref)
    exposure_frame = dict(frame, targets=list(dict.fromkeys([*frame['targets'], ref])))
    if exposure_fit is _DEFAULT_EXPOSURE:
        exposure_fit = automatic_exposure if automatic else (match_exposure if auto_light else None)
    light_masks = list(exposure_exclusions(board, exposure_frame)) if exposure_fit else []

    def prepare(raw, example=None):
        if example is None:
            registration, _ = auto_register(original, raw)
            tone = exposure_fit(original, raw, registration, light_masks) if exposure_fit else None
        else:
            registration, tone = example['registration'], example.get('tone')
        photo = adjust_photo(adjust_photo(raw, tone), frame.get('photo'))
        return list(registration), tone, photo

    if choose_methods is None:
        choose_methods = {k for k, r in rules.items() if automatic and k not in frame['rules'] and r['pad_method'] == 'paste'}
    new_paste = [k for k, rule in rules.items() if rule['pad_method'] != 'roi' and
                 (k in choose_methods or k not in frame['rules'] or frame['rules'][k].get('pad_method', 'paste') != rule['pad_method'])]
    thresholds, contrasts = defaultdict(list), defaultdict(list)
    for n, path in enumerate(training_paths):
        name = photo_name(path)
        progress(f'Совмещение обучающего снимка · {name}')
        try:
            raw, _ = read_image(path, frame['levels'])
            if observe:
                observe(.1*n/len(training_paths), f'Совмещение · {name}', raw)
            key = photo_id(raw)
            if key in seen:
                result.messages.append(f'{name} — повтор эталона или обучающего снимка.')
                continue
            seen.add(key)
            registration, tone, photo = prepare(raw, examples.get(key))
        except (ValueError, OSError) as error:
            result.messages.append(f'{name} — {error}')
            continue
        matrix = compose(registration, frame['matrix'])
        shots.append((name, key, raw, photo, registration, matrix, tone))
    if automatic:
        for key, example in examples.items():
            if key in seen or 'image' not in example:
                continue
            raw = reference_image(example, original=True)
            registration, tone, photo = prepare(raw, example)
            seen.add(key)
            shots.append((example['name'], key, raw, photo, registration, compose(registration, frame['matrix']), tone))
        fit_views = calibration_views(reference, frame['matrix'], shots)
    else:
        fit_views = [(s[3], s[5]) for s in shots]
    layouts = []
    edge_windows = defaultdict(list)
    if new_paste or automatic:
        for j, (photo, matrix) in enumerate(fit_views):
            layout = ContactImage(board, frame, np.asarray(photo), matrix, excluded, board.contact_side(ref))
            if automatic:
                layouts.append(layout)
            for n, pin in enumerate(new_paste):
                pad = layout.pads.get(pin)
                if pad is None or pad.issue or pad.index in layout.collisions:
                    continue
                if rules[pin]['pad_method'] == 'edge':
                    if not automatic:
                        edge_windows[pin].append(layout.pad_window(pad)[1:])
                    continue
                if observe:
                    observe(.1+.15*(j+n/len(new_paste))/len(fit_views), f'Поиск припоя · {ref}/{numbers[pin]}', photo, pad.bounds)
                try:
                    threshold = guide_threshold(layout, pad)
                except ValueError:
                    continue
                thresholds[pin].append(threshold)
                _, values, nominal, _ = layout.pad_window(pad)
                solid = values[nominal & (values <= threshold)]
                if solid.size >= 9:
                    low, high = np.percentile(solid, (25, 95))
                    contrasts[pin].append(float(np.clip(high-low+3., 5., 255.)))
    if automatic:
        for i, (pin, rule) in enumerate(rules.items()):
            if i % 32 == 0:
                progress(f'Подбор порогов по заполнению · {i+1} из {len(rules)}')
            if observe and pin in layouts[0].pads:
                observe(.25+.1*i/len(rules), f'Подбор порога · {ref}/{numbers[pin]}', reference, layouts[0].pads[pin].bounds)
            if pin in frame['rules'] and pin not in new_paste and rule['pad_method'] == 'paste':
                if baseline is not None and pin not in baseline['rules'] and rule['void_method'] == 'color':
                    learn_solder_contrast(layouts, pin, rule)
                rule['threshold'] = calibrate_paste(layouts, pin, rule)
    geometry = {k: pad_geometry(board, frame, k) for k in rules}
    for n, (pin, values) in enumerate(thresholds.items()):
        if observe and layouts and pin in layouts[0].pads:
            observe(.35+.025*n/len(thresholds), f'Порог припоя · {ref}/{numbers[pin]}', reference, layouts[0].pads[pin].bounds)
        rule = rules[pin]
        rule['threshold'] = int(round(np.median(values)))
        if pin not in frame['rules'] and contrasts[pin] and rule['void_method'] == 'color' and 'void_contrast' not in rule:
            rule['void_contrast'] = float(np.median(contrasts[pin]))
        if automatic:
            if pin not in frame['rules'] and rule['void_method'] == 'color':
                learn_solder_contrast(layouts, pin, rule)
            guide = geometry[pin]
            fixed = pin in frame['outlines']
            if fixed or rule['bga'] or 4*math.pi*guide.area >= .95*guide.length**2:
                # Try separating a recurring tail before it becomes part of a round pad's nominal.
                rule['threshold'] = calibrate_paste(layouts, pin, rule, only_long_projection=not fixed)
    edge_fits = set()
    candidates = [pin for pin, rule in rules.items() if pin in choose_methods or rule['pad_method'] == 'edge']
    for i, pin in enumerate(candidates):
        rule = rules[pin]
        if i % 32 == 0:
            progress(f'Подбор внешней границы припоя · {i+1} из {len(candidates)}')
        if observe and layouts and pin in layouts[0].pads:
            observe(.375+.025*i/len(candidates), f'Граница припоя · {ref}/{numbers[pin]}', reference, layouts[0].pads[pin].bounds)
        windows = edge_windows[pin]
        if automatic:
            windows = [layout.pad_window(pad)[1:] for layout in layouts if (pad := layout.pads.get(pin))
                       and not pad.issue and pad.index not in layout.collisions]
        level = fit_paste_edge(windows, rule['paste_edge'],
                               compare_threshold=rule['threshold'] if pin in choose_methods and pin in thresholds else None)
        if level is not None:
            rule.update(pad_method='edge', paste_edge=level)
            edge_fits.add(pin)
            if automatic and pin not in frame['rules'] and rule['void_method'] == 'color':
                learn_solder_contrast(layouts, pin, rule)
    layouts.clear()
    edge_windows.clear()

    witnesses = [(original_id, reference, frame['matrix']), *((s[1],s[3],s[5]) for s in shots)]
    def confirmed_roi(pin, key, sample, pose, rule):
        region = geometry[pin].difference(excluded)
        return any(compare_roi(np.asarray(other), np.asarray(sample), region, matrix, pose, rule)[1] == 'В допуске'
                   for other_id, other, matrix in witnesses if other_id != key)
    basis = {k: contour_basis(geometry[k], *paste_setting(r)) for k, r in rules.items() if r['pad_method'] != 'roi'}
    roi_pins = [k for k in rules if k not in basis]
    unfitted = set(new_paste) - thresholds.keys() - edge_fits
    primary_shapes, blocked_roi = {}, set()
    fitting = {id(im) for im, _ in fit_views}
    captures = shots
    if automatic:
        captures = [(frame['name'], original_id, original, reference, None, frame['matrix'], None), *shots]
    for j, (name, key, raw, photo, registration, matrix, tone) in enumerate(captures):
        progress(f'Обучение · {name}')
        def capture_step(pin, done, paths=()):
            pad = layout.pads.get(pin)
            observe(.4+.4*(j+done/len(rules))/len(captures), f'{name} · {ref}/{numbers[pin]}',
                    photo, pad.bounds if pad else None, paths)
        example = examples.get(key)
        if example is None:
            example = dict(id=key, name=name, registration=registration, tone=tone, roi=[], contours={})
        layout = ContactImage(board, frame, np.asarray(photo), matrix, excluded, board.contact_side(ref))
        rejected = defaultdict(list)
        added_roi = added_contours = 0
        existing_roi = set(example['roi'])
        for n, pin in enumerate(roi_pins if key != original_id else ()):
            if observe:
                capture_step(pin, n)
            if pin in existing_roi:
                draft['rules'][pin] = rules[pin]
                continue
            pad = layout.pads.get(pin)
            if pad is None or pad.issue:
                rejected[pad.issue if pad else 'Площадка вне кадра'].append(numbers[pin])
                continue
            if automatic and not confirmed_roi(pin, key, photo, matrix, rules[pin]):
                rejected['Рисунок ROI не подтверждён на другой плате'].append(numbers[pin])
                continue
            example['roi'].append(pin)
            draft['rules'][pin] = rules[pin]
            added_roi += 1
        if added_roi and 'image' not in example:
            example.update(image=encode_image(raw), size=list(raw.size))
        batches = defaultdict(list)
        for pin, signature in basis.items():
            if key == original_id and pin not in new_paste and rules[pin] == frame['rules'].get(pin):
                continue
            if pin in unfitted:
                reason = 'Не найдена замкнутая граница припоя' if rules[pin]['pad_method']=='edge' else 'Припой не отделяется от фона'
                rejected[reason].append(numbers[pin])
            elif example['contours'].get(pin, {}).get('basis') != signature:
                batches[paste_setting(rules[pin])].append(pin)
            else:
                draft['rules'][pin] = rules[pin]
        done = len(roi_pins)
        for (threshold, method), pins in batches.items():
            label = 'порог границы' if method == 'edge' else 'порог яркости'
            progress(f'Контуры · {name} · {label} {threshold}')
            segmented = Segmentation(layout, threshold, pins, method=method)
            for pin in pins:
                rule = rules[pin]
                metrics, status = segmented.inspect(pin, rule)
                if observe:
                    capture_step(pin, done, metrics.get('observed', ()))
                    done += 1
                if automatic and id(photo) in fitting and (metrics['bridge'] or any(
                        TITLES[k] in metrics['reasons'] for k in ('void','max_void','roundness','shift'))):
                    blocked_roi.add(pin)
                fresh = automatic and pin in new_paste and pin not in frame['outlines']
                reason = training_issue(metrics, status, rule, locate=fresh)
                if automatic and not reason and pin in new_paste:
                    hits = segmented.hits[layout.pads[pin].index]
                    fractions = [fraction for _, fraction in hits]
                    if fractions and max(fractions) < .75*sum(fractions):
                        reason = 'Припой распадается на несколько отдельных участков'
                if not reason:
                    pad = layout.pads[pin]
                    if pad.geom.interiors or (not excluded.is_empty and excluded.intersects(geometry[pin])):
                        reason = 'У контура есть вручную заданное отверстие или исключение'
                    else:
                        try:
                            polygon = segmented.reference_outline(pad, inverse(matrix))
                        except ValueError as error:
                            reason = str(error)
                if reason:
                    rejected[reason].append(numbers[pin])
                    continue
                if key == original_id:
                    primary_shapes[pin] = dict(basis=basis[pin], shape=polygon)
                    if pin in frame['rules']:
                        draft['rules'][pin] = rule
                    continue
                example['contours'][pin] = dict(basis=basis[pin], shape=polygon)
                draft['rules'][pin] = rule
                added_contours += 1
        if added_roi or added_contours:
            if key not in examples:
                draft['examples'].append(example)
                examples[key] = example
            if ref not in draft['targets']:
                draft['targets'].append(ref)
            result.added += added_roi + added_contours
        if key != original_id:
            action = 'предложено' if automatic else 'добавлено'
            result.messages.append(f'{name} — {action} ROI {added_roi}, контуров {added_contours}.')
        for reason, indices in rejected.items():
            result.messages.append(f'  {reason} ({len(indices)}) · ' + ', '.join(str(n) for n in sorted(indices)))

    # For a fresh Gerber pad, use a real repeated shape as the initial physical nominal.
    # Previously trained or manually edited pad geometries keep their calibration.
    proposals = {}
    stable_pins = set()
    fitting_keys = {s[1] for s in shots if id(s[3]) in fitting}
    if new_paste:
        progress('Подбор типичной формы новых площадок')
    for pin in new_paste:
        if pin in frame['outlines'] and not automatic:
            continue
        variants = [e['contours'][pin] for e in draft['examples'] if e['contours'].get(pin, {}).get('basis') == basis[pin]
                    and (not automatic or e['id'] in fitting_keys)]
        if pin in primary_shapes:
            variants.append(primary_shapes[pin])
        population = len(fit_views) if automatic else len(shots)
        if len(variants) < max(2, population//2+1):
            continue
        geometries = [shape(v['shape']) for v in variants]
        centres = np.array([[g.centroid.x, g.centroid.y] for g in geometries])
        areas = np.array([g.area for g in geometries])
        area = np.median(areas)
        distance = np.linalg.norm(centres - np.median(centres, axis=0), axis=1) / np.sqrt(area)
        nearest = int(np.argmin(abs(areas/area - 1.) + distance))
        typical = geometries[nearest]
        stable = sum(g.intersection(typical).area / g.union(typical).area >= .70 for g in geometries)
        if stable > population/2:
            stable_pins.add(pin)
            if pin not in frame['outlines']:
                proposals[pin] = variants[nearest]['shape']
    while proposals:
        draft['outlines'].update(proposals)
        layout = ContactImage(board, draft, np.asarray(reference), frame['matrix'], excluded, board.contact_side(ref))
        conflicts = [pin for pin in proposals if pin not in layout.pads
                     or layout.pads[pin].issue or layout.pads[pin].index in layout.collisions]
        if not conflicts:
            break
        for pin in conflicts:
            stable_pins.discard(pin)
            del proposals[pin], draft['outlines'][pin]
    for pin, polygon in proposals.items():
        signature = contour_basis(shape(polygon), *paste_setting(rules[pin]))
        for example in draft['examples']:
            if example['contours'].get(pin, {}).get('basis') == basis[pin]:
                example['contours'][pin] = dict(example['contours'][pin], basis=signature)
    if proposals:
        result.messages.append(f'Типичная форма принята для новых площадок Gerber · {len(proposals)}.')

    if automatic:
        unresolved = set(new_paste) - stable_pins
        for pin in roi_pins:
            if draft['rules'].get(pin, {}).get('pad_method') != 'roi':
                result.review[numbers[pin]] = 'Рисунок ROI не подтверждён на обучающих платах'
        forget_examples(draft, unresolved)
        roi = set()
        for n, pin in enumerate(unresolved):
            if observe:
                observe(.8+.05*n/len(unresolved), f'Подбор ROI · {ref}/{numbers[pin]}', reference,
                        crop_bounds(affine_transform(geometry[pin],frame['matrix']), *reference.size))
            region = geometry[pin].difference(excluded)
            candidate = calibrated_roi(fit_views, region, rules[pin]) if pin in choose_methods and pin not in blocked_roi else None
            if candidate is not None:
                draft['rules'][pin] = candidate
                roi.add(pin)
            else:
                draft['rules'].pop(pin, None)
                result.review[numbers[pin]] = ('Проверьте припой, пустоты или связь с соседней площадкой' if pin in blocked_roi
                                               else 'Выбранный способ не подтверждён на обучающих платах')
        if roi:
            current = {e['id']:e for e in draft['examples']}
            for name, key, raw, photo, reg, matrix, tone in shots:
                layout = ContactImage(board, frame, np.asarray(photo), matrix, excluded, board.contact_side(ref))
                visible = sorted(k for k in roi if k in layout.pads and not layout.pads[k].issue
                                 and confirmed_roi(k, key, photo, matrix, draft['rules'][k]))
                if not visible:
                    continue
                if key not in current:
                    current[key] = dict(id=key, name=name, registration=reg, tone=tone, roi=[], contours={})
                    draft['examples'].append(current[key])
                example = current[key]
                example['roi'].extend(visible)
                if 'image' not in example:
                    example.update(image=encode_image(raw), size=list(raw.size))
            if ref not in draft['targets']:
                draft['targets'].append(ref)
    seen.update(e['id'] for e in frame.get('examples', ()))
    control_paths = tuple(control_paths)
    original_frame = frame if baseline is None else baseline
    inspected = rules if validation_pins is None else validation_pins
    photo_ids = []
    def validate(views, complete):
        validate_series(board, original_frame, result, ref, reference, inspected, views,
                        automatic=automatic,complete=complete,progress=progress,photo_ids=photo_ids,
                        min_success=min_success,expected_controls=len(control_paths), observe=progress_span(observe,.9,1))

    controls = []
    for n, path in enumerate(control_paths):
        name = photo_name(path)
        progress(f'Независимая проверка · {name}')
        try:
            raw, _ = read_image(path, frame['levels'])
            if observe:
                observe(.85+.05*n/len(control_paths), f'Независимая проверка · {name}', raw)
            key = photo_id(raw)
            if key in seen:
                result.messages.append(f'{name} — повтор снимка, исключён из независимой проверки.')
                continue
            seen.add(key)
            registration, _, sample = prepare(raw)
        except (ValueError, OSError) as error:
            result.messages.append(f'Контроль {name} — {error}')
            continue
        view = (name, sample, compose(registration, frame['matrix']))
        if automatic:
            controls.append(view)
            photo_ids.append(key)
        else:
            validate([view], True)
    if automatic:
        if control_paths:
            validate(controls, len(controls) == len(control_paths))
        result.updated = sum(result.frame['rules'].get(k) != original_frame['rules'].get(k) for k in inspected)
        old_examples = {e['id']:e for e in original_frame.get('examples', ())}
        result.added = 0
        for e in result.frame.get('examples', ()):
            old = old_examples.get(e['id'], {})
            result.added += len(set(e['roi']).difference(old.get('roi', ())))
            result.added += len(e['contours'].keys() - old.get('contours', {}).keys())
    return result


def training_issue(metrics, status, rule, *, locate=False):
    reasons = metrics['reasons']
    if metrics['bridge']:
        return 'Припой соединён с соседней площадкой'
    if metrics['overlap'] is None or metrics['void'] is None or status == 'Досмотр':
        return ', '.join(reasons) or status
    for defect in ('void', 'max_void', 'roundness'):
        if TITLES[defect] in reasons:
            return TITLES[defect]
    if locate:
        # A Gerber opening locates solder. Its area can differ substantially from the projection.
        if metrics['shift'] is None or metrics['shift'] > 60 or metrics['overlap'] < 15 or (metrics['fill'] or 0) < 15:
            return 'Припой слабо связан с исходной площадкой Gerber'
        return ''
    if TITLES['shift'] in reasons:
        return TITLES['shift']
    if metrics['overlap'] < min(45., rule['overlap_min']) or not 50 <= (metrics['fill'] or 0) <= 160:
        return 'Недостаточно подтверждения формы припоя'
    return ''
