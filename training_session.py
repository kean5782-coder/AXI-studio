# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Переносимый сеанс досмотра после автообучения или проверки серии."""

import json
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from PIL import Image

from cad import inverse
from contacts import PAD_METHODS, VOID_METHODS, contact_rule
from inspection import atomic_output, load_image, parse_document, recipe_document, validate_layout
from review_series import CheckedPhoto, PadSeries, PadTrial, success_threshold
from series_training import AutoRun, BoardRun, SeriesResult, capture_name, photo_id, session_frame_index
from training import numbered_pins


SESSION_FORMAT = 'pcb-xray-training/1'
SESSION_FILES = [('Отложенное автообучение', '*.axitrain')]
EDIT_KEYS = ('rules', 'targets', 'outlines', 'examples', 'training_methods')


def frame_changes(base, frame, keys=EDIT_KEYS):
    if frame is None:
        return None
    return {k:frame[k] for k in keys if k in frame and frame[k] != base.get(k)}


def pack_view(sessions, state):
    view = state['view'].copy()
    session = sessions[view['profile']]
    draft, trial = view['draft'], view['trial']
    view['draft'] = frame_changes(session.frame, draft)
    if trial:
        changes = [{k:r for k,r in rows.items() if r is not photo.rows.get(k)}
                   for photo,rows in zip(session.photos, trial.rows, strict=True)]
        view['trial'] = dict(pins=trial.pins, changes=frame_changes(draft or session.frame, trial.frame),
                             rows=changes, note=trial.note)
    return dict(state, view=view)


def pack_run(run, frames):
    report = run.report
    profiles = {i:frame_changes(frames[i], frame, (*EDIT_KEYS, 'auto_capture')) for i,frame in report.profiles.items()}
    seed = run.seed
    if seed is not None:
        seed = dict(changes=frame_changes(frames[run.remaining[0]['index']], seed.frame), review=seed.review,
                    messages=seed.messages, updated=seed.updated, added=seed.added)
    return dict(index=run.index, ref=run.ref, min_success=run.min_success, base_count=len(frames)-len(run.generated),
                remaining=run.remaining, training=run.training, reserved=sorted(run.reserved), source_ids=run.source_ids, seed=seed,
                profiles=profiles, review=report.review, checks=report.checks, messages=report.messages,
                updated=report.updated, added=report.added)


def read_source(path, levels, expected):
    data = Path(path).read_bytes()
    with BytesIO(data) as raw:
        image, _ = load_image(raw, levels)
    if photo_id(image) != expected:
        raise ValueError(f'Снимок {Path(path).name} отличается от выбранного при запуске автообучения.')
    return data


def pack_sources(archive, sources, paths, files, *, expected=None, levels=None):
    for path in paths:
        name = str(path)
        if name in sources:
            continue
        if name in files:
            data = files[name]
        else:
            try:
                data = read_source(name, levels, expected[name]) if expected is not None else Path(name).read_bytes()
            except (OSError, ValueError):
                data = None
        # Preserve the selection even if the operator disconnected the source drive.
        if data is None:
            sources[name] = None
        else:
            member = f'training/{len(sources)}'
            archive.writestr(member, data)
            sources[name] = member


def save_session(path, board, frames, sessions, state, *, run=None):
    batch = None
    if isinstance(run, BoardRun):
        frames = run.frames
        report = run.report
        batch = dict(jobs=run.jobs, paths=run.paths, done=run.done, min_success=run.min_success,
                     profiles=list(report.profiles), added=report.added, updated=report.updated,
                     review=report.review, messages=report.messages, checks=report.checks)
    elif run is not None:
        frames = [*frames, *run.generated]
    records, sources, controls = [], {}, {}
    with atomic_output(path, 'wb') as file, ZipFile(file, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
        if batch is not None:
            pack_sources(archive, sources, run.needed_paths(), run.training_files)
        elif run is not None:
            pack_sources(archive, sources, run.needed_paths(), run.training_files,
                         expected=run.source_ids, levels=frames[run.index]['levels'])
        for key, session in sessions.items():
            i = session_frame_index(key)
            frame = run.report.profiles.get(i, frames[i]) if run is not None else frames[i]
            if frame is not session.frame or session.board is not board:
                raise ValueError('Рецепт изменился во время досмотра.')
            training = list(map(str, session.training))
            pack_sources(archive, sources, training, session.training_files)
            photos = []
            for j, photo in enumerate(session.photos):
                member = controls.get(id(photo.image))
                if member is None:
                    member = f'controls/{len(records)}/{j}.png'
                    with archive.open(member, 'w') as out:
                        photo.image.save(out, 'PNG')
                    controls[id(photo.image)] = member
                photos.append(dict(name=photo.name, image=member, matrix=photo.matrix, key=photo.key,
                                   rows=photo.rows, enrolled=photo.enrolled))
            records.append(dict(index=i, key=key, ref=session.ref, defaults=session.defaults, training=training,
                                reserved=sorted(session.reserved), notes=session.notes, photos=photos,
                                auto_light=session.auto_light, expected_controls=session.expected_controls,
                                min_success=session.min_success))
        document = dict(format=SESSION_FORMAT, recipe=recipe_document(board, frames), sessions=records,
                        sources=sources, state=pack_view(sessions, state) if run is None else None,
                        batch=batch, run=pack_run(run, frames) if isinstance(run, AutoRun) else None)
        with archive.open('session.json', 'w') as raw, TextIOWrapper(raw, encoding='utf-8') as out:
            json.dump(document, out, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return sum(member is None for member in sources.values())


def restore_frame(board, base, changes, keys=EDIT_KEYS):
    if changes is None:
        return None
    if not changes:
        return base
    if not changes.keys() <= set(keys):
        raise ValueError('Неизвестные изменения в черновике площадки.')
    frame = base | changes
    validate_layout(board, frame)
    return frame


def unpack_run(data, board, frames, files):
    index, ref, base_count = data['index'], data['ref'], data['base_count']
    remaining = data['remaining']
    if not 0 <= index < base_count <= len(frames) or ref not in board.parts or not remaining:
        raise ValueError('Повреждён список профилей автообучения.')
    for task in remaining:
        i = task['index']
        if (not 0 <= i < len(frames) or not set(task['checks']) <= files.keys() or not task['active']
                or not task['active'].keys() <= {k for _,k in numbered_pins(board, frames[i], ref)}):
            raise ValueError('Повреждён незавершённый этап автообучения.')
    needed = set(data['training']).union(*(task['checks'] for task in remaining))
    if not needed <= files.keys() or not needed <= data['source_ids'].keys():
        raise ValueError('В сеансе отсутствует список обучающих снимков.')
    for check in data['checks']:
        for key in ('failures', 'before_failures'):
            check[key] = {int(n):reason for n,reason in check[key].items()}
    report = SeriesResult(frames[index], added=data['added'], updated=data['updated'], review=data['review'],
                          messages=data['messages'], checks=data['checks'])
    for key, changes in data['profiles'].items():
        i = int(key)
        if not 0 <= i < len(frames):
            raise ValueError('Неизвестный проверенный профиль в сеансе.')
        report.profiles[i] = restore_frame(board, frames[i], changes, (*EDIT_KEYS, 'auto_capture'))
    seed = data['seed']
    if seed is not None:
        frame = restore_frame(board, frames[remaining[0]['index']], seed['changes'])
        seed = SeriesResult(frame, added=seed['added'], updated=seed['updated'], messages=seed['messages'],
                            review={int(n):s for n,s in seed['review'].items()})
    return AutoRun(index, ref, success_threshold(data['min_success']), frames[base_count:], remaining,
                   tuple(data['training']), frozenset(data['reserved']), data['source_ids'], report, seed, files)


def load_session(path):
    try:
        with ZipFile(path) as archive:
            with archive.open('session.json') as file:
                doc = json.load(file)
            if doc['format'] != SESSION_FORMAT:
                raise ValueError('Неизвестная версия сеанса автообучения.')
            board, frames = parse_document(doc['recipe'])
            sources = {name:archive.read(member) if member is not None else None for name,member in doc['sources'].items()}
            run = unpack_run(doc['run'], board, frames, sources) if doc['run'] is not None else None
            sessions, controls = {}, {}
            for record in doc['sessions']:
                i, ref, defaults = record['index'], record['ref'], record['defaults']
                key = record.get('key', i)
                if (type(i) is not int or not 0 <= i < len(frames) or key in sessions or ref not in board.parts
                        or key not in (i, f'{i}:{ref}')):
                    raise ValueError('Повреждена привязка сеанса к кадру или компоненту.')
                frame = run.report.profiles.get(i, frames[i]) if run is not None else frames[i]
                if not defaults or not defaults.keys() <= {k for _,k in numbered_pins(board, frame, ref)}:
                    raise ValueError('Неизвестные площадки в сеансе.')
                for rule in defaults.values():
                    contact_rule(**rule)
                photos = []
                for photo in record['photos']:
                    inverse(photo['matrix'])
                    member = photo['image']
                    if member not in controls:
                        with archive.open(member) as raw, Image.open(raw) as image:
                            controls[member] = image.copy()
                    image = controls[member]
                    if image.mode != 'L' or not defaults.keys() <= photo['rows'].keys():
                        raise ValueError('Повреждены измерения контрольной платы.')
                    photos.append(CheckedPhoto(photo['name'], image, tuple(photo['matrix']), photo['key'],
                                               photo['rows'], photo['enrolled']))
                if not photos or not set(record['training']) <= doc['sources'].keys():
                    raise ValueError('В сеансе отсутствуют данные серии плат.')
                limit = record['min_success']
                sessions[key] = PadSeries(board, frame, ref, defaults, photos, tuple(record['training']),
                                        frozenset(record['reserved']), {int(n):s for n,s in record['notes'].items()},
                                        record['auto_light'], record['expected_controls'],
                                        success_threshold(limit) if limit is not None else None, sources)
        batch = doc.get('batch')
        if batch is not None:
            jobs, done, paths = batch['jobs'], batch['done'], batch['paths']
            if not 0 <= done < len(jobs):
                raise ValueError('Повреждена очередь общего автообучения.')
            for job in jobs:
                i, ref = job['index'], job['ref']
                if (not 0 <= i < len(frames) or ref not in board.parts or i not in job['indices']
                        or not all(0 <= n < len(frames) for n in job['indices'])
                        or not set(job['pins']) <= {k for _,k in numbered_pins(board, frames[i], ref)}
                        or capture_name(frames[i]) not in paths):
                    raise ValueError('Повреждена привязка компонента к эталону.')
            report = SeriesResult(frames[0], added=batch['added'], updated=batch['updated'], messages=batch['messages'],
                                  checks=batch['checks'], review=batch['review'], sessions=sessions,
                                  profiles={i:frames[i] for i in batch['profiles']})
            run = BoardRun(list(frames), jobs, paths, success_threshold(batch['min_success']), report, done, sources)
            if not run.needed_paths() <= sources.keys():
                raise ValueError('В сеансе нет исходных снимков очереди.')
            return board, frames, sessions, {'run':run}
        if run is not None:
            run.report.sessions = sessions
            return board, frames[:doc['run']['base_count']], sessions, {'run':run}
        state = doc['state']
        view = state['view']
        session = sessions[view['profile']]
        if (view['pin'] not in session.defaults or not 0 <= view['photo'] < len(session.photos)
                or view['method'] not in PAD_METHODS or view['void_method'] not in VOID_METHODS):
            raise ValueError('Повреждены настройки выбранной площадки.')
        view['draft'] = restore_frame(board, session.frame, view['draft'])
        trial = view['trial']
        if trial is not None:
            frame = restore_frame(board, view['draft'] or session.frame, trial['changes'])
            if trial['pins'] != [view['pin']] or frame is None:
                raise ValueError('Пробная правка относится к другой площадке.')
            rows = [p.rows | changes for p,changes in zip(session.photos, trial['rows'], strict=True)]
            view['trial'] = PadTrial(tuple(trial['pins']), session.frame, frame, rows, trial['note'])
        return board, frames, sessions, state
    except (BadZipFile, KeyError, IndexError, AttributeError, TypeError) as error:
        raise ValueError('Повреждён файл отложенного автообучения.') from error
