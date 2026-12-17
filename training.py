# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Правки обучения в координатах платы. Исходные контуры Gerber принадлежат Board."""

import math
from copy import deepcopy
from uuid import uuid4, uuid5, NAMESPACE_URL

from shapely import union_all
from shapely.affinity import affine_transform, rotate, scale, translate
from shapely.geometry import box, mapping, shape

from cad import IDENTITY, inverse, photo_interior
from geometry_storage import polygon_geometry


def init_layout(frame):
    for key in ('added', 'local_ignore'):
        frame.setdefault(key, {})
    frame.setdefault('removed', [])


def original_pins(board, frame, ref):
    return board.parts[ref]['pins'] or frame.get('bindings', {}).get(ref, [])


def numbered_pins(board, frame, ref):
    keys = original_pins(board, frame, ref) + frame['added'].get(ref, [])
    removed = set(frame['removed'])
    return [(n, k) for n, k in enumerate(keys, 1) if k not in removed]


def pad_geometry(board, frame, pin):
    return polygon_geometry(frame['outlines'][pin]) if pin in frame['outlines'] else board.pads[pin]


def inspection_field(frame, size, matrix):
    field = photo_interior(frame['size'], frame['matrix'])
    if tuple(size) != tuple(frame['size']) or tuple(matrix) != tuple(frame['matrix']):
        field = field.intersection(photo_interior(size, matrix))
    return field


def owners(board, frame):
    result = board.owners()
    for ref, pins in frame.get('bindings', {}).items():
        result.update(dict.fromkeys(pins, ref))
    for key in frame['removed']:
        result.pop(key, None)
    for ref, pins in frame['added'].items():
        result.update(dict.fromkeys(pins, ref))
    return result


def exclusions(frame, ref):
    return union_all([shape(p) for _, p in visible_exclusions(frame, ref)])


def visible_exclusions(frame, ref):
    # A frame-wide mask in a v1 recipe can be disabled just for this position.
    hidden = frame.get('disabled_ignore', {}).get(ref, [])
    return ([(i, p) for i, p in enumerate(frame['ignore']) if i not in hidden]
            + [(None, p) for p in frame['local_ignore'].get(ref, [])])


def add_pad(frame, ref, polygon):
    pin = 'manual-' + uuid4().hex
    frame['added'].setdefault(ref, []).append(pin)
    frame['outlines'][pin] = polygon
    return pin


def remove_pads(board, frame, ref, pins):
    pins = set(pins)
    manual = frame['added'].get(ref, [])
    for pin in pins:
        if pin in manual:
            manual.remove(pin)
        elif pin in original_pins(board, frame, ref) and pin not in frame['removed']:
            frame['removed'].append(pin)
        for key in ('rules', 'groups', 'outlines'):
            frame[key].pop(pin, None)
        frame.get('training_methods', {}).pop(pin, None)
    forget_examples(frame, pins)


def forget_examples(frame, pins, example_ids=None):
    if not frame.get('examples') or not pins:
        return 0
    removed = 0
    for example in frame['examples']:
        if example_ids is not None and example['id'] not in example_ids:
            continue
        removed += len(set(example['roi']) & pins) + len(example['contours'].keys() & pins)
        example['roi'] = [k for k in example['roi'] if k not in pins]
        for pin in pins:
            example['contours'].pop(pin, None)
        if not example['roi']:
            example.pop('image', None)
            example.pop('size', None)
    frame['examples'] = [e for e in frame['examples'] if e['roi'] or e['contours']]
    return removed


def pad_dimensions(poly):
    a, b, c = list(poly.minimum_rotated_rectangle.exterior.coords)[:3]
    length, width = math.dist(a, b), math.dist(b, c)
    angle = math.degrees(math.atan2(b[1]-a[1], b[0]-a[0]))
    if width > length:
        length, width = width, length
        angle += 90
    return poly.centroid.x, poly.centroid.y, length, width, (angle+90) % 180 - 90


def pad_axis(poly):
    if poly is not None:
        _, _, length, width, angle = pad_dimensions(poly)
        if length > 1.05*width:
            return math.radians(angle)
    return None


def set_pad_dimensions(poly, x, y, length, width, angle):
    if not all(map(math.isfinite, (x,y,length,width,angle))) or min(length,width) <= 0:
        raise ValueError("Введите конечные координаты и угол, длину и ширину больше нуля.")
    cx, cy, old_length, old_width, old_angle = pad_dimensions(poly)
    center = (cx,cy)
    aligned = rotate(poly, -old_angle, origin=center)
    resized = scale(aligned, length/old_length, width/old_width, origin=center)
    result = translate(rotate(resized, angle, origin=center), x-cx, y-cy)
    if not result.is_valid or result.is_empty or not math.isfinite(result.area) or result.area <= 0:
        raise ValueError("С такими размерами невозможно построить контур.")
    return result


def apply_pad_group(board, frame, ref, source, group, *, contour=False, rule=None, voids=False):
    from contacts import DEFAULT_RULE, contact_rule

    field = photo_interior(frame['size'], frame['matrix'])
    active = [k for _,k in numbered_pins(board, frame, ref) if field.contains_properly(pad_geometry(board, frame, k))]
    if source not in active or not group:
        raise ValueError("Выберите одну площадку-образец и группу назначения.")
    targets = [k for k in active if k != source and frame['groups'].get(k) == group]
    if not targets:
        raise ValueError("В указанной группе этого компонента нет других площадок.")
    if not contour and rule is None and not voids:
        raise ValueError("Отметьте, какие настройки передать группе.")
    source_rule = frame['rules'].get(source, {})
    if voids and 'overlap_min' not in source_rule:
        raise ValueError("Сначала обучите площадку-образец.")
    outlines, rules = {}, {}
    if contour:
        template = pad_geometry(board, frame, source)
        center = template.centroid
        source_axis = pad_axis(board.pads.get(source))
        template_axis = pad_axis(template)
        for pin in targets:
            target_geom = pad_geometry(board, frame, pin)
            target = target_geom.centroid
            axis = pad_axis(board.pads.get(pin))
            start_axis = source_axis
            if start_axis is None or axis is None:
                start_axis, axis = template_axis, pad_axis(target_geom)
            oriented = template
            if axis is not None and start_axis is not None:
                angle = (axis-start_axis + math.pi/2) % math.pi - math.pi/2
                oriented = rotate(template, angle, origin=center, use_radians=True)
            outlines[pin] = mapping(translate(oriented, target.x-center.x, target.y-center.y))
    rule_targets = targets if voids else []
    if rule is not None:
        rule_targets = [source, *targets]
    for pin in rule_targets:
        previous = frame['rules'].get(pin, {})
        if 'overlap_min' in previous:
            updated = previous.copy()
        else:
            updated = contact_rule(bga=source_rule.get('bga', False))
            if 'threshold' in previous:
                updated['threshold'] = previous['threshold']
        if rule is not None:
            updated.update(rule)
        if voids:
            for key in ('void_method','void_edge','void_high','void_margin','min_void_pixels','void_threshold'):
                updated[key] = source_rule.get(key, DEFAULT_RULE[key])
            updated.pop('void_contrast', None)
            if 'void_contrast' in source_rule:
                updated['void_contrast'] = source_rule['void_contrast']
        rules[pin] = contact_rule(**updated)
    frame['outlines'].update(outlines)
    frame['rules'].update(rules)
    if rule is not None and 'pad_method' in rule:
        methods = frame.setdefault('training_methods', {})
        for pin in targets:
            if source in methods:
                methods[pin] = methods[source]
            else:
                methods.pop(pin, None)
    if rules and ref not in frame['targets']:
        frame['targets'].append(ref)
    return targets


def copy_profile(frame, source, target, pin_map, matrix):
    pin_map = dict(pin_map)
    extra = []
    for key in frame['added'].get(source, []):
        new = key if source == target else 'manual-' + uuid5(NAMESPACE_URL, target+'/'+key).hex
        pin_map[key] = new
        extra.append(new)
    def moved(poly):
        return mapping(affine_transform(shape(poly), matrix))
    return dict(added=extra, removed=[pin_map[k] for k in frame['removed'] if k in pin_map],
                outlines={pin_map[k]: moved(p) for k, p in frame['outlines'].items() if k in pin_map},
                groups={pin_map[k]: v for k, v in frame['groups'].items() if k in pin_map},
                training_methods={pin_map[k]: v for k, v in frame.get('training_methods', {}).items() if k in pin_map},
                rules={pin_map[k]: v.copy() for k, v in frame['rules'].items() if k in pin_map},
                ignore=[moved(p) for p in frame['local_ignore'].get(source, [])])


def install_profile(board, frame, ref, profile):
    profile = deepcopy(profile)
    prior = set(original_pins(board, frame, ref)) | set(frame['added'].get(ref, []))
    for key in ('outlines', 'rules', 'groups', 'training_methods'):
        table = frame.setdefault(key, {})
        for pin in prior:
            table.pop(pin, None)
        table.update(profile.get(key, {}))
    frame['removed'] = [k for k in frame['removed'] if k not in prior] + profile['removed']
    if profile.get('bindings'):
        frame.setdefault('bindings', {})[ref] = profile['bindings']
    elif 'bindings' in frame:
        frame['bindings'].pop(ref, None)
    frame['added'][ref] = profile['added']
    frame['local_ignore'][ref] = profile['ignore']
    forget_examples(frame, prior - {key for _, key in numbered_pins(board, frame, ref)})
    if ref not in frame['targets']:
        frame['targets'].append(ref)


def apply_defaults(board, frame, profiles=None, overwrite=False):
    # A position can first appear in a later shot or in a different magnification.
    visible = affine_transform(box(0, 0, *frame['size']), inverse(frame['matrix']))
    count = 0
    for ref, profile in (board.training_defaults if profiles is None else profiles).items():
        base = board.parts[ref]['pins'] or profile.get('bindings', [])
        if not overwrite and (ref in frame['targets'] or ref in frame['added'] or ref in frame['local_ignore']
                              or any(k in frame['outlines'] or k in frame['groups'] or k in frame['removed']
                                     or k in frame.get('training_methods', {}) for k in base)):
            continue
        if ref not in frame['targets']:
            keys = [k for k in base if k not in profile['removed']] + profile['added']
            if not any(visible.intersects(shape(profile['outlines'][k]) if k in profile['outlines'] else board.pads[k])
                       for k in keys):
                continue
        install_profile(board, frame, ref, profile)
        count += 1
    return count


def apply_component_group(board, frames, source_frame, ref):
    source = board.parts[ref]
    if not source['part']:
        raise ValueError("Для переноса у позиции должно быть наименование в PnP.")
    if not any(k in source_frame['rules'] for _, k in numbered_pins(board, source_frame, ref)):
        raise ValueError("Сначала обучите хотя бы одну площадку выбранного компонента.")
    profiles, skipped = {}, []
    base = original_pins(board, source_frame, ref)
    footprint = union_all([board.pads[k] for k in base]).envelope if base else None
    local = {r: p['bindings'] for r, p in board.training_defaults.items() if p.get('bindings')}
    for f in frames:
        local.update(f.get('bindings', {}))
    taken = set(board.owners())
    for keys in local.values():
        taken.update(keys)
    for dest, p in board.parts.items():
        if dest == ref or (p['part'], p['side']) != (source['part'], source['side']):
            continue
        matrix = board.placement_transform(ref, dest)
        dest_base = p['pins'] or local.get(dest, [])
        if base and not dest_base:
            pin_map = board.match_free_footprint(base, matrix, taken, footprint)
            dest_base = list(pin_map.values())
            taken.update(dest_base)
        else:
            pin_map = board.match_pins(base, matrix, allowed=set(dest_base))
        if base and (len(pin_map) != len(base) or len(dest_base) != len(base)):
            skipped.append(dest)
            continue
        profile = copy_profile(source_frame, ref, dest, pin_map, matrix)
        if not base:
            profile['removed'] = list(dest_base)
        if not p['pins'] and dest_base:
            profile['bindings'] = list(dest_base)
        profiles[dest] = profile
    if not profiles:
        return [], 0, skipped
    count = sum(apply_defaults(board, f, profiles, overwrite=True) for f in frames)
    board.training_defaults.update(profiles)
    own = copy_profile(source_frame, ref, ref, {k:k for k in base}, IDENTITY)
    if base and not source['pins']:
        own['bindings'] = list(base)
    board.training_defaults[ref] = own
    return list(profiles), count, skipped
