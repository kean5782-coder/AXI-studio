# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Геометрия площадок в миллиметрах и привязка текстового PnP."""

import base64
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np
from gerbonara import GerberFile, MM
from gerbonara import graphic_primitives as gp
from gerbonara.graphic_objects import Flash
from gerbonara.utils import approximate_arc
from shapely import STRtree, disjoint_subset_union_all, get_parts, make_valid, union_all
from shapely.affinity import affine_transform, rotate, translate
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, box, mapping, shape


IDENTITY = (1, 0, 0, 1, 0, 0)
SIDES = ('TOP', 'BOTTOM')
BOTH = 'Обе стороны'
BOTTOM_PIN = 'BOTTOM:'
BOTTOM_REF = 'БОТ · '


def face_projection(top_angle, bottom_angle, datums):
    """Face-on BOTTOM to native TOP, flipping screen Y around the horizontal axis."""
    # R(-top) * diag(1,-1) * R(bottom), with translation fixed by one physical landmark.
    angle = math.radians(top_angle + bottom_angle)
    c, s = math.cos(angle), math.sin(angle)
    tx, ty = datums['TOP'] or (0., 0.)
    bx, by = datums['BOTTOM'] or (0., 0.)
    return c, -s, -s, -c, tx-c*bx+s*by, ty+s*bx+c*by


def projected_part(part, matrix, pins):
    x, y = xy(matrix, (part['x'], part['y']))
    theta = math.radians(part['angle'])
    u, v = math.cos(theta), math.sin(theta)
    a, b, d, e = matrix[:4]
    return dict(part, x=x, y=y, angle=math.degrees(math.atan2(d*u+e*v, a*u+b*v)) % 360, pins=pins)


def xy(matrix, point):
    a, b, d, e, x, y = matrix
    u, v = point
    return a*u + b*v + x, d*u + e*v + y


def compose(outer, inner):
    a, b, d, e, _, _ = outer
    f, g, h, i, x, y = inner
    return a*f+b*h, a*g+b*i, d*f+e*h, d*g+e*i, *xy(outer, (x, y))


def inverse(matrix):
    a, b, d, e, x, y = matrix
    det = a*e - b*d
    if not math.isfinite(det) or abs(det) < 1e-12:
        raise ValueError("Вырожденное преобразование координат.")
    return e/det, -b/det, -d/det, a/det, (b*y-e*x)/det, (d*x-a*y)/det


def photo_interior(size, matrix):
    """Photo bounds in board coordinates. Absorb round-off at an exactly touching edge."""
    width, height = size
    eps = 1e-7  # pixels
    return affine_transform(box(eps, eps, width-eps, height-eps), inverse(matrix))


def similarity(source, target, mirror=False):
    """Two pairs use the specified handedness. Three or more also resolve reflection."""
    src, dst = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("Отметьте минимум две пары точек.")
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("Недопустимые координаты точек.")
    s, t = src - src.mean(axis=0), dst - dst.mean(axis=0)
    for pts in (s, t):
        axis = np.linalg.svd(pts, compute_uv=False)
        if axis[0] < 1e-6 or (len(src) > 2 and axis[1] < axis[0] * 0.01):
            raise ValueError("Разнесите точки. Третья точка должна лежать в стороне от линии первых двух.")
    best = None
    for sign in ((-1, 1) if len(src) > 2 else ((-1,) if mirror else (1,))):
        sx, sy = s[:, 0], s[:, 1] * sign
        tx, ty = t.T
        norm = (s*s).sum()
        c = float((sx @ tx + sy @ ty) / norm)
        r = float((sx @ ty - sy @ tx) / norm)
        linear = np.array([[c, -sign*r], [r, sign*c]])
        shift = dst.mean(axis=0) - linear @ src.mean(axis=0)
        error = float(np.sqrt(np.mean(np.sum((src @ linear.T + shift - dst)**2, axis=1))))
        if best is None or error < best[1]:
            best = ((*linear.flatten().tolist(), *shift.tolist()), error)
    inverse(best[0])
    return best


def polygons(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygons(part)


def primitive_polygon(p):
    if isinstance(p, gp.Circle):
        return Point(p.x, p.y).buffer(p.r, quad_segs=24)
    if isinstance(p, gp.Rectangle):
        rect = box(p.x-p.w/2, p.y-p.h/2, p.x+p.w/2, p.y+p.h/2)
        return rotate(rect, -p.rotation, origin=(p.x, p.y), use_radians=True) if p.rotation else rect
    if isinstance(p, (gp.Line, gp.Arc)):
        pts = [(p.x1, p.y1), (p.x2, p.y2)]
        if isinstance(p, gp.Arc):
            pts = list(approximate_arc(p.cx, p.cy, *pts[0], *pts[1], p.clockwise, max_error=.002))
        return LineString(pts).buffer(p.width/2, quad_segs=16)
    outline = p.to_arc_poly()
    coords = outline.approximate_arcs(max_error=.002).outline if any(outline.arc_centers) else outline.outline
    if len(coords) < 3:
        return Polygon()
    result = Polygon(coords)
    return result if result.is_valid else make_valid(result)


def composite(items):
    """Compose dark/clear runs in file order, batching the usual all-dark mask."""
    result = None
    for dark, run in groupby(items, key=lambda item: item[0]):
        if not dark and result is None:
            continue
        geometries = [geom for _, geom in run]
        layer = geometries[0] if len(geometries) == 1 else disjoint_subset_union_all(geometries)
        if result is None:
            result = layer
        else:
            result = result.union(layer) if dark else result.difference(layer)
    return Polygon() if result is None else result


def read_gerber(data):
    # Некоторые CAD пишут G1/G2/G3 вместо G01/G02/G03 в начале команды.
    data = re.sub(r'(^|\*)(\s*)G([123])(?=[XYIJD*])', r'\1\2G0\3', data)
    data = re.sub(r'%AD\*%', '', data)
    gerber = GerberFile.from_string(data)
    cache = {}

    def objects():
        for obj in gerber.objects:
            if isinstance(obj, Flash):
                aperture = obj.aperture
                key = id(aperture)
                if key not in cache:
                    cache[key] = composite((p.polarity_dark, primitive_polygon(p))
                                           for p in aperture.flash(0, 0, MM, True))
                loc = obj if obj.unit == MM else obj.converted(MM)
                geom = translate(cache[key], loc.x, loc.y)
            else:
                shapes = [primitive_polygon(p) for p in obj.to_primitives(MM)]
                geom = shapes[0] if len(shapes) == 1 else union_all(shapes)
            yield obj.polarity_dark, geom

    geometry = composite(objects())
    pieces = get_parts(geometry) if geometry.geom_type == 'MultiPolygon' else list(polygons(geometry))
    pieces = sorted(pieces, key=lambda g: g.bounds[:2])
    if not pieces:
        raise ValueError("На выбранном слое нет площадных объектов.")
    return {str(i): g for i, g in enumerate(pieces, 1)}


def decode_text(data):
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1251")


SEPARATORS = {"Табуляция": "\t", "Точка с запятой": ";", "Запятая": ",", "Пробелы": None}
FIELDS = ("Позиция", "Наименование", "X", "Y", "Угол", "Сторона", "Плата")
UNITS = {"мм": 1, "дюйм": 25.4, "mil": .0254, "мкм": .001}
PNP_SIDES = dict.fromkeys(('top', 'toplayer', 't', 'верх', 'f.cu', 'верхняя'), 'TOP')
PNP_SIDES.update(dict.fromkeys(('bottom', 'bottomlayer', 'bot', 'b', 'низ', 'b.cu', 'нижняя'), 'BOTTOM'))


def split_rows(text, separator):
    lines = [line for line in text.splitlines() if line.strip()]
    if separator:
        return [[v.strip() for v in row] for row in csv.reader(lines, delimiter=separator, skipinitialspace=True)]
    return [[v.strip('"') for v in re.findall(r'"[^"]*"|[^\s]+', line)] for line in lines]


def initial_columns(rows):
    defaults = [1, 5, 2, 3, 4, 0, 0]
    if not rows:
        return defaults, 0
    header = [re.sub(r'[^a-zа-я0-9]', '', s.casefold()) for s in rows[0]]
    aliases = (('ref', 'refdes', 'reference', 'designator', 'позиция', 'обозначение'),
               ('part', 'partno', 'partnumber', 'value', 'comment', 'наименование'),
               ('x', 'centerx', 'centerxmm', 'midx', 'posx', 'xmm'),
               ('y', 'centery', 'centerymm', 'midy', 'posy', 'ymm'),
               ('angle', 'rot', 'rotation', 'угол'), ('side', 'layer', 'сторона'),
               ('board', 'boardno', 'плата'))
    cols = [next((i+1 for i, name in enumerate(header) if name in options), 0) for options in aliases]
    return (cols, 1) if cols[0] and cols[2] and cols[3] else (defaults, 0)


def numeric(s):
    value = float(s.replace(",", "."))
    if not math.isfinite(value):
        raise ValueError("неконечное число")
    return value


def parse_pnp(rows, columns, skip, unit, invert, side, side_map=None):
    if not all(columns[i] > 0 for i in (0, 2, 3)) or len(set(c for c in columns if c)) != sum(bool(c) for c in columns):
        raise ValueError("Задайте разные столбцы для позиции, X, Y и остальных выбранных полей.")
    if not 0 <= skip < len(rows):
        raise ValueError("Проверьте число пропущенных строк.")
    sides = PNP_SIDES if side_map is None else PNP_SIDES | side_map
    result = {}
    for n, row in enumerate(rows[skip:], skip+1):
        try:
            ref, part, x, y, angle, layer, board = [row[c-1].strip() if c else '' for c in columns]
            if columns[5] and (layer or '' in sides):
                mapped = sides.get(layer.casefold())
                if mapped not in SIDES:
                    raise ValueError(f"назначьте TOP или BOTTOM для значения «{layer}»")
                layer = mapped
            if layer and side != BOTH and layer != side:
                continue
            layer = layer or ('TOP' if side == BOTH else side)
            key = f"{board}/{ref}" if board else ref
            if side == BOTH:
                key = f"{layer} · {key}"
            if not ref or key in result:
                raise ValueError(f"пустая или повторная позиция «{key}»")
            result[key] = dict(ref=ref, part=part, x=numeric(x)*unit, y=numeric(y)*unit,
                               angle=((numeric(angle) if angle else 0)*(-1 if invert else 1)) % 360,
                               side=layer, board=board, pins=[])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Строка {n}: {exc}. Проверьте разделитель и столбцы.") from exc
    if not result:
        raise ValueError("Для выбранной стороны нет позиций.")
    return result


@dataclass
class Board:
    pads: dict = field(default_factory=dict)
    parts: dict = field(default_factory=dict)
    matrix: tuple = IDENTITY
    layer: str = ""
    training_defaults: dict = field(default_factory=dict, repr=False)
    view_angle: float = 0.
    face_setup: dict | None = None
    zones_pdf: bytes = field(default=b'', repr=False)
    references: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.reindex()

    def reindex(self):
        self.keys = list(self.pads)
        self.tree = STRtree(list(self.pads.values()))
        self.mask_outlines = None

    def query(self, region):
        return [self.keys[i] for i in self.tree.query(region)]

    def datum_features(self, region):
        """Pick a complete pad or, inside a copper area, an individual hole."""
        click = region.geom_type == 'Point'
        def selected(geometry):
            return geometry.covers(region) if click else region.covers(geometry)

        nearby = [self.pads[key] for key in self.query(region)]
        pads = [pad for pad in nearby if selected(pad)]
        if pads:
            return pads
        holes = [Polygon(ring) for pad in nearby for poly in polygons(pad) for ring in poly.interiors]
        hits = [hole for hole in holes if selected(hole)]
        # At the centre of a via there can also be a larger copper clearance around it.
        return [min(hits, key=lambda g: g.area)] if click and hits else hits

    @classmethod
    def stack(cls, top, bottom, datums):
        projection = face_projection(top.view_angle, bottom.view_angle, datums)
        pnp = compose(inverse(top.matrix), compose(projection, bottom.matrix))
        pads = dict(top.pads)
        parts = dict(top.parts)
        for key, pad in bottom.pads.items():
            if BOTTOM_PIN + key in pads:
                raise ValueError("Конфликт обозначений площадок TOP и BOTTOM.")
            pads[BOTTOM_PIN + key] = affine_transform(pad, projection)
        for ref, part in bottom.parts.items():
            if BOTTOM_REF + ref in parts:
                raise ValueError("Конфликт обозначений позиций TOP и BOTTOM.")
            parts[BOTTOM_REF + ref] = projected_part(part, pnp, [BOTTOM_PIN + k for k in part['pins']])
        setup = dict(datums=dict(datums), bottom_layer=bottom.layer,
                     bottom_matrix=bottom.matrix, bottom_angle=bottom.view_angle)
        return cls(pads, parts, top.matrix, top.layer, view_angle=top.view_angle, face_setup=setup,
                   zones_pdf=top.zones_pdf or bottom.zones_pdf)

    def split_faces(self):
        """Recover each editable, face-on view. The saved pad geometry is stored only once."""
        setup = self.face_setup
        projection = inverse(face_projection(self.view_angle, setup['bottom_angle'], setup['datums']))
        matrix = tuple(setup['bottom_matrix'])
        pnp = compose(inverse(matrix), compose(projection, self.matrix))
        top_pads, top_parts, bottom_pads, bottom_parts = {}, {}, {}, {}
        for key, pad in self.pads.items():
            if key.startswith(BOTTOM_PIN):
                bottom_pads[key[len(BOTTOM_PIN):]] = affine_transform(pad, projection)
            else:
                top_pads[key] = pad
        for ref, part in self.parts.items():
            if ref.startswith(BOTTOM_REF):
                bottom_parts[ref[len(BOTTOM_REF):]] = projected_part(part, pnp,
                    [k.removeprefix(BOTTOM_PIN) for k in part['pins']])
            else:
                top_parts[ref] = part
        return {'TOP': Board(top_pads, top_parts, self.matrix, self.layer, view_angle=self.view_angle,
                             zones_pdf=self.zones_pdf),
                'BOTTOM': Board(bottom_pads, bottom_parts, matrix, setup['bottom_layer'],
                                view_angle=setup['bottom_angle'])}

    def rotate_gerber(self, degrees):
        if not self.pads or not math.isfinite(degrees):
            raise ValueError("Загрузите Gerber и укажите конечный угол поворота.")
        center = GeometryCollection(self.tree.geometries).centroid.coords[0]
        self.pads = {key: rotate(pad, degrees, origin=center) for key, pad in self.pads.items()}
        self.reindex()

    def mirror_gerber(self, horizontal):
        if not self.pads:
            raise ValueError("Сначала загрузите Gerber.")
        cx, cy = GeometryCollection(self.tree.geometries).centroid.coords[0]
        # Reflect in the rotated view, then map the result back to board coordinates.
        angle = math.radians(2 * self.view_angle)
        sign = -1 if horizontal else 1
        a, b = sign * math.cos(angle), -sign * math.sin(angle)
        matrix = (a, b, b, -a, cx - a*cx - b*cy, cy - b*cx + a*cy)
        self.pads = {key: affine_transform(pad, matrix) for key, pad in self.pads.items()}
        self.reindex()
        return matrix

    def center(self, ref):
        p = self.parts[ref]
        return xy(self.matrix, (p['x'], p['y']))

    def owners(self):
        return {pin: ref for ref, p in self.parts.items() for pin in p['pins']}

    def contact_side(self, ref):
        return self.parts[ref]['side'] if self.face_setup else None

    def placement_transform(self, source, target):
        sx, sy = self.center(source)
        tx, ty = self.center(target)
        orientation = self.matrix[0]*self.matrix[3] - self.matrix[1]*self.matrix[2]
        angle = math.radians(self.parts[target]['angle'] - self.parts[source]['angle'])
        c, s = math.cos(angle), math.sin(angle)*(1 if orientation > 0 else -1)
        return c, -s, s, c, tx-c*sx+s*sy, ty-s*sx-c*sy

    def match_pins(self, keys, matrix, taken=(), allowed=None):
        found = {}
        used = set()
        for k in keys:
            expected = affine_transform(self.pads[k], matrix)
            center = expected.centroid
            tol = max(.015, min(.12, math.sqrt(expected.area)*.15))
            candidates = []
            for cand in self.query(center.buffer(tol)):
                if self.face_setup and k.startswith(BOTTOM_PIN) != cand.startswith(BOTTOM_PIN):
                    continue
                if cand in taken or cand in used or (allowed is not None and cand not in allowed):
                    continue
                actual = self.pads[cand]
                ac = actual.centroid
                if ac.distance(center) <= tol:
                    aligned = translate(actual, center.x-ac.x, center.y-ac.y)
                    if aligned.symmetric_difference(expected).area <= expected.area*.15:
                        candidates.append(cand)
            if len(candidates) != 1:
                return {}
            found[k] = candidates[0]
            used.add(candidates[0])
        return found

    def bind(self, ref, keys, repeat=True):
        owners = self.owners()
        if not keys or any(k not in self.pads or k in owners for k in keys):
            raise ValueError("Выберите свободные площадки. Уже привязанные отмечены цветом.")
        src = self.parts[ref]
        if src['pins']:
            raise ValueError("У этой позиции уже есть привязка.")
        keys = sorted(set(keys), key=lambda k: (-self.pads[k].centroid.y, self.pads[k].centroid.x))
        src['pins'] = keys
        taken = set(owners) | set(keys)
        matched = [ref]
        skipped = []
        if not repeat or not src['part']:
            return matched, skipped
        footprint = union_all([self.pads[k] for k in keys]).envelope
        for name, target in self.parts.items():
            if target['pins'] or (target['side'], target['part']) != (src['side'], src['part']):
                continue
            matrix = self.placement_transform(ref, name)
            found = list(self.match_free_footprint(keys, matrix, taken, footprint).values())
            if found:
                target['pins'] = found
                taken.update(found)
                matched.append(name)
            else:
                skipped.append(name)
        return matched, skipped

    def match_free_footprint(self, keys, matrix, taken, footprint):
        found = self.match_pins(keys, matrix, taken)
        if not found:
            return {}
        region = affine_transform(footprint, matrix)
        inner = {k for k in self.query(region) if region.covers(self.pads[k].centroid)
                 and (not self.face_setup or k.startswith(BOTTOM_PIN) == keys[0].startswith(BOTTOM_PIN))}
        return found if inner.issubset(found.values()) else {}

    def to_dict(self, bound_only=False):
        linked = {p['ref'] for photo in self.references.get('photos', {}).values() for p in photo['positions']}
        parts = {k: v for k, v in self.parts.items() if v['pins'] or k in linked or not bound_only}
        used = self.owners()
        keep_mask = any(ref in linked and not part['pins'] for ref, part in parts.items())
        return dict(layer=self.layer, matrix=self.matrix, parts=parts, view_angle=self.view_angle,
                    **({'references': self.references} if self.references else {}),
                    **({'zones_pdf': base64.b64encode(self.zones_pdf).decode('ascii')} if self.zones_pdf else {}),
                    **({'face_setup': self.face_setup} if self.face_setup is not None else {}),
                    pads={k: mapping(v) for k, v in self.pads.items() if k in used or not bound_only or keep_mask})

    @classmethod
    def from_dict(cls, data):
        board = cls({k: shape(v) for k, v in data['pads'].items()}, data['parts'],
                    tuple(data['matrix']), data['layer'], view_angle=float(data.get('view_angle', 0)),
                    face_setup=data.get('face_setup'), zones_pdf=base64.b64decode(data.get('zones_pdf', ''), validate=True))
        if not math.isfinite(board.view_angle):
            raise ValueError("Недопустимый угол вида карты.")
        board.references = data.get('references', {})
        for photo in board.references.get('photos', {}).values():
            for position in photo['positions']:
                bounds = position.get('bounds')
                if (position['ref'] and position['ref'] not in board.parts or
                    bounds is not None and not (len(bounds) == 4 and 0 <= bounds[0] < bounds[2] <= 1
                                                and 0 <= bounds[1] < bounds[3] <= 1)):
                    raise ValueError('Некорректная привязка эталона.')
        inverse(board.matrix)
        if board.face_setup is not None:
            setup = board.face_setup
            if (not isinstance(setup, dict) or not isinstance(setup.get('bottom_layer'), str)
                    or not math.isfinite(setup['bottom_angle']) or set(setup['datums']) != set(SIDES)
                    or not all(p is None or len(p) == 2 and all(map(math.isfinite, p))
                               for p in setup['datums'].values())
                    or not all(map(math.isfinite, setup['bottom_matrix']))):
                raise ValueError("Некорректная привязка сторон платы.")
            inverse(setup['bottom_matrix'])
        counts = Counter(pin for p in board.parts.values() for pin in p['pins'])
        if any(k not in board.pads or count != 1 for k, count in counts.items()):
            raise ValueError("Нарушена связь позиций и площадок в карте.")
        for ref in board.parts:
            if not all(math.isfinite(v) for v in (*board.center(ref), board.parts[ref]['angle'])):
                raise ValueError("Недопустимые координаты в карте.")
        return board
