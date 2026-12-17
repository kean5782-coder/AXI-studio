# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Lossless storage of large tables of trained polygons in recipe JSON."""

import base64
import zlib

import numpy as np
from shapely.geometry import Polygon, shape


class ContourCoordinates(tuple):
    """Immutable, JSON-serializable rings shared by editor and inspection snapshots."""

    def __new__(cls, rings, geometry):
        coords = super().__new__(cls, (tuple(map(tuple, ring)) for ring in rings))
        coords.geometry = geometry
        return coords

    def __deepcopy__(self, memo):
        return self


def polygon_geometry(polygon):
    coords = polygon.get('coordinates')
    if polygon.get('type') == 'Polygon' and isinstance(coords, (list, tuple)) and coords:
        if isinstance(coords, ContourCoordinates):
            return coords.geometry
        return Polygon(np.asarray(coords[0], dtype=float), [np.asarray(hole, dtype=float) for hole in coords[1:]])
    return shape(polygon)


def freeze_polygon(polygon, geometry):
    if polygon.get('type') == 'Polygon' and not isinstance(polygon['coordinates'], ContourCoordinates):
        polygon['coordinates'] = ContourCoordinates(polygon['coordinates'], geometry)


def pack_polygons(items, variants=False):
    records, rings = {}, []
    for key, item in items.items():
        geometry = item['shape'] if variants else item
        if geometry.keys() != {'type', 'coordinates'} or geometry['type'] != 'Polygon':
            return items
        lengths = []
        for ring in geometry['coordinates']:
            points = np.asarray(ring)
            if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in 'ifu':
                return items
            if points.dtype.kind in 'iu' and (points.min() < -(2**53) or points.max() > 2**53):
                return items
            lengths.append(len(points))
            rings.append(points.astype('<f8', copy=False))
        records[key] = dict(item, shape=lengths) if variants else lengths
    if sum(ring.nbytes for ring in rings) < 4096:
        return items
    # Each vertex is two unrounded little-endian doubles. Group like byte positions
    # before DEFLATE so neighbouring coordinates compress well.
    vertices = np.concatenate(rings)
    if not np.isfinite(vertices).all():
        raise ValueError('В контуре есть неопределённые координаты.')
    byte_planes = vertices.view('uint8').reshape(-1, 16).T
    payload = zlib.compress(byte_planes.tobytes(), 4)
    return [records, base64.b64encode(payload).decode('ascii')]


def unpack_polygons(items, variants=False):
    if isinstance(items, dict):
        return items
    try:
        records, encoded = items
        raw = zlib.decompress(base64.b64decode(encoded, validate=True))
        vertices = np.frombuffer(raw, 'uint8').reshape(16, -1).T.copy().view('<f8').reshape(-1, 2)
        if not np.isfinite(vertices).all():
            raise ValueError('В контуре есть неопределённые координаты.')
        pos = 0
        restored = {}
        for key, item in records.items():
            rings = []
            lengths = item['shape'] if variants else item
            for length in lengths:
                if type(length) is not int or length < 0 or pos+length > len(vertices):
                    raise ValueError('Некорректная длина контура.')
                rings.append(vertices[pos:pos+length].tolist())
                pos += length
            polygon = dict(type='Polygon', coordinates=rings)
            restored[key] = dict(item, shape=polygon) if variants else polygon
        if pos != len(vertices):
            raise ValueError('Лишние координаты в таблице.')
        return restored
    except (ValueError, TypeError, AttributeError, KeyError, zlib.error) as error:
        raise ValueError('Повреждена упакованная геометрия программы.') from error


def convert_tables(document, convert):
    board = document['board']
    result = dict(document, board=dict(board, pads=convert(board['pads'])), frames=[])
    for frame in document['frames']:
        copy = dict(frame, outlines=convert(frame['outlines']))
        if 'examples' in frame:
            copy['examples'] = [dict(e, contours=convert(e['contours'], variants=True)) for e in frame['examples']]
        result['frames'].append(copy)
    return result
