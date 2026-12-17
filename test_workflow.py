# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Исполняемая проверка CAD → обучение → повторное открытие → измерение."""

import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.geometry import Point, box, mapping

from cad import BOTH, BOTTOM_PIN, BOTTOM_REF, Board, compose, initial_columns, parse_pnp, read_gerber, similarity, split_rows, xy
from geometry_storage import pack_polygons, unpack_polygons
from inspection import (checked_polygon, checked_rule, inspect_frame, load_document, load_image,
                        make_frame, reference_image, save_document)


GERBER = '''%FSLAX24Y24*%
%MOMM*%
%ADD10R,1.0X2.0*%
%ADD11R,2.0X1.0*%
D10*
X010000Y030000D03*
X030000Y030000D03*
D11*
X080000Y020000D03*
X080000Y040000D03*
X140000Y020000D03*
M02*'''
PNP = '''Ref;Part;X;Y;Angle;Side
Q1;"Part A";2;3;0;TOP
Q2;"Part A";8;3;90;TOP
Q3;"Part A";14;3;90;TOP
Q4;"Part A";2;3;0;BOTTOM'''


def example():
    rows = split_rows(PNP, ';')
    cols, skip = initial_columns(rows)
    b = Board(read_gerber(GERBER), parse_pnp(rows, cols, skip, 1, False, 'TOP'))
    keys = b.query(box(0, 1.5, 4, 4.5))
    matches, skipped = b.bind('Q1', keys)
    assert matches == ['Q1', 'Q2'] and skipped == ['Q3']
    return b


class Workflow(unittest.TestCase):
    def test_gerber_dark_clear_order_and_holes(self):
        pads = read_gerber("""%FSLAX24Y24*%
%MOMM*%
%ADD10R,4X4*%
%ADD11R,2X2*%
%ADD12R,1X1*%
D10*X000000Y000000D03*X020000Y000000D03*
%LPC*%
D11*X000000Y000000D03*
%LPD*%
D12*X000000Y000000D03*
M02*""")
        self.assertTrue(pads['1'].equals(box(-2, -2, 4, 2).difference(box(-1, -1, 1, 1))))
        self.assertTrue(pads['2'].equals(box(-.5, -.5, .5, .5)))

    def test_two_faces_on_one_top_exposure(self):
        from contacts import ContactImage
        from training import exclusions
        rows = split_rows('Ref;X;Y;Angle;Side\nU1;13;20;0;TOP\nU1;9;7;35;BOT', ';')
        cols, skip = initial_columns(rows)
        parts = parse_pnp(rows, cols, skip, 1, False, BOTH)
        top, bottom = [Board({'1': box(x-.6, y-.4, x+.6, y+.4)},
                              {'U1': dict(parts[f'{side} · U1'], pins=['1'])}, layer=side)
                       for side, x, y in [('TOP', 13, 20), ('BOTTOM', 9, 7)]]
        datums = {'TOP': (11, 23), 'BOTTOM': (7, 4)}
        board = Board.stack(top, bottom, datums)
        self.assertEqual(board.center(BOTTOM_REF+'U1'), (13, 20))
        self.assertAlmostEqual(board.parts[BOTTOM_REF+'U1']['angle'], 325)
        self.assertTrue(board.pads['1'].equals_exact(board.pads[BOTTOM_PIN+'1'], 1e-10, normalize=True))
        self.assertEqual(board.owners(), {'1':'U1', BOTTOM_PIN+'1':BOTTOM_REF+'U1'})
        pixels = np.full((100, 100), 185, dtype=np.uint8)
        pixels[46:55, 44:57] = 65
        img = Image.fromarray(pixels)
        matrix = (10, 0, 0, -10, -80, 250)
        frame = make_frame('01.png', img, dict(kind='8bit'), matrix, [])
        frame['targets'] = list(board.parts)
        frame['rules'] = {key: checked_rule(110, 15, 20) for key in board.pads}
        for face, key in [('TOP','1'), ('BOTTOM',BOTTOM_PIN+'1')]:
            layout = ContactImage(board, frame, np.asarray(img), matrix, exclusions(frame, None), face)
            self.assertEqual(set(layout.pads), {key})
            self.assertFalse(layout.collisions)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'two.recipe.json'
            save_document(path, board, [frame])
            saved, frames = load_document(path)
            self.assertEqual(len(frames), 1)
            measured = inspect_frame(saved, frames[0], img, img, matrix)
            self.assertEqual({row['ref']: row['status'] for row in measured},
                             {'U1': 'В допуске', BOTTOM_REF+'U1': 'В допуске'})
            self.assertEqual(saved.owners(), board.owners())
            faces = saved.split_faces()
            np.testing.assert_allclose(faces['BOTTOM'].center('U1'), (9, 7))
            self.assertEqual(faces['BOTTOM'].parts['U1']['pins'], ['1'])

    def test_two_independent_face_rotations_and_pnp_origins(self):
        from cad import face_projection
        top, bottom = example(), example()
        for part in bottom.parts.values():
            part['side'] = 'BOTTOM'
        top.view_angle, bottom.view_angle = 30, 90
        top.matrix, bottom.matrix = (1, 0, 0, 1, 2, 4), (0, -1, 1, 0, 7, 8)
        marks = {'TOP': (17, 20), 'BOTTOM': (4, 6)}
        projection = face_projection(top.view_angle, bottom.view_angle, marks)
        np.testing.assert_allclose(xy(projection, marks['BOTTOM']), marks['TOP'])
        angle = np.radians(30)
        # In a 90° BOTTOM view, +native X points up. It must point down in the 30° TOP view.
        np.testing.assert_allclose(xy(projection, (5, 6)), (17-np.sin(angle), 20-np.cos(angle)))
        board = Board.stack(top, bottom, marks)
        restored = Board.from_dict(board.to_dict()).split_faces()['BOTTOM']
        for key, pad in bottom.pads.items():
            self.assertLess(pad.hausdorff_distance(restored.pads[key]), 1e-10)
        for key, part in bottom.parts.items():
            np.testing.assert_allclose(restored.center(key), bottom.center(key))
            self.assertAlmostEqual((restored.parts[key]['angle'] - part['angle'] + 180) % 360, 180)

    def test_lossless_contour_storage(self):
        ring = Point(123.456789012345, -0.001).buffer(2, quad_segs=64)
        polygon = ring.difference(ring.buffer(-0.1))
        items = json.loads(json.dumps({'pin': dict(basis='signature', shape=mapping(polygon))}))
        packed = pack_polygons(items, variants=True)
        self.assertIsInstance(packed, list)
        self.assertEqual(unpack_polygons(packed, variants=True), items)
        packed[0]['pin']['shape'][0] += 1
        with self.assertRaises(ValueError):
            unpack_polygons(packed, variants=True)

    def test_compose_and_register(self):
        src = [(2, 2), (7, 5), (1, 8)]
        known = (2, 1, 1, -2, 22, 55)
        dst = [xy(known, p) for p in src]
        fitted, error = similarity(src, dst)
        self.assertLess(error, 1e-8)
        np.testing.assert_allclose(fitted, known, atol=1e-9)
        mirrored, _ = similarity(src[:2], dst[:2], mirror=True)
        np.testing.assert_allclose(mirrored, known, atol=1e-9)
        with self.assertRaises(ValueError):
            similarity([(0, 0), (1, 0), (2, 0)], src)

    def test_mask_clear_and_restore(self):
        data = "%FSLAX24Y24*%%MOMM*%%ADD10R,4X4*%%ADD11C,2*%D10*X0Y0D03*%LPC*%D11*X0Y0D03*M02*"
        pad, = read_gerber(data).values()
        self.assertEqual(len(pad.interiors), 1)
        self.assertAlmostEqual(pad.area, 16-np.pi, places=2)

    def test_transfer_recipe_and_image(self):
        b = example()
        m = (10, 0, 0, -10, 5, 80)
        data = np.full((100, 170), 205, dtype=np.uint8)
        data[40:60, 10:20] = 32
        data[40:60, 30:40] = 35
        ref = Image.fromarray(data)
        frame = make_frame('Кадр 1', ref, dict(kind='8bit'), m, [])
        frame['targets'] = ['Q1', 'Q2']
        pins = b.parts['Q1']['pins']
        frame['rules'] = {k: checked_rule(120, 10, 20) for k in pins}
        frame['groups'] = dict.fromkeys(pins, 'A')
        # Keep the upper half of the left pad outside the inspection.
        frame['ignore'] = [checked_polygon([(.4, 3), (1.6, 3), (1.6, 4.1), (.4, 4.1)])]
        frame['outlines'][pins[0]] = checked_polygon(list(b.pads[pins[0]].exterior.coords))
        with tempfile.TemporaryDirectory() as dest:
            root = Path(dest)
            save_document(root/'map.json', b, bound_only=True)
            subset, frames = load_document(root/'map.json')
            self.assertEqual(set(subset.parts), {'Q1', 'Q2'})
            self.assertEqual((len(subset.pads), frames), (4, []))
            save_document(root/'recipe.json', b, [frame])
            b, (frame,) = load_document(root/'recipe.json')
            ref = reference_image(frame)
            sample = np.array(ref)
            sample[40:50, 10:20] = 255
            sample[40:60, 30:40] = 220
            # The next board has also moved +7 columns and +3 rows.
            shifted = Image.fromarray(np.roll(sample, (3, 7), axis=(0, 1)))
            transform = compose((1, 0, 0, 1, 7, 3), m)
            result = inspect_frame(b, frame, ref, shifted, transform)
            by_x = {round(b.pads[r['pin']].centroid.x): r for r in result if r['ref'] == 'Q1'}
            self.assertEqual(by_x[1]['status'], 'В допуске')
            self.assertEqual(by_x[3]['status'], 'Отклонение')
            self.assertEqual(by_x[3]['group'], 'A')
            self.assertEqual([r['status'] for r in result if r['ref'] == 'Q2'], ['Не обучена']*2)
            outside = inspect_frame(b, frame, ref, shifted, compose((1, 0, 0, 1, 200, 0), m))
            self.assertEqual(outside[0]['status'], 'Пропущена')
            frame['ignore'].append(checked_polygon([(0, 0), (5, 0), (5, 5), (0, 5)]))
            self.assertEqual(inspect_frame(b, frame, ref, shifted, transform)[0]['status'], 'Исключена')

    def test_16bit_reference_window(self):
        with tempfile.TemporaryDirectory() as dest:
            p = Path(dest)/'снимок.tif'
            data = np.arange(256, dtype=np.uint16).reshape(16, 16)*10
            Image.fromarray(data).save(p)
            ref, levels = load_image(p)
            Image.fromarray(data+120).save(p)
            sample, reused = load_image(p, levels)
            self.assertEqual(reused, levels)
            self.assertGreater(sample.getpixel((8, 8)), ref.getpixel((8, 8)))


if __name__ == '__main__':
    unittest.main()
