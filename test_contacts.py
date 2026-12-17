# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Проверка чисел на известных фигурах и локальности переноса обучения."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform, translate
from shapely.geometry import Point, Polygon, box, mapping, shape

from cad import Board, IDENTITY
from contacts import contact_rule
from contour_masks import ContourBank
from inspection import inspect_frame, load_document, make_frame, save_document
from photo_training import BACKGROUND, CUT, SOLDER, VOID, PhotoContact
from test_workflow import example
from training import (add_pad, apply_component_group, apply_defaults, apply_pad_group, numbered_pins,
                      pad_dimensions, pad_geometry, remove_pads, set_pad_dimensions)


def inspect(values, geom=None, neighbor=None, ignore=(), **settings):
    pads = {'a': box(20, 20, 40, 40) if geom is None else geom}
    if neighbor is not None:
        pads['b'] = neighbor
    board = Board(pads, {'U1': dict(part='BGA', side='TOP', x=30, y=30, angle=0, pins=list(pads))})
    image = Image.fromarray(values)
    frame = make_frame('эталон', image, dict(kind='8bit'), IDENTITY, [])
    frame['targets'] = ['U1']
    frame['rules'] = {k: contact_rule(**settings) for k in pads}
    frame['local_ignore']['U1'] = [mapping(g) for g in ignore]
    return inspect_frame(board, frame, image, image, IDENTITY)


class Measurements(unittest.TestCase):
    def test_batch_contour_masks_match_pixel_centres_with_holes_edges_and_clipping(self):
        outer = [(10,10), (28,10), (28,24), (19,24), (19,29), (10,29)]
        shapes = [Polygon(outer, holes=[[(12,12), (16,12), (16,17), (12,17)]]),
                  box(11.5,12.5,23.5,24.5), Polygon([(11.5,11.5),(26.5,26.5),(11.5,26.5)]),
                  Point(19,19).buffer(8), box(18,17,19,18)]
        bank = ContourBank(shapes)
        ignore = np.zeros((55,60), bool)
        ignore[15:20,13:22] = True
        poses = [IDENTITY, (1,0,0,1,1.e-13,-1.e-13), (1,0,0,1,-15,0)]
        rng = np.random.default_rng(42)
        for _ in range(35):
            a,b,d,e = rng.uniform(-.4,.4,4)
            poses.append((1+a,b,d,1+e,5,5))
        for pose in poses:
            measured = list(bank.masks(pose,ignore))
            expected = list(bank.individual(pose,ignore))
            self.assertEqual(len(measured), len(expected))
            for (i,l,t,mask,area), (j,x,y,target,count) in zip(measured,expected):
                self.assertEqual((i,l,t,area), (j,x,y,count))
                np.testing.assert_array_equal(mask, target)

    def setUp(self):
        self.values = np.full((80, 100), 220, np.uint8)
        self.values[20:40, 20:40] = 40

    def test_default_and_overfill(self):
        row, = inspect(self.values)
        self.assertEqual(row['status'], 'В допуске')
        self.assertEqual([row[k] for k in ('overlap','void','fill','shift','bridge')], [100,0,100,0,0])
        self.values[20:40, 40:41] = 40
        row, = inspect(self.values)
        self.assertEqual((row['fill'], row['status']), (105, 'В допуске'))
        self.values[20:40, 41:42] = 40
        row, = inspect(self.values)
        self.assertEqual((row['fill'], row['reasons']), (110, ['Заполнение']))
        self.assertAlmostEqual(row['overlap'], 100/1.1)
        self.assertEqual(inspect(self.values, fill_max=110)[0]['status'], 'В допуске')

    def test_void_and_underfill_are_distinct(self):
        self.values[24:36, 25:35] = 210
        row, = inspect(self.values)
        self.assertEqual((row['void'], row['fill'], row['overlap'], row['status']), (30,70,100,'В допуске'))
        self.assertTrue(row['observed'] and row['cavities'])
        self.assertEqual(inspect(self.values, void_max=29)[0]['reasons'], ['Пустоты'])
        self.assertEqual(inspect(self.values, fill_min=71)[0]['reasons'], ['Заполнение'])
        self.values[24:36, 25:35] = 115
        self.assertEqual(inspect(self.values)[0]['void'], 0)
        self.assertEqual(inspect(self.values, void_threshold=110)[0]['void'], 30)
        self.values[20:36, 25:35] = 220
        row, = inspect(self.values)
        self.assertEqual(row['void'], 0)
        self.assertLess(row['fill'], 70)
        self.assertFalse(row['cavities'])

    def test_largest_void_and_minimum_area(self):
        self.values[22:26,22:26] = 220
        self.values[32:34,32:34] = 220
        row, = inspect(self.values, single_void_max=4)
        self.assertEqual((row['void'],row['max_void'],row['void_count'],row['status']),(5,4,2,'В допуске'))
        row, = inspect(self.values, single_void_max=3.99,min_void_pixels=5)
        self.assertEqual((row['void'],row['max_void'],row['void_count'],row['reasons']),
                         (4,4,1,['Крупнейшая пустота']))
        row, = inspect(self.values, min_void_pixels=17)
        self.assertEqual((row['void'], row['max_void'],row['void_count']),(0,0,0))
        with self.assertRaises(ValueError):
            contact_rule(min_void_pixels=0)

    def test_numeric_pad_dimensions(self):
        poly = box(20,20,40,30).difference(box(21,22,23,24))
        fitted = set_pad_dimensions(poly, -12.3, 78, 11, 3.25, 42)
        np.testing.assert_allclose(pad_dimensions(fitted), (-12.3,78,11,3.25,42),atol=1e-8)
        self.assertEqual(len(fitted.interiors),1)
        self.assertAlmostEqual(fitted.area,poly.area*11*3.25/(20*10))

    def test_overlap_and_displacement(self):
        self.values[:] = 220
        self.values[20:40, 26:46] = 40
        row, = inspect(self.values)
        self.assertEqual(row['shift'], 30)
        self.assertAlmostEqual(row['overlap'], 100*14/26)
        self.assertEqual(row['reasons'], ['Совпадение контура'])
        self.assertEqual(inspect(self.values, overlap_min=50, shift_max=29)[0]['reasons'], ['Смещение'])
        self.assertEqual(inspect(self.values, overlap_min=50)[0]['status'], 'В допуске')
        self.values[:] = 220
        self.values[20:40, 20:34] = 40
        self.assertEqual(inspect(self.values)[0]['status'], 'В допуске')
        self.assertEqual(inspect(self.values, overlap_min=70.1)[0]['reasons'], ['Совпадение контура'])

    def test_bridges_and_exclusion(self):
        self.values[20:40, 50:70] = 40
        other = box(50,20,70,40)
        a,b = inspect(self.values, neighbor=other)
        self.assertEqual((a['bridge'], b['bridge']), (0,0))
        self.values[29:30, 40:50] = 40
        a,b = inspect(self.values, neighbor=other)
        self.assertEqual((a['reasons'], b['reasons']), (['Перемычка'], ['Перемычка']))
        self.assertEqual((a['connected'], b['connected']), (['U1/2'], ['U1/1']))
        self.assertEqual(a['bridge'], 100)
        self.assertEqual(inspect(self.values, neighbor=other, bridge_max=100)[0]['status'], 'В допуске')
        a, b = inspect(self.values, neighbor=other, ignore=[box(43,27,47,32)])
        self.assertEqual((a['bridge'], b['bridge']), (0,0))

    def test_roundness_independent_of_void(self):
        yy, xx = np.indices(self.values.shape) + .5
        disk = (xx-30)**2 + (yy-30)**2 <= 15**2
        self.values[:] = 220
        self.values[disk] = 40
        geom = Point(30, 30).buffer(15, quad_segs=64)
        row, = inspect(self.values, geom, bga=True)
        self.assertGreater(row['roundness'], 80)
        self.assertEqual(row['status'], 'В допуске')
        self.values[28:32,28:32] = 220
        self.assertAlmostEqual(inspect(self.values, geom, bga=True)[0]['roundness'], row['roundness'])
        self.values[:] = 220
        self.values[23:31,17:55] = 40
        geom = box(17,23,55,31)
        row, = inspect(self.values, geom, bga=True)
        self.assertLess(row['roundness'], 70)
        self.assertEqual(row['reasons'], ['Округлость BGA'])
        self.assertEqual(inspect(self.values, geom, bga=True, round_min=row['roundness'])[0]['status'], 'В допуске')
        self.assertEqual(inspect(self.values, geom, bga=False)[0]['status'], 'В допуске')

    def test_unmeasurable_and_absent(self):
        self.assertEqual(inspect(self.values, box(10,10,11,12))[0]['status'], 'Мало пикселей (эталон)')
        self.assertEqual(inspect(self.values, ignore=[box(19,19,41,41)])[0]['status'], 'Исключена')
        self.assertEqual(inspect(self.values, neighbor=box(30,30,46,46))[0]['status'], 'Пересечение площадок')
        self.values[:] = 220
        row, = inspect(self.values)
        self.assertEqual((row['status'], row['fill'], row['roundness']), ('Отклонение',0,None))
        self.values[:40,20:40] = 40
        self.assertEqual(inspect(self.values)[0]['status'], 'Досмотр')
        for settings in [dict(round_min=101), dict(overlap_min=float('nan')), dict(fill_min=106), dict(threshold=128.5)]:
            with self.assertRaises(ValueError):
                contact_rule(**settings)


class LocalTraining(unittest.TestCase):
    def test_copy_one_pad_to_its_group(self):
        pads = dict(a=box(10,10,14,22),b=box(30,20,42,24),c=box(80,10,84,22),d=box(30,60,42,64))
        parts = {'U1':dict(part='ASIC',side='TOP',x=30,y=30,angle=0,pins=['a','b','c']),
                 'U2':dict(part='ASIC',side='TOP',x=30,y=60,angle=0,pins=['d'])}
        board = Board(pads, parts)
        frame = make_frame('плата', Image.new('L',(100,100)), dict(kind='8bit'), IDENTITY, [])
        frame['groups'] = dict(a='1',b='1',c='2',d='1')
        frame['outlines']['a'] = mapping(box(11, 10, 17, 20))
        frame['outlines']['b'] = mapping(translate(pads['b'], 1, 3))
        center = pad_geometry(board,frame,'b').centroid
        frame['targets'] = ['U1','U2']
        frame['rules'] = {'a':contact_rule(bga=True, round_min=88, void_contrast=22),
                          'b':contact_rule(shift_max=55, void_contrast=10),'d':contact_rule(bga=True)}
        old = deepcopy(frame)
        with self.assertRaises(ValueError):
            apply_pad_group(board,frame,'U1','c','1',contour=True,voids=True)
        self.assertEqual(frame,old)
        self.assertEqual(apply_pad_group(board,frame,'U1','a','1',contour=True), ['b'])
        geom = pad_geometry(board,frame,'b')
        self.assertLess(geom.centroid.distance(center), 1e-9)
        l,t,r,b = geom.bounds
        self.assertAlmostEqual(r-l,10)
        self.assertAlmostEqual(b-t,6)
        self.assertEqual(frame['rules'],old['rules'])
        self.assertEqual(apply_pad_group(board,frame,'U1','a','1',voids=True), ['b'])
        self.assertEqual((frame['rules']['b']['void_contrast'],frame['rules']['b']['shift_max']),(22,55))
        apply_pad_group(board,frame,'U1','a','1',rule=contact_rule(bga=True,round_min=89))
        self.assertEqual(frame['rules']['b']['round_min'],89)
        self.assertEqual(frame['rules']['b']['void_contrast'],22)
        self.assertEqual(frame['rules']['d'],old['rules']['d'])
        self.assertEqual(set(frame['outlines']),{'a','b'})
        self.assertEqual(frame['groups'],old['groups'])
        self.assertTrue(board.pads['a'].equals(box(10,10,14,22)))
        frame['rules']['b']['shift_max'] = 18.
        apply_pad_group(board,frame,'U1','a','1',rule={'bga':True,'round_min':73})
        self.assertEqual((frame['rules']['b']['round_min'],frame['rules']['b']['shift_max']),(73,18))

    def test_learn_on_image_then_inspect_another_position_and_brightness(self):
        board = Board(dict(a=box(20,20,40,40)), {'U':dict(x=30,y=30,part='BGA',side='TOP',angle=0,pins=['a'])})
        photo = np.full((70,65),220,np.uint8)
        photo[20:40,20:42] = 54
        photo[24:28,23:28] = 95
        image = Image.fromarray(photo)
        frame = make_frame('образец', image, dict(kind='8bit'), IDENTITY, [])
        rule = contact_rule(void_max=6,fill_max=120,bga=True)
        learn = PhotoContact(board,frame,'U','a',image,IDENTITY,rule)
        def mark(typ,a,b=None):
            xoff,yoff = map(int,learn.matrix[-2:])
            a,b = a, (b or a)
            learn.paint((a[0]+xoff,a[1]+yoff),(b[0]+xoff,b[1]+yoff),typ,1)
            learn.update()
        mark(VOID,(24,25))
        with self.assertRaises(ValueError):
            learn.result()
        mark(SOLDER,(29,31),(35,31))
        fitted, outline, learned_void = learn.result()
        self.assertIsNone(outline)
        self.assertTrue(learned_void)
        self.assertEqual(fitted['threshold'],rule['threshold'])
        self.assertEqual(learn.cavities.sum(),20)
        mark(BACKGROUND,(43,30),(45,30))
        fitted, outline, _ = learn.result()
        self.assertEqual(shape(outline).bounds, (20,20,42,40))
        self.assertEqual(shape(outline).area, 440)
        mark(CUT,(20,20),(25,20))
        _, corrected, _ = learn.result()
        self.assertLess(shape(corrected).area,440)
        self.assertGreater(shape(corrected).area,420)
        learn.shape_kind = 'Круг'
        learn.update()
        _, disk, _ = learn.result()
        l,t,r,b = shape(disk).bounds
        self.assertAlmostEqual(r-l,b-t,places=8)
        self.assertAlmostEqual(shape(disk).area,learn.outline.sum(),delta=.2)
        learn.shape_kind = 'Прямоугольник'
        learn.update()
        self.assertEqual(len(shape(learn.result()[1]).exterior.coords),5)
        self.assertTrue(board.pads['a'].equals(box(20,20,40,40)))
        frame['targets'] = ['U']
        frame['rules']['a'] = fitted
        frame['outlines']['a'] = outline
        probe = np.full_like(photo,235)
        probe[20:40,20:42] = 75
        probe[33:38,31:38] = 116
        row, = inspect_frame(board,frame,image,Image.fromarray(probe),IDENTITY)
        self.assertAlmostEqual(row['void'],100*35/440)
        self.assertIn('Пустоты',row['reasons'])
        self.assertGreater(row['void_level'], learn.level+20)
        self.assertTrue(row['cavities'])
        self.assertGreater(min(p[0] for p in row['cavities'][0]),30)
        probe[33:38,31:38] = 75
        self.assertEqual(inspect_frame(board,frame,image,Image.fromarray(probe),IDENTITY)[0]['void'],0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'площадки.json'
            save_document(path,board,[frame])
            rebuilt,(saved,) = load_document(path)
            self.assertEqual(saved['rules']['a'],fitted)
            self.assertEqual(pad_geometry(rebuilt,saved,'a').area,440)

    def test_pnp_positions_bound_only_during_training(self):
        board = example()
        board.parts['Q2']['pins'] = []
        image = Image.new('L', (170,100))
        f = make_frame('обе', image, dict(kind='8bit'), (10,0,0,-10,5,80), [])
        one,two = board.parts['Q1']['pins']
        f['targets'] = ['Q1']
        f['rules'][one] = contact_rule()
        remove_pads(board, f, 'Q1', [two])
        self.assertEqual(apply_component_group(board,[f],f,'Q1'), (['Q2'],1,['Q3']))
        (_,clone), = numbered_pins(board, f, 'Q2')
        self.assertFalse(board.parts['Q2']['pins'])
        self.assertEqual(len(f['bindings']['Q2']), 2)
        self.assertEqual(f['rules'][clone], f['rules'][one])
        source_center = affine_transform(board.pads[one],board.placement_transform('Q1','Q2')).centroid
        self.assertLess(pad_geometry(board,f,clone).centroid.distance(source_center),1e-8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'обучение.json'
            save_document(path,board,[f])
            board, (f,) = load_document(path)
            self.assertIn(clone,f['bindings']['Q2'])
        self.assertEqual(apply_component_group(board,[f],f,'Q2'), (['Q1'],1,['Q3']))
        self.assertEqual(len(numbered_pins(board, f, 'Q1')), 1)
        self.assertEqual(len(board.parts['Q1']['pins']), 2)

    def test_rotated_copy_keeps_map_and_local_edits(self):
        board = example()
        board.parts['Q2']['pins'].reverse()  # Independent binding can produce a different numbering.
        base = deepcopy(board.to_dict())
        matrix = (10,0,0,-10,5,80)
        image = Image.new('L', (170,100), 200)
        frame = make_frame('обе позиции', image, dict(kind='8bit'), matrix, [])
        future = make_frame('новый кадр', image, dict(kind='8bit'), matrix, [])
        outside = make_frame('другая область', image, dict(kind='8bit'), (10,0,0,-10,400,400), [])
        one, two = board.parts['Q1']['pins']
        turn = board.placement_transform('Q1', 'Q2')
        correspondence = board.match_pins([one,two], turn, allowed=set(board.parts['Q2']['pins']))
        dest_one, dest_two = correspondence[one], correspondence[two]
        edited = translate(board.pads[one], .3, -.15)
        frame['outlines'][one] = mapping(edited)
        frame['local_ignore']['Q1'] = [mapping(box(2.2,2.7,2.5,3.1))]
        manual = add_pad(frame, 'Q1', mapping(box(1.7,1,2.1,1.6)))
        remove_pads(board, frame, 'Q1', [two])
        self.assertEqual(numbered_pins(board, frame, 'Q1'), [(1,one),(3,manual)])
        self.assertEqual([k for _,k in numbered_pins(board,frame,'Q2')], board.parts['Q2']['pins'])
        self.assertTrue(pad_geometry(board, frame, dest_one).equals(board.pads[dest_one]))
        frame['targets'] = ['Q1']
        frame['groups'][manual] = 'Шары'
        frame['rules'][manual] = contact_rule(bga=True, round_min=81.)
        frame['rules'][one] = contact_rule(shift_max=15.)
        self.assertEqual(apply_component_group(board, [frame,outside], frame, 'Q1'), (['Q2'],1,['Q3']))
        clone, = frame['added']['Q2']
        self.assertNotEqual(clone, manual)
        self.assertEqual(frame['rules'][clone], frame['rules'][manual])
        self.assertEqual(frame['rules'][dest_one]['shift_max'], 15)
        self.assertEqual(frame['groups'][clone], 'Шары')
        self.assertTrue(pad_geometry(board,frame,dest_one).equals_exact(affine_transform(edited,turn), 1e-9))
        self.assertTrue(shape(frame['local_ignore']['Q2'][0]).equals_exact(
            affine_transform(shape(frame['local_ignore']['Q1'][0]), turn), 1e-9))
        self.assertIn(dest_two, frame['removed'])
        self.assertFalse(outside['targets'])
        self.assertEqual(board.to_dict(), base)
        self.assertEqual(apply_defaults(board,future), 2)
        frame['rules'][clone]['round_min'] = 55
        self.assertEqual(frame['rules'][manual]['round_min'], 81)
        self.assertEqual(future['rules'][clone]['round_min'], 81)
        self.assertEqual(apply_defaults(board,frame), 0)
        self.assertEqual(frame['rules'][clone]['round_min'], 55)
        apply_component_group(board, [frame,outside],frame,'Q1')
        self.assertEqual(frame['added']['Q2'], [clone])
        self.assertEqual(frame['rules'][clone]['round_min'], 81)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'цикл.json'
            save_document(path,board,[frame,outside])
            loaded, frames = load_document(path)
            self.assertEqual(frames[0]['rules'],frame['rules'])
            self.assertTrue(pad_geometry(loaded,frames[0],clone).equals(pad_geometry(board,frame,clone)))
            self.assertEqual(loaded.training_defaults['Q2']['rules'],board.training_defaults['Q2']['rules'])
            save_document(path, board)
            doc = json.loads(path.read_text(encoding='utf8'))
            self.assertNotIn('component_defaults', doc)
            self.assertNotIn(manual, doc['board']['pads'])
            self.assertEqual(load_document(path)[0].pads[one], board.pads[one])

    def test_legacy_recipe_without_local_fields(self):
        board = example()
        frame = make_frame('старый', Image.new('L',(50,50),100), dict(kind='8bit'), IDENTITY, [])
        for key in ('added', 'removed', 'local_ignore'):
            del frame[key]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'v1.json'
            path.write_text(json.dumps(dict(format='pcb-xray-recipe/1',unit='mm',board=board.to_dict(),frames=[frame])),encoding='utf8')
            b, (loaded,) = load_document(path)
            self.assertEqual((loaded['added'],loaded['removed'],loaded['local_ignore'],b.training_defaults), ({},[],{},{}))
