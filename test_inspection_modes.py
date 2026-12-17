# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Проверка контуров пустот и сравнения ROI на снимках с известными изменениями."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from shapely.affinity import affine_transform
from shapely.geometry import box, mapping, shape

from cad import Board, IDENTITY, compose, inverse
from contacts import contact_rule, detect_voids
from inspection import fit_reference_outlines, gerber_guides, inspect_frame, load_document, make_frame, save_document
from photo_training import PhotoContact, SOLDER, VOID, VOID_BACKGROUND
from test_contacts import inspect
from training import apply_pad_group


class InspectionModes(unittest.TestCase):
    def test_outer_edges_measure_actual_metal_across_shadows_voids_and_bridges(self):
        pads = dict(a=box(25,24,49,46), b=box(58,24,80,46), roi=box(12,65,28,80))
        board = Board(pads, {'U':dict(pins=list(pads))})
        background = np.tile(np.linspace(80,240,100,dtype='uint8'), (90,1))
        values = background.copy()
        values[24:46,25:49] -= 40
        values[24:46,58:80] -= 75
        values[32:38,33:40] += 60
        im = Image.fromarray(values)
        frame = make_frame('плата', im, {'kind':'8bit'}, IDENTITY, [])
        frame.update(targets=['U'], rules=dict(a=contact_rule(pad_method='edge', threshold=1, void_method='contour'),
                                               b=contact_rule(threshold=120), roi=contact_rule(pad_method='roi')))
        def measure(sample):
            return {r['pin']:r for r in inspect_frame(board,frame,im,Image.fromarray(sample),IDENTITY,capture_outlines=True)}
        first = measure(values)
        self.assertGreater(first['a']['overlap'],95)
        self.assertEqual((first['a']['status'], first['a']['void_count'], first['roi']['roi_match']), ('В допуске',1,100))
        self.assertLess(first['a']['fill'], 99)
        brighter = measure(values+12)
        self.assertEqual(brighter['a']['observed'], first['a']['observed'])
        bridged = values.copy()
        bridged[31:38,48:60] -= 40
        self.assertIn('U/2',measure(bridged)['a']['connected'])
        separate = values.copy()
        separate[24:46,49:57] -= 40  # One bright column remains between the two deposits.
        self.assertFalse(measure(separate)['a']['connected'])
        missing = values.copy()
        missing[20:50,21:53] = background[20:50,21:53]
        self.assertIn('Контакт не найден',measure(missing)['a']['reasons'])
        learn = PhotoContact(board,frame,'U','a',im,IDENTITY,frame['rules']['a'])
        learn.suggest_paste()
        rule, outline, _ = learn.result()
        self.assertEqual(rule['pad_method'],'edge')
        self.assertGreater(shape(outline).intersection(pads['a']).area / shape(outline).union(pads['a']).area, .95)

    def test_manual_reference_discards_detached_specks_but_measures_internal_void(self):
        values = np.full((64,64), 230, 'uint8')
        values[14:40,12:35] = 45
        values[24:29,21:26] = 210
        values[42:44,40:42] = 45
        board = Board({'a':box(10,10,48,48)}, {'U':dict(pins=['a'])})
        image = Image.fromarray(values)
        frame = make_frame('1.png', image, {'kind':'8bit'}, IDENTITY, [])
        row, = inspect_frame(board, frame, image, image, IDENTITY, preview_ref='U',
                             preview_rules={'a':contact_rule()}, capture_outlines=True)
        self.assertEqual(row['status'], 'Отклонение')
        self.assertEqual(row['void_count'], 1)
        self.assertEqual(len(row['observed']), 1)
        self.assertTrue(shape(row['reference_outline']).equals(box(12,14,35,40)))

    def test_reference_shape_uses_connected_paste_on_original_gerber(self):
        matrix = (1.6, 1.2, 1.2, -1.6, 75, 85)
        def on_board(polygon):
            return affine_transform(polygon, inverse(matrix))
        pixels = dict(wide=box(21, 21, 29, 29), small=box(60, 14, 90, 44), clipped=box(8, 62, 18, 72),
                      gone=box(42, 65, 52, 75), edge=box(0, 30, 3, 35), unbound=box(44, 21, 50, 28))
        board = Board({k:on_board(v) for k,v in pixels.items()},
                      {'U':dict(x=0,y=0,part='IC',side='TOP',angle=0,pins=['wide','clipped','gone','edge']),
                       'V':dict(x=4,y=0,part='IC',side='TOP',angle=0,pins=[])})
        values = np.full((86, 104), 230, 'uint8')
        values[13:38, 12:40] = 50
        values[22:26, 22:26] = 175  # an enclosed void belongs inside the contact outline
        values[25:34, 74:84] = 130  # substantially smaller than its Gerber
        values[15:18, 61:64] = 70   # disconnected island inside the same guide
        values[21:28, 44:50] = 70   # detached via between the pads
        values[62:72, :19] = 40
        image = Image.fromarray(values)
        frame = make_frame('эталон', image, {'kind':'8bit'}, matrix, [])
        frame['bindings'] = {'V':['small']}
        frame['outlines']['wide'] = mapping(on_board(box(61, 51, 67, 58)))  # a previous edit away from the deposit
        frame['local_ignore']['U'] = [mapping(on_board(box(10, 10, 15, 17)))]
        guides = gerber_guides(board, frame, ())
        self.assertEqual(guides, dict(wide='U', small='V', gone='U', clipped='U'))
        rules = {k:contact_rule(void_max=17) for k in guides}
        rows = {r['pin']:r for r in fit_reference_outlines(board, frame, image, guides, rules)}
        for key, expected in [('wide',box(12,13,40,38).difference(box(10,10,15,17))), ('small',box(74,25,84,34))]:
            learned = affine_transform(shape(rows[key]['reference_outline']), matrix)
            self.assertLess(learned.symmetric_difference(expected).area, 1e-6)
            self.assertEqual(rows[key]['rule']['void_max'], 17)
        self.assertNotEqual(rows['wide']['rule']['threshold'], rows['small']['rule']['threshold'])
        self.assertIsNone(rows['clipped']['reference_outline'])
        self.assertIn('края', rows['clipped']['reasons'][0])
        self.assertIsNone(rows['gone']['reference_outline'])
        roi_rule = contact_rule(pad_method='roi', threshold=8, roi_delta=12)
        roi, = fit_reference_outlines(board, frame, image, {'small':'V'}, {'small':roi_rule})
        self.assertEqual((roi['rule'], roi['roi_match']), (roi_rule, 100))
        self.assertEqual(roi['reference_outline'], rows['small']['reference_outline'])
        self.assertEqual(frame['targets'], [])
        self.assertEqual(frame['rules'], {})

    def test_skip_pads_at_photo_edges_after_registration(self):
        matrix = (1.6, 1.2, 1.2, -1.6, 75, 85)
        pixels = dict(inside=box(.25, 2, 5, 7), left=box(0, 10, 5, 15), right=box(35, 2, 40, 7),
                      top=box(8, 0, 13, 5), bottom=box(9, 25, 14, 30), cut=box(-2, 20, 3, 24),
                      outside=box(42, 6, 46, 10), edited=box(18, 8, 23, 13))
        pads = {k: affine_transform(g, inverse(matrix)) for k, g in pixels.items()}
        board = Board(pads, {'U':dict(x=0, y=0, part='BGA', side='TOP', angle=0, pins=list(pads))})
        image = Image.new('L', (40, 30), 128)
        frame = make_frame('фрагмент', image, {'kind':'8bit'}, matrix, [])
        frame['targets'] = ['U']
        frame['rules'] = {k: contact_rule(pad_method='roi') for k in pads if k != 'outside'}
        frame['rules']['cut'] = contact_rule()
        frame['outlines']['edited'] = mapping(affine_transform(box(18, 0, 23, 5), inverse(matrix)))
        frame['ignore'] = [mapping(affine_transform(box(-5, 18, 1, 28), inverse(matrix)))]
        rows = inspect_frame(board, frame, image, image, matrix)
        self.assertEqual(rows[0]['roi_match'], 100)
        self.assertTrue(all(r['status'] == 'Пропущена' and r['area'] is None and r.get('roi_match') is None
                            for r in rows[1:]))
        # The reference pad is clear of the edge but the registered sample touches it.
        shifted = compose((1, 0, 0, 1, -.25, 0), matrix)
        self.assertEqual(inspect_frame(board, frame, image, image, shifted)[0]['status'], 'Пропущена')
        # In another reference the same left-hand pad has a complete contour.
        frame['matrix'] = compose((1, 0, 0, 1, 5, 0), matrix)
        rows = inspect_frame(board, frame, image, image, frame['matrix'])
        self.assertEqual((rows[1]['index'], rows[1]['roi_match']), (2, 100))

    def test_closed_light_contours_on_a_gradient(self):
        y,x = np.indices((80,130))
        body = (x>=6) & (x<125) & (y>=6) & (y<74)
        cavities = ((x-30)**2+(y-35)**2<=8**2) | ((x-94)**2+(y-50)**2<=11**2)
        dark = (x-61)**2+(y-26)**2<=6**2
        open_to_edge = (x<21) & (y>50) & (y<63)
        values = (40+x*.35+y*.1+24*(cavities|open_to_edge)-25*dark).round().astype('uint8')
        rule = contact_rule(void_method='contour', void_edge=20, void_threshold=250)
        outputs = []
        for offset, exterior in [(0,220),(38,40)]:
            image = values+offset
            image[~body] = exterior
            found, level, areas = detect_voids(image, body, rule)
            self.assertIsNone(level)
            self.assertEqual(len(areas), 2)
            self.assertGreater((found & cavities).sum()/(found | cavities).sum(), .90)
            self.assertFalse(found[~body | dark | open_to_edge].any())
            outputs.append(found)
        np.testing.assert_array_equal(*outputs)

    def test_void_search_stays_inside_the_pad(self):
        values = np.full((80,100),220,np.uint8)
        values[10:60,10:70] = 55
        values[25:32,26:33] = 90
        values[40:52,48:60] = 90  # On the same metal deposit, beyond the trained pad.
        values[32:36,34:38] = 180  # Brighter than the colour band.
        row, = inspect(values,void_threshold=75,void_high=110)
        self.assertEqual((row['void_count'],row['void']),(1,100*49/400))
        row, = inspect(values,void_method='contour',ignore=[box(34,32,38,36)])
        self.assertEqual(row['void_count'],1)
        self.assertTrue(all(20 < x < 40 and 20 < y < 40 for loop in row['cavities'] for x,y in loop))
        row, = inspect(values,void_margin=12,fill_max=2000)
        self.assertIsNone(row['void'])
        self.assertIn('После отступа нет области для поиска пустот',row['reasons'])

    def test_learn_colour_background_and_change_to_contours(self):
        image = np.full((80,100),160,np.uint8)
        image[15:55,10:50] = 50
        image[29:40,24:36] = 80
        image[34,55] = 80
        board = Board({'a':box(10,15,50,55),'b':box(65,20,85,40)},
                      {'U1':dict(x=40,y=35,part='IC',side='TOP',angle=0,pins=['a','b'])})
        ref = Image.fromarray(image)
        frame = make_frame('image',ref,dict(kind='8bit'),IDENTITY,[])
        learner = PhotoContact(board,frame,'U1','a',ref,IDENTITY,contact_rule())
        def mark(label, x, y):
            pt = (x-learner.origin[0], y-learner.origin[1])
            learner.paint(pt,pt,label,1)
            learner.update()
        mark(SOLDER,18,25)
        mark(VOID,28,32)
        mark(VOID_BACKGROUND,55,32)
        fitted, outline, changed = learner.result()
        self.assertTrue(changed)
        self.assertIsNone(outline)
        self.assertLess(80,fitted['void_high'])
        self.assertLess(fitted['void_high'],160)
        mark(VOID_BACKGROUND,55,34)
        with self.assertRaisesRegex(ValueError,'пересекается'):
            learner.result()
        learner.void_method = 'contour'
        learner.update()
        learner.fit_edges()
        fitted, _, _ = learner.result()
        self.assertIsNone(learner.level)
        frame['groups'] = dict(a='1',b='1')
        frame['targets'] = ['U1']
        frame['rules'] = {'a':fitted,'b':contact_rule(pad_method='roi',roi_delta=11)}
        apply_pad_group(board,frame,'U1','a','1',voids=True)
        self.assertEqual((frame['rules']['b']['void_method'],frame['rules']['b']['pad_method']),('contour','roi'))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/'two-modes.json'
            save_document(file, board, [frame])
            _, (reopened,) = load_document(file)
            self.assertEqual(reopened['rules'], frame['rules'])

    def test_registered_roi_uses_only_corresponding_pixels(self):
        board = Board({'a':box(10,10,30,30)}, {'U':dict(x=20,y=20,part='IC',angle=0,side='TOP',pins=['a'])})
        y,x = np.indices((50,70))
        values = (25 + (x*7 + y*3)%110).astype('uint8')
        reference = Image.fromarray(values)
        f = make_frame('reference',reference,{'kind':'8bit'},IDENTITY,[])
        f['targets'],f['rules'] = ['U'],{'a':contact_rule(pad_method='roi',roi_delta=10,roi_min=90)}
        probe = np.full_like(values,244)
        probe[10:30,10:30] = values[10:30,10:30]+10
        probe[13:17,12:22] += 1  # Exactly 40 / 400 pixels exceed the inclusive grey tolerance.
        matrix = (0,-1,1,0,50,0)
        def run():
            sample = Image.fromarray(np.rot90(probe,-1))
            with patch('inspection.Segmentation',side_effect=AssertionError('ROI must bypass paste segmentation')):
                return inspect_frame(board,f,reference,sample,matrix)[0]
        row = run()
        self.assertEqual((row['status'],row['roi_match']),('В допуске',90))
        self.assertTrue(row['differences'])
        self.assertNotIn('fill',row)
        f['rules']['a']['roi_min'] = 90.01
        self.assertEqual(run()['status'],'Отклонение')
        f['local_ignore']['U'] = [mapping(box(12,13,22,17))]
        self.assertEqual(run()['roi_match'],100)
        outside = inspect_frame(board,f,reference,reference,(1,0,0,1,70,0))[0]
        self.assertEqual(outside['status'],'Пропущена')
        flat = np.zeros_like(values)
        flat[10:30,10:30] = 80
        probe = np.full_like(values,255)
        probe[10:30,10:30] = 80
        f['local_ignore'] = {}
        f['rules']['a']['roi_delta'] = 0
        row, = inspect_frame(board,f,Image.fromarray(flat),Image.fromarray(probe),(1,0,0,1,.35,.4))
        self.assertEqual(row['roi_match'],100)
