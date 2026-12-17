# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Известные изменения положения и экспозиции для проверки автоматических настроек."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import box

from cad import Board, IDENTITY, compose, xy
from contacts import contact_rule
from imaging import NEUTRAL, adjust_photo, auto_register, distinctive_translation, match_exposure
from inspection import exposure_exclusions, inspect_frame, load_document, make_frame, reference_image, save_document
from photo_training import PhotoContact
from references import prepare_replacement, replace_frame


def board_image(seed=11):
    rng = np.random.default_rng(seed)
    y,x = np.indices((320,412))
    data = (140 + .14*x + 12*np.sin(y/39) + rng.normal(0,2,x.shape)).astype('uint8')
    for _ in range(170):
        cx,cy = rng.integers([8,8],[400,310])
        intensity = int(rng.integers(30,205))
        cv2.circle(data,(cx,cy),int(rng.integers(3,11)),intensity,-1,cv2.LINE_AA)
    data[108:128,152:174] = 45
    return Image.fromarray(data)


class AutomaticSettings(unittest.TestCase):
    def test_change_board_keeps_cad_and_example_registration(self):
        image = board_image()
        frame = make_frame('1.png', image, {'kind':'8bit'}, (2,0,0,-2,10,120), [((2,2),(14,116))])
        frame['examples'] = [dict(registration=(1,0,0,1,-7,9))]
        frame['rules'] = {'pin':{'threshold':140}}
        frame['targets'] = ['U1']
        with tempfile.TemporaryDirectory() as dest:
            path = Path(dest)/'1.bmp'
            Image.fromarray(cv2.warpAffine(np.asarray(image), np.float64([[1,0,6],[0,1,3]]),image.size)).save(path)
            _, changes = prepare_replacement({}, [frame], [(path.name,path)])
        photo, reg = changes[0]
        replacement = replace_frame(frame, photo, reg, {'label':'new'})
        np.testing.assert_allclose(xy(replacement['matrix'], (2,2)), (20,119), atol=.2)
        np.testing.assert_allclose(replacement['anchors'][0][1], (20,119), atol=.2)
        np.testing.assert_allclose(compose(replacement['examples'][0]['registration'],replacement['matrix']),
                                   compose(frame['examples'][0]['registration'],frame['matrix']), atol=1e-8)
        self.assertEqual((replacement['targets'],replacement['rules']), (frame['targets'],frame['rules']))

    def test_outline_confirmation_requires_details_off_a_single_row(self):
        image = np.full((400, 400), 245, 'float32')
        rng = np.random.default_rng(45)
        for x in (88, 200, 312):
            image[184:216, x-16:x+16] = rng.integers(80, 220, (32, 32))
        self.assertFalse(distinctive_translation(image, image, 0, 0, distributed=True))
        image[72:104, 184:216] = rng.integers(80, 220, (32, 32))
        self.assertTrue(distinctive_translation(image, image, 0, 0, distributed=True))

    def test_sparse_packages_with_different_solder_texture(self):
        size = 1200
        layout = np.full((size, size), 248, 'uint8')
        rng = np.random.default_rng(401)
        for x, y in rng.integers(18, size-18, (80, 2)):
            cv2.circle(layout, (x, y), int(rng.integers(3, 12)), 172, 2, cv2.LINE_AA)
        for x, y in ((630, 120), (560, 470), (560, 820)):
            cv2.rectangle(layout, (x, y), (x+220, y+200), 168, -1)
            for cy in range(y+20, y+200, 42):
                cv2.rectangle(layout, (x-45, cy), (x, cy+14), 146, -1)
        rng = np.random.default_rng(33)
        photos = []
        for _ in range(2):
            texture = cv2.GaussianBlur(rng.normal(size=layout.shape).astype('float32'), (0, 0), 2.2)
            values = layout + (layout == 168) * (texture / texture.std() * 22)
            photos.append(np.uint8(np.clip(values, 0, 255)))
        warp = cv2.getRotationMatrix2D((600, 600), .45, 1.003)
        warp[:, 2] += (9, -5)
        sample = cv2.warpAffine(photos[1], warp, (size, size), borderValue=248)
        matrix, _ = auto_register(Image.fromarray(photos[0]), Image.fromarray(sample))
        corners = np.float64([(30, 30), (1170, 30), (30, 1170), (1170, 1170)])
        expected = (corners-.5) @ warp[:, :2].T + warp[:, 2] + .5
        np.testing.assert_allclose([xy(matrix, p) for p in corners], expected, atol=.7)

    def test_noisy_boards_align_by_component_outlines(self):
        rng = np.random.default_rng(501)
        width, height = 1280, 1080
        layout = np.full((height, width), 210, 'float32')
        for _ in range(65):
            center = tuple(rng.integers((60, 60), (width-60, height-60)))
            cv2.circle(layout, center, int(rng.integers(12, 33)), float(rng.integers(65, 155)), -1)
        layout = cv2.GaussianBlur(layout, (0, 0), 2)
        reference, sample = [np.uint8(np.clip(layout + rng.normal(0, 20, layout.shape), 0, 255))
                             for _ in range(2)]
        shift = np.float32([[1, 0, 17], [0, 1, -12]])
        sample = cv2.warpAffine(sample, shift, (width, height), borderMode=cv2.BORDER_REPLICATE)
        matrix, _ = auto_register(Image.fromarray(reference), Image.fromarray(sample))
        for x, y in ((50, 50), (width-50, height-50)):
            np.testing.assert_allclose(xy(matrix, (x, y)), (x+17, y-12), atol=1)

    def test_registered_exposure_preserves_a_changed_pin(self):
        ref = board_image()
        layout = Board({'a':box(152,108,174,128)}, {'U':dict(x=160,y=119,part='Q',side='TOP',angle=0,pins=['a'])})
        frame = make_frame('ref',ref,{'kind':'8bit'},IDENTITY,[])
        frame.update(targets=['U'],rules={'a':contact_rule(pad_method='roi',roi_delta=12)})
        values = np.array(adjust_photo(ref, dict(brightness=27,contrast=.85,gamma=1.18)))
        values[108:128,152:174] = 200
        warp = cv2.getRotationMatrix2D((200.,157.),-6.4,1.055)
        warp[:,2] += [11.3,6.7]
        sample = Image.fromarray(cv2.warpAffine(values,warp,(435,350),borderValue=240))
        matrix,score = auto_register(ref,sample)
        self.assertGreater(score,.65)
        corners = np.float64([(10,10),(380,20),(20,305),(395,300)])
        expected = (corners-.5) @ warp[:,:2].T + warp[:,2]+.5
        np.testing.assert_allclose([xy(matrix,p) for p in corners],expected,atol=.55)
        tone = match_exposure(ref,sample,matrix,exposure_exclusions(layout,frame))
        processed = adjust_photo(sample,tone)
        restored = cv2.warpAffine(np.array(processed),warp,ref.size,flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR)
        self.assertLess(np.median(np.abs(restored[20:-20,25:-25].astype(float)-np.array(ref)[20:-20,25:-25])),4.)
        row, = inspect_frame(layout,frame,ref,processed,matrix)
        self.assertEqual(row['status'],'Отклонение')
        self.assertLess(row['roi_match'],5.)

    def test_ambiguous_image_and_calibration_without_valid_material(self):
        ref = board_image()
        with self.assertRaises(ValueError):
            auto_register(ref,board_image(987))
        uniform = Image.new('L',ref.size,120)
        with self.assertRaises(ValueError):
            auto_register(uniform,uniform)
        y,x = np.indices((320,412))
        grid = Image.fromarray(np.uint8(190-150*(((x%16-8)**2+(y%16-8)**2) < 16)))
        with self.assertRaises(ValueError):
            auto_register(grid,Image.fromarray(np.roll(np.array(grid),4,axis=1)))
        with self.assertRaises(ValueError):
            match_exposure(uniform,uniform,IDENTITY)
        with self.assertRaises(ValueError):
            match_exposure(ref,ref,IDENTITY,[box(0,0,*ref.size)])
        # Most of the field is a changed inspection area. Its pixels cannot influence the fit.
        varied = np.array(adjust_photo(ref,{'brightness':19}))
        varied[:,:320] = 74
        fit = match_exposure(ref,Image.fromarray(varied),IDENTITY,[box(0,0,320,320)])
        samples = np.array([40,100,130,164,200],dtype='uint8')[None,:]
        np.testing.assert_allclose(np.array(adjust_photo(Image.fromarray(samples+19),fit)),samples,atol=1.)

    def test_photo_settings_round_trip_and_old_recipe(self):
        ref = board_image()
        frame = make_frame('ref',ref,{'kind':'8bit'},IDENTITY,[])
        frame['photo'] = dict(brightness=14,contrast=1.2,gamma=.9,denoise=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'project.json'
            save_document(path,Board(),[frame])
            _,(loaded,) = load_document(path)
            np.testing.assert_array_equal(reference_image(loaded),adjust_photo(ref,frame['photo']))
            np.testing.assert_array_equal(reference_image(loaded,original=True),ref)
            doc = json.loads(path.read_text('utf8'))
            doc['format']='pcb-xray-recipe/4'
            del doc['frames'][0]['photo']
            path.write_text(json.dumps(doc),'utf8')
            _,(old,) = load_document(path)
            np.testing.assert_array_equal(reference_image(old),ref)

    def test_reference_pad_can_suggest_both_detectors_without_marks(self):
        values = np.full((105,120),208,'uint8')
        values[20:85,25:90] = 60
        cv2.circle(values,(55,55),8,94,-1)
        image = Image.fromarray(values)
        board = Board({'a':box(25,20,90,85)}, {'Q':dict(x=55,y=55,part='Q',side='TOP',angle=0,pins=['a'])})
        frame = make_frame('x',image,{'kind':'8bit'},IDENTITY,[])
        for mode in ('color','contour'):
            rule = contact_rule(threshold=35,void_threshold=230,void_edge=225,void_method=mode,
                                void_max=12,fill_min=82,shift_max=17)
            c = PhotoContact(board,frame,'Q','a',image,IDENTITY,rule)
            c.suggest_paste()
            self.assertGreater(c.result()[0]['threshold'],94)
            c.suggest_voids()
            fitted,outline,changed = c.result()
            self.assertTrue(changed)
            self.assertIsNone(outline)
            self.assertTrue(c.cavities[55-c.origin[1],55-c.origin[0]])
            self.assertFalse((c.cavities & ~c.inside).any())
            self.assertEqual(len(c.areas),1)
            for name in ('void_max','fill_min','shift_max'):
                self.assertEqual(fitted[name],rule[name])
        self.assertEqual(frame['rules'],{})
        c = PhotoContact(board,frame,'Q','a',Image.new('L',image.size,70),IDENTITY,rule)
        with self.assertRaises(ValueError):
            c.suggest_paste()


if __name__ == '__main__':
    unittest.main()
