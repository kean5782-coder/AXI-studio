# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image
from shapely.geometry import Point, box, mapping, shape

from cad import Board, IDENTITY
from contacts import contact_rule, contour_basis
from inspection import inspect_frame, load_document, make_frame, reference_image, save_document
from review_series import required_passes
from series_training import (AutoRun, BoardRun, SeriesResult, automatic_component, board_training_plan,
                             check_only_component, continue_automatic, continue_board, photo_id,
                             retrain_review_pad, train_series, validate_series)
from training import remove_pads
from training_session import load_session, save_session


class SeriesTraining(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        pads = dict(a=box(22, 32, 36, 46), b=box(60, 44, 76, 60), c=box(90, 44, 102, 60))
        self.board = Board(pads, {'U': dict(x=65, y=48, part='IC', angle=0, side='TOP', pins=list(pads))})
        self.base = np.random.default_rng(4).integers(180, 240, (110, 150), dtype='uint8')
        self.base[32:46,22:36] = 32
        self.base[44:60,60:76] = self.base[44:60,90:102] = 48
        self.image = Image.fromarray(self.base)
        self.frame = make_frame('основной', self.image, {'kind':'8bit'}, IDENTITY, [])
        self.frame.update(targets=['U'], rules=dict(
            a=contact_rule(pad_method='roi', roi_delta=3, roi_min=96),
            b=contact_rule(threshold=95, void_threshold=155, overlap_min=90, fill_max=135, void_max=8),
            c=contact_rule(threshold=95)))
        self.one = self.shot('плата 1', 110, 56, 76)
        self.two = self.shot('плата 2', 160, 60, 80)
        self.control = self.shot('контроль', 111, 60, 80)
        self.rules = {k:self.frame['rules'][k] for k in ('a','b')}
        patcher = patch('series_training.auto_register', return_value=(IDENTITY, 1.))
        self.register = patcher.start()
        self.addCleanup(patcher.stop)

    def shot(self, directory, intensity, left, right):
        path = self.root / directory / '10.png'
        path.parent.mkdir()
        values = self.base.copy()
        values[32:46,22:36] = intensity
        values[44:60,left:right] = 48
        Image.fromarray(values).save(path)
        return path

    def rows(self, frame, values):
        result = inspect_frame(self.board, frame, self.image, Image.fromarray(values), IDENTITY)
        return {r['pin']:r for r in result}

    def test_loaded_references_and_detached_editor_snapshot(self):
        trained = train_series(self.board, self.frame, 'U', self.rules, [self.one, self.two], []).frame
        path = self.root/'recipe.json'
        save_document(path, self.board, [trained])
        prepared = {}
        board, frames = load_document(path, inspection_cache=prepared)
        frozen = deepcopy(frames[0])
        sample = Image.open(self.control)
        self.addCleanup(sample.close)
        expected = inspect_frame(board, frames[0], self.image, sample, IDENTITY)
        actual = inspect_frame(board, frozen, self.image, sample, IDENTITY, reference_cache=prepared[0])
        self.assertEqual(actual, expected)
        one = next(e for e in frames[0]['examples'] if e['contours'])
        saved = next(e for e in frozen['examples'] if e['id'] == one['id'])
        pin = next(iter(one['contours']))
        ring = one['contours'][pin]['shape']['coordinates']
        self.assertIs(saved['contours'][pin]['shape']['coordinates'], ring)
        with self.assertRaises(TypeError):
            ring[0][0][0] = 99
        one['contours'].pop(pin)
        frames[0]['rules'].clear()
        self.assertIn(pin, saved['contours'])
        self.assertEqual(inspect_frame(board, frozen, self.image, sample, IDENTITY), expected)

    def test_board_run_resumes_remaining_component_with_embedded_sources(self):
        self.board.parts['V'] = dict(self.board.parts['U'], pins=['c'])
        self.board.parts['U']['pins'] = ['a','b']
        frame = self.frame
        frame.update(name='10.png', targets=['U','V'])
        plan = board_training_plan(self.board, [frame])
        self.assertEqual([missing for jobs,missing in plan.values()], [0,0])
        self.assertEqual([t['pins'] for jobs,_ in plan.values() for t in jobs], [['a','b'], ['c']])
        cropped = dict(frame, size=[85,110])
        self.assertEqual(board_training_plan(self.board, [cropped])['V'][1], 1)
        paths = [self.one, self.two, self.control]
        tasks = [t for jobs,_ in plan.values() for t in jobs]
        run = BoardRun([frame], tasks, {'10.png':list(map(str,paths))}, 70, SeriesResult(frame))
        pause = Event()
        continue_board(self.board, run, lambda msg:pause.set(), pause=pause)
        self.assertEqual(run.done, 1)
        path = self.root/'плата.axitrain'
        self.assertEqual(save_session(path,self.board,[frame],run.report.sessions,None,run=run),0)
        board, frames, _, state = load_session(path)
        for source in paths:
            source.unlink()
        result = continue_board(board, state['run'], lambda _:None)
        self.assertEqual(set(result.sessions), {'0:U','0:V'})
        self.assertIs(result.sessions['0:U'].frame, result.sessions['0:V'].frame)
        self.assertTrue(all(s.photos for s in result.sessions.values()))

    def test_maximum_per_pad_and_independent_control(self):
        original = deepcopy(self.frame)
        result = train_series(self.board, self.frame, 'U', self.rules, [self.one, self.two], [self.control, self.one])
        self.assertEqual(self.frame, original)
        self.assertEqual(result.added, 4)
        self.assertEqual(len(result.checks), 1)
        self.assertEqual((result.checks[0]['before'], result.checks[0]['after']), (0, 2))
        values = np.asarray(Image.open(self.control)).copy()
        rows = self.rows(result.frame, values)
        self.assertEqual((rows['a']['roi_match'], rows['a']['example_count'], rows['a']['example_name']),
                         (100, 3, 'плата 1 / 10.png'))
        self.assertEqual((rows['b']['overlap'], rows['b']['example_count'], rows['b']['example_name']),
                         (100, 3, 'плата 2 / 10.png'))
        self.assertNotIn('example_name', rows['c'])
        self.assertEqual(rows['b']['fill'], self.rows(self.frame, values)['b']['fill'])
        values[35:41,24:32] = 240
        self.assertEqual(self.rows(result.frame, values)['a']['status'], 'Отклонение')
        path = self.root / 'recipe.json'
        save_document(path, self.board, [result.frame])
        board, (loaded,) = load_document(path)
        self.assertEqual(result.frame['examples'][0]['name'], loaded['examples'][0]['name'])
        self.assertEqual(self.rows(loaded, values)['b']['overlap'], 100)
        remove_pads(board, loaded, 'U', ['a'])
        save_document(path, board, [loaded])
        self.assertFalse(load_document(path)[1][0]['examples'][0]['roi'])

    def test_matching_shape_does_not_hide_defects_and_stale_shapes(self):
        result = train_series(self.board, self.frame, 'U', self.rules, [self.one, self.two])
        values = np.asarray(Image.open(self.control)).copy()
        for change, expected in [('hole','Пустоты'), ('bridge','Перемычка'), ('missing','Контакт не найден')]:
            sample = values.copy()
            if change == 'hole':
                sample[48:55,64:70] = 220
            elif change == 'bridge':
                sample[51:53,75:92] = 48
            else:
                sample[42:62,54:81] = 220
            row = self.rows(result.frame, sample)['b']
            self.assertIn(expected, row['reasons'])
            self.assertEqual(row['status'], 'Отклонение')
        result.frame['rules']['b']['threshold'] += 1
        row = self.rows(result.frame, values)['b']
        self.assertNotIn('example_name', row)
        self.assertLess(row['overlap'], 90)

    def test_duplicates_partial_coverage_and_removal(self):
        repeat = self.root/'copy.png'
        repeat.write_bytes(self.one.read_bytes())
        crop = self.root/'crop.png'
        with Image.open(self.two) as source:
            source.crop((0,0,47,90)).save(crop)
        result = train_series(self.board, self.frame, 'U', self.rules, [self.one, repeat, crop])
        self.assertEqual(result.added, 3)
        self.assertFalse(result.frame['examples'][1]['contours'])
        self.assertEqual(result.frame['examples'][1]['roi'], ['a'])
        extra = train_series(self.board, result.frame, 'U', self.rules, [repeat], [self.one, self.control])
        self.assertEqual((extra.added, len(extra.frame['examples']), len(extra.checks)), (0, 2, 1))
        first = extra.frame['examples'][0]['id']
        reduced = train_series(self.board, extra.frame, 'U', {'a':self.rules['a']}, [],
                               [self.one, self.control], remove_ids=[first])
        self.assertEqual((reduced.removed, len(reduced.checks)), (1, 1))
        self.assertFalse(reduced.frame['examples'][0]['roi'])
        self.assertTrue(reduced.frame['examples'][0]['contours'])
        self.assertEqual(result.frame['examples'][0]['roi'], ['a'])

    def test_untrained_contour_and_bad_training_example(self):
        self.frame['rules'].pop('b')
        third = self.shot('плата 3', 130, 56, 76)
        result = train_series(self.board, self.frame, 'U', {'b':self.rules['b']}, [self.one, self.two, third])
        self.assertIn('b', result.frame['rules'])
        self.assertIn('b', result.frame['outlines'])
        self.assertEqual(shape(result.frame['outlines']['b']).area, 320)
        self.assertEqual(self.rows(result.frame, self.base)['b']['example_count'], 4)
        bad = self.root/'bad.png'
        sample = self.base.copy()
        sample[51:53,70:94] = 48
        Image.fromarray(sample).save(bad)
        rejected = train_series(self.board, self.frame, 'U', {'b':self.rules['b']}, [bad])
        self.assertFalse(rejected.frame['examples'])
        self.assertNotIn('b', rejected.frame['rules'])
        self.assertIn('соседней площадкой', ' '.join(rejected.messages))

    def test_uncomputable_example_does_not_win_and_equal_scores_keep_primary(self):
        result = train_series(self.board, self.frame, 'U', self.rules, [self.one])
        example = result.frame['examples'][0]
        example['registration'] = [1,0,0,1,200,0]
        row = self.rows(result.frame, self.base)['a']
        self.assertEqual((row['roi_match'], row['example_count'], row['example_name']), (100,1,'основной'))
        example['registration'] = list(IDENTITY)
        result.frame['rules']['a']['roi_delta'] = 255
        self.assertEqual(self.rows(result.frame, self.base)['a']['example_name'], 'основной')

    def test_rotated_example_is_mapped_to_the_test_board(self):
        with Image.open(self.two) as image:
            values = np.asarray(image).copy()
        rotated = self.root / 'поворот.png'
        Image.fromarray(np.rot90(values, -1)).save(rotated)
        self.register.return_value = ((0,-1,1,0,values.shape[0],0), 1.)
        result = train_series(self.board, self.frame, 'U', self.rules, [rotated])
        rows = self.rows(result.frame, values)
        self.assertEqual((rows['a']['roi_match'], rows['b']['overlap']), (100,100))
        self.assertTrue(rows['a']['example_name'].endswith(rotated.name))
        self.assertTrue(rows['b']['example_name'].endswith(rotated.name))

    def test_auto_selects_paste_and_reproducible_roi_and_leaves_blank_for_review(self):
        data = self.base.copy()
        data[24:54,16:84] = 215
        data[44:60,60:76] = 55
        data[32:46,22:36] = np.repeat([35, 215, 35, 215, 35, 215, 35], 2)
        data[38:67,85:108] = 215
        image = Image.fromarray(data)
        f = make_frame('10.png', image, {'kind':'8bit'}, IDENTITY, [])
        files = []
        for i in range(5):
            dest = self.root/f'auto-{i}.png'
            v = data.copy()
            v[12,i+10] = i
            Image.fromarray(v).save(dest)
            files.append(dest)
        duplicate = self.root/'renamed.png'
        duplicate.write_bytes(files[0].read_bytes())
        rules = {k:contact_rule() for k in self.board.pads}
        result = automatic_component(self.board, [f], 0, 'U', rules, [*files, duplicate])
        self.assertEqual(set(result.frame['rules']), {'a','b'})
        self.assertEqual(result.frame['rules']['a']['pad_method'], 'roi')
        self.assertEqual(result.frame['rules']['b']['pad_method'], 'paste')
        self.assertIn('10.png · № 3', result.review)
        self.assertEqual([c['after'] for c in result.checks], [2, 2])
        self.assertFalse(f['rules'])
        training_ids = {e['id'] for e in result.frame['examples']}
        for c in result.checks:
            with Image.open(self.root/c['name'].rsplit(' / ',1)[-1]) as sample:
                self.assertNotIn(photo_id(sample), training_ids)
        self.assertEqual(len(training_ids), 3)
        path = self.root/'auto.recipe.json'
        save_document(path, self.board, [result.frame])
        self.assertIn('auto_capture', load_document(path)[1][0])
        self.assertFalse(automatic_component(self.board, [f], 0, 'U', rules, [files[0], duplicate]).profiles)

    def test_auto_and_fixed_methods_on_individual_pins_survive_reopening(self):
        data = np.tile(np.clip(35+np.arange(150)*4, 0, 220).astype('uint8'), (110,1))
        data[32:46,22:36] -= 32  # A global grey cutoff runs into the shadow beside this pad.
        data[44:60,60:76] = 60
        data[44:60,90:102] = np.tile([60,60,220,220], 3)
        image = Image.fromarray(data)
        frame = make_frame('10.png',image,{'kind':'8bit'},IDENTITY,[])
        frame['training_methods'] = {'a':'auto','b':'paste','c':'roi'}
        rules = dict.fromkeys(self.board.pads, contact_rule())
        files = []
        for i in range(6):
            values = data.copy()
            values[8,10+i] = i
            path = self.root/f'границы-{i}.png'
            Image.fromarray(values).save(path)
            files.append(path)
        trained = automatic_component(self.board,[frame],0,'U',rules,files).frame
        self.assertEqual({k:r['pad_method'] for k,r in trained['rules'].items()},dict(a='edge',b='paste',c='roi'))
        path = self.root/'mixed.json'
        save_document(path,self.board,[trained])
        cache = {}
        board, (loaded,) = load_document(path,inspection_cache=cache)
        self.assertEqual(loaded['training_methods'],frame['training_methods'])
        rows = inspect_frame(board,loaded,image,image,IDENTITY,reference_cache=cache[0])
        self.assertTrue(all(r['status']=='В допуске' for r in rows))
        self.assertGreater(rows[0]['example_count'],1)
        loaded['rules']['a']['threshold'] = 1
        self.assertEqual(inspect_frame(board,loaded,image,image,IDENTITY)[0]['example_count'],rows[0]['example_count'])
        loaded['rules']['a']['paste_edge'] += 1
        self.assertGreater(inspect_frame(board,loaded,image,image,IDENTITY)[0]['example_stale'],0)
        frame['training_methods']['c'] = 'edge'
        rejected = automatic_component(board,[frame],0,'U',rules,files)
        self.assertNotIn('c',rejected.frame['rules'])
        self.assertIn('10.png · № 3',rejected.review)
        saved = contact_rule(threshold=120, void_contrast=37, void_margin=2)
        existing = dict(frame, rules={'b':saved}, targets=['U'])
        changed = train_series(board,existing,'U',{'b':dict(saved,pad_method='edge')},files[:3],automatic=True).frame['rules']['b']
        self.assertEqual((changed['pad_method'],changed['void_contrast'],changed['void_margin']),('edge',37,2))

    def test_auto_calibrates_threshold_preserving_fill_and_defect_detection(self):
        data = self.base.copy()
        data[36:67,53:83] = 198
        data[42:62,58:78] = 148
        data[44:60,60:76] = 53
        image = Image.fromarray(data)
        f = make_frame('10.png', image, {'kind':'8bit'}, IDENTITY, [])
        rule = contact_rule(threshold=168, fill_min=75, fill_max=106, void_threshold=180)
        f.update(targets=['U'], rules={'b':rule})
        files = []
        for i in range(5):
            dest = self.root/f'cal-{i}.png'
            values = data.copy()
            values[14,10+i] = i
            Image.fromarray(values).save(dest)
            files.append(dest)
        result = automatic_component(self.board, [f], 0, 'U', {'b':rule}, files)
        tuned = result.frame['rules']['b']
        self.assertLess(tuned['threshold'], 148)
        self.assertEqual((tuned['fill_min'],tuned['fill_max'],tuned['bridge_max']), (75,106,0))
        self.assertTrue(all((c['before'],c['after']) == (0,1) for c in result.checks))
        data[40:64,56:80] = 230
        row, = inspect_frame(self.board, result.frame, image, Image.fromarray(data), IDENTITY,
                             preview_ref='U', preview_rules={'b':tuned})
        self.assertIn('Контакт не найден', row['reasons'])

    def test_round_guide_with_attached_projection_learns_the_body_and_still_detects_a_bridge(self):
        ball = Point(69.5,75.5).buffer(10.4,quad_segs=32)
        board = Board({'a':ball, 'b':Point(98,75).buffer(9)}, {'U':dict(
            x=82,y=75,angle=0,part='IC',side='TOP',pins=['a','b'])})
        def capture(i):
            data = np.random.default_rng(12).integers(218,235,(130,150),dtype='uint8')
            cv2.line(data,(50,35+i),(50,73),50+i,5)
            cv2.line(data,(50,73),(64,75),50+i,3)
            cv2.circle(data,(69,75),10,62+i,-1)
            cv2.circle(data,(98,75),9,65,-1)
            seam = data[:,58]
            seam[seam < 80] = 128+i
            return data
        ref = Image.fromarray(capture(0))
        frame = make_frame('шар',ref,{'kind':'8bit'},IDENTITY,[])
        files = []
        for i in range(1,7):
            path = self.root/f'шар-{i}.png'
            Image.fromarray(capture(i)).save(path)
            files.append(path)
        result = automatic_component(board,[frame],0,'U',{'a':contact_rule()},files)
        rule = result.frame['rules']['a']
        self.assertLess(rule['threshold'],128)
        self.assertEqual(rule['pad_method'],'paste')
        nominal = shape(result.frame['outlines']['a'])
        self.assertGreater(nominal.intersection(ball).area / nominal.union(ball).area,.9)
        self.assertEqual([c['after'] for c in result.checks],[1,1,1])
        defect = capture(2)
        cv2.line(defect,(69,75),(98,75),60,3)
        row, = inspect_frame(board,result.frame,ref,Image.fromarray(defect),IDENTITY,
                             preview_ref='U',preview_rules={'a':rule})
        self.assertIn('Перемычка',row['reasons'])
        session = result.sessions[0]
        draft = dict(session.frame,outlines=session.frame['outlines'] | {'a':mapping(ball)})
        trial = retrain_review_pad(session,'a',rule,session.training,draft=draft,progress=lambda _:None)
        self.assertEqual(trial.frame['outlines']['a'],mapping(ball))
        self.assertTrue(all(rows['a']['status']=='В допуске' for rows in trial.rows))
        basis = contour_basis(ball,trial.frame['rules']['a']['threshold'])
        examples = trial.frame['examples']
        self.assertTrue(examples)
        self.assertTrue(all(e['contours']['a']['basis']==basis and e['id'] not in session.reserved for e in examples))

    def test_auto_creates_and_validates_a_repeated_new_capture_profile(self):
        frame = make_frame('10.png', self.image, {'kind':'8bit'}, IDENTITY, [])
        files = []
        for name, base in [('sharp', self.base), ('soft', cv2.GaussianBlur(self.base, (0,0), 1.7))]:
            for i in range(4):
                values = base.copy()
                values[8,12+i] = i
                dest = self.root/f'{name}-{i}.png'
                Image.fromarray(values).save(dest)
                files.append(dest)
        previews = []
        def observe(fraction, label, photo, bounds=None, paths=()):
            self.assertTrue(0 <= fraction <= 1)
            self.assertEqual(photo.size, self.image.size)
            previews.append((fraction, bounds, bool(paths)))
        result = automatic_component(self.board, [frame], 0, 'U', {'b':contact_rule()}, files, observe=observe)
        self.assertTrue(any(bounds and paths for _,bounds,paths in previews))
        self.assertGreater(max(f for f,_,_ in previews), .9)
        self.assertEqual(set(result.profiles), {0, 1})
        self.assertGreater(result.profiles[0]['auto_capture']['detail'], result.profiles[1]['auto_capture']['detail'])
        self.assertEqual(result.profiles[1]['auto_capture']['source'], '10.png')
        training = {photo_id(reference_image(f, original=True)) for f in result.profiles.values()}
        training.update(e['id'] for f in result.profiles.values() for e in f['examples'])
        for check in result.checks:
            with Image.open(self.root/check['name'].rsplit(' / ',1)[-1]) as image:
                self.assertNotIn(photo_id(image), training)

        pause = Event()
        def pause_on_training(message):
            if message.startswith('Обучение ·'):
                pause.set()
        first = automatic_component(self.board, [frame], 0, 'U', {'b':contact_rule()}, files, pause_on_training, pause=pause)
        self.assertIsInstance(first, AutoRun)
        self.assertIsNotNone(first.seed)
        path = self.root/'между этапами.axitrain'
        save_session(path, self.board, [frame], first.report.sessions, None, run=first)
        for source in files:
            source.rename(source.with_suffix('.moved'))
        board, frames, _, state = load_session(path)
        pause.clear()
        with patch('series_training.train_series', wraps=train_series) as fit:
            second = continue_automatic(board, frames, state['run'], lambda _:pause.set(), pause=pause)
            self.assertEqual(fit.call_count, 1)  # The fitted seed was already in the file.
        self.assertEqual(list(second.report.sessions), [0])
        self.assertEqual([task['index'] for task in second.remaining], [1])
        save_session(path, board, frames, second.report.sessions, None, run=second)
        board, frames, _, state = load_session(path)
        resumed = continue_automatic(board, frames, state['run'], lambda _:None)
        self.assertEqual(resumed.checks, result.checks)
        self.assertEqual(resumed.messages, result.messages)
        self.assertEqual(resumed.review, result.review)
        for i, session in resumed.sessions.items():
            self.assertIs(session.frame, resumed.profiles[i])
            self.assertEqual(session.frame['rules'], result.profiles[i]['rules'])
            self.assertEqual([p.key for p in session.photos], [p.key for p in result.sessions[i].photos])

    def test_auto_reverts_one_pad_even_if_the_board_total_improves(self):
        pixels = self.base.copy()
        pixels[37:67,52:110] = 202
        for left, right in ((60,76), (90,102)):
            pixels[43:61,left-1:right+1] = 148
            pixels[44:60,left:right] = 53
        frame = make_frame('10.png', Image.fromarray(pixels), {'kind':'8bit'}, IDENTITY, [])
        frame.update(targets=['U'], rules={'a': self.rules['a']}, outlines={'c':mapping(self.board.pads['c'])})
        for pin in ('b','c'):
            frame['rules'][pin] = contact_rule(threshold=168, fill_min=75, fill_max=106, void_threshold=190)
        files = []
        for i in range(5):
            path = self.root/f'variation-{i}.png'
            sample = pixels.copy()
            sample[8,10+i] = i
            if i == 4:
                sample[42:62,88:104] = 202
                sample[44:60,90:102] = 160
            Image.fromarray(sample).save(path)
            files.append(path)
        frame = train_series(self.board, frame, 'U', {p:frame['rules'][p] for p in ('a','c')}, files[:3]).frame
        original = deepcopy(frame)
        rules = {p:frame['rules'][p] for p in ('b','c')}
        result = automatic_component(self.board, [frame], 0, 'U', rules, files)
        by_name = {c['name'].split(' / ')[-1]:c for c in result.checks}
        counts = [(c['before'],c['candidate_after'],c['after']) for c in (by_name[p.name] for p in files[3:])]
        self.assertEqual(counts, [(0,2,1), (1,1,2)])
        self.assertEqual((result.updated,result.added), (1,3))
        self.assertEqual(set(result.review), {'10.png · № 3'})
        self.assertLess(result.frame['rules']['b']['threshold'], 148)
        self.assertEqual(result.frame['rules']['c'], frame['rules']['c'])
        self.assertEqual(result.frame['outlines'], frame['outlines'])
        self.assertEqual(frame, original)
        for before, after in zip(frame['examples'], result.frame['examples'], strict=True):
            self.assertEqual(after['roi'], ['a'])
            self.assertEqual(after['image'], before['image'])
            self.assertEqual(after['contours']['c'], before['contours']['c'])
            self.assertIn('b', after['contours'])
        path = self.root/'частичный результат.json'
        save_document(path,self.board,[result.frame])
        _, (saved,) = load_document(path)
        with Image.open(files[-1]) as sample:
            selected = {p:saved['rules'][p] for p in rules}
            rows = inspect_frame(self.board, saved, reference_image(saved), sample, IDENTITY,
                                 preview_ref='U', preview_rules=selected)
            self.assertEqual([row['status'] for row in rows], ['В допуске']*2)

    def test_mixed_outlines_are_checked_again_with_neighbours(self):
        original = self.frame
        trial = deepcopy(original)
        trial['outlines'] = {pin:mapping(pad.buffer(.5)) for pin,pad in self.board.pads.items()}
        def simulated(board, frame, *args, **kwargs):
            changed = frame['outlines']
            passes = ('a' in changed, 'b' in changed, 'a' not in changed)
            return [dict(index=i, status='В допуске' if passed else 'Отклонение') for i,passed in enumerate(passes,1)]
        result = SeriesResult(trial)
        with patch('series_training.inspect_frame', side_effect=simulated):
            validate_series(self.board, original, result, 'U', self.image, original['rules'],
                            [('плата',self.image,IDENTITY)], automatic=True, complete=True, progress=lambda _:None)
        self.assertEqual(set(result.frame['outlines']), {'b'})
        self.assertEqual(set(result.review), {1,3})
        self.assertEqual(set(result.checks[0]['failures']), {1})

    def test_mixed_rule_can_still_pass_on_six_of_seven(self):
        original = self.frame
        proposed = deepcopy(original)
        for key in ('a','b'):
            proposed['rules'][key]['threshold'] += 1
        def inspect(board, frame, reference, sample, *_, **kwargs):
            a,b = (frame['rules'][key] != original['rules'][key] for key in ('a','b'))
            passed = (a and (b or sample < 6), not b or sample < 3, True)
            return [dict(index=n,status='В допуске' if good else 'Отклонение') for n,good in enumerate(passed,1)]
        controls = [(str(i),i,IDENTITY) for i in range(7)]
        result = SeriesResult(proposed)
        with patch('series_training.inspect_frame',side_effect=inspect):
            validate_series(self.board,original,result,'U',self.image,original['rules'],controls,
                            automatic=True,complete=True,progress=lambda _:None)
        self.assertEqual(result.frame['rules']['a'],proposed['rules']['a'])
        self.assertEqual(result.frame['rules']['b'],original['rules']['b'])
        self.assertEqual(sum(1 not in c['failures'] for c in result.checks),6)

    def test_manual_checks_use_exact_limits_across_boards_and_do_not_train(self):
        self.frame['rules']['b'] = contact_rule(threshold=95,fill_max=105,overlap_min=65,void_threshold=155)
        repeated = self.root/'повтор.png'
        repeated.write_bytes(self.one.read_bytes())
        untouched = deepcopy(self.frame)
        silent = lambda _:None
        nominal = self.shot('номинальная',120,60,76)
        with patch('series_training.train_series',side_effect=AssertionError('manual check fitted a rule')):
            result = check_only_component(self.board,[self.frame],0,'U',self.frame['rules'],
                                          [self.one,nominal,repeated,self.root/'пропущенный кадр.png'])
            session = result.sessions[0]
            self.assertEqual(len(session.photos),2)
            self.assertEqual(session.expected_controls,3)
            self.assertFalse(result.profiles)
            self.assertEqual([p.rows['b']['status'] for p in session.photos],['Отклонение','В допуске'])
            trial = session.check('b', dict(session.rule('b'),fill_max=130),progress=silent)
            self.assertEqual([r['b']['status'] for r in trial.rows],['В допуске']*2)
            self.assertEqual(trial.frame['rules']['b']['threshold'],95)
            self.assertIs(trial.frame.get('examples'),self.frame.get('examples'))
            self.assertIs(trial.rows[0]['a'],session.photos[0].rows['a'])
            roi = session.check('b',dict(session.rule('b'),pad_method='roi'),progress=silent)
            self.assertTrue(all(r['b']['roi_match'] is not None for r in roi.rows))
            self.assertEqual(self.frame,untouched)
            session.accept(trial)
            self.assertRaises(ValueError,session.accept,roi)
            self.assertEqual(session.photos[0].rows['b']['status'],'В допуске')

    def test_roi_defaults_in_new_and_existing_recipes(self):
        rule = contact_rule(pad_method='roi')
        self.assertEqual((rule['roi_delta'], rule['roi_min']), (30, 69))
        for key,method in [('a','roi'),('b','paste')]:
            self.frame['rules'][key].update(pad_method=method, roi_delta=20, roi_min=90)
        path = self.root/'legacy.json'
        save_document(path,self.board,[self.frame])
        _, (frame,) = load_document(path)
        self.assertEqual([(r['roi_delta'],r['roi_min']) for r in (frame['rules']['a'],frame['rules']['b'])],
                         [(20,90),(30,69)])

    def test_edited_roi_rechecks_paste_across_bridge(self):
        values = self.base.copy()
        values[48:51,75:96] = 40
        path = self.root/'bridge.png'
        Image.fromarray(values).save(path)
        session = check_only_component(self.board,[self.frame],0,'U',self.frame['rules'],
                                       [path],auto_light=False).sessions[0]
        draft = dict(self.frame, outlines={'b':mapping(box(52,38,60,44))})
        trial = session.check('b',contact_rule(pad_method='roi'),draft=draft,progress=lambda _:None)
        self.assertEqual(trial.rows[0], self.rows(trial.frame, values))
        self.assertIs(trial.rows[0]['a'],session.photos[0].rows['a'])
        self.assertGreater(session.photos[0].rows['c']['bridge'],trial.rows[0]['c']['bridge'])

    def test_explicit_single_pad_roi_training_keeps_controls_out_and_can_be_rechecked(self):
        report = check_only_component(self.board,[self.frame],0,'U',self.frame['rules'],[self.control,self.two],auto_light=False)
        session = report.sessions[0]
        repeat = self.root/'контроль под другим именем.png'
        repeat.write_bytes(self.control.read_bytes())
        sibling = self.shot('годная',111,57,76)
        rule = dict(session.rule('a'),pad_method='roi')
        silent = lambda _:None
        self.assertRaises(ValueError,retrain_review_pad,session,'a',rule,[repeat],progress=silent)
        trial = retrain_review_pad(session,'a',rule,[self.one,sibling,repeat],progress=silent)
        self.assertEqual(len(trial.frame['examples']),2)
        for e in trial.frame['examples']:
            self.assertEqual(e['roi'],['a'])
            self.assertNotIn(e['id'],session.reserved)
            self.assertFalse(e['contours'])
        with patch('series_training.train_series',side_effect=AssertionError('refitted a preview')):
            checked = session.check('a',dict(rule,roi_min=92),draft=trial.frame,progress=silent)
        self.assertIs(checked.frame['examples'],trial.frame['examples'])
        self.assertEqual(checked.rows[0]['a']['roi_match'],100)
        self.assertFalse(session.frame.get('examples'))

    def test_bulk_parameter_changes_only_one_field_and_rechecks_each_board_once(self):
        self.frame['rules']['c'] = contact_rule(void_contrast=18)
        frame = train_series(self.board,self.frame,'U',self.rules,[self.one]).frame
        report = check_only_component(self.board,[frame],0,'U',frame['rules'],[self.two,self.control],auto_light=False)
        session = report.sessions[0]
        original = deepcopy(frame)
        with patch('review_series.inspect_frame',wraps=inspect_frame) as measure, \
                patch('series_training.train_series',side_effect=AssertionError('bulk update trained a pad')):
            trial = session.check_parameter('fill_max','115,0',progress=lambda _:None)
        self.assertEqual(measure.call_count,len(session.photos))
        self.assertEqual(set(trial.pins),{'b','c'})
        self.assertEqual(frame,original)
        self.assertIs(trial.frame['examples'],frame['examples'])
        self.assertIs(trial.frame['outlines'],frame['outlines'])
        self.assertEqual(trial.frame['rules'],{
            k:(r | {'fill_max':115.} if k in ('b','c') else r) for k,r in original['rules'].items()})
        session.accept(trial)
        probe = session.check_parameter('void_threshold',125,progress=lambda _:None)
        self.assertEqual(probe.pins,('b',))
        self.assertEqual(probe.frame['rules']['b'],trial.frame['rules']['b'] | {'void_threshold':125})
        self.assertIs(probe.frame['rules']['a'],trial.frame['rules']['a'])
        self.assertIs(probe.frame['rules']['c'],trial.frame['rules']['c'])
        for photo, rows in zip(session.photos,probe.rows,strict=True):
            direct = inspect_frame(self.board,probe.frame,reference_image(frame),photo.image,photo.matrix)
            self.assertEqual(rows,{r['pin']:r for r in direct})
        session.accept(probe)
        cleared = session.check_parameter('void_contrast',None,progress=lambda _:None)
        self.assertEqual(cleared.pins,('c',))
        self.assertEqual(cleared.frame['rules']['c'],{k:v for k,v in probe.frame['rules']['c'].items() if k!='void_contrast'})
        repeat = session.check_parameter('fill_max',115,progress=lambda _:None)
        self.assertFalse(repeat.pins)
        self.assertIs(repeat.frame,session.frame)
        self.assertEqual(session.check_parameter('roi_min',91,progress=lambda _:None).pins,('a',))

    def test_bulk_parameter_preserves_untrained_pads_and_rejects_conflicting_limits_atomically(self):
        defaults = self.frame['rules'].copy()
        del self.frame['rules']['a']
        self.frame['rules']['c'] = contact_rule(fill_min=125,fill_max=145)
        session = check_only_component(self.board,[self.frame],0,'U',defaults,[self.control]).sessions[0]
        before = deepcopy(self.frame)
        with self.assertRaisesRegex(ValueError,'№ 3'):
            session.check_parameter('fill_max',115,progress=lambda _:None)
        self.assertEqual(session.frame,before)
        trial = session.check_parameter('fill_max',150,progress=lambda _:None)
        self.assertNotIn('a',trial.frame['rules'])
        self.assertEqual(trial.rows[0]['a']['status'],'Не обучена')
        self.assertRaises(ValueError,session.check_parameter,'roi_min',85,progress=lambda _:None)

    def test_success_is_a_strict_share_of_boards_for_each_pad(self):
        original = self.frame
        self.assertEqual(required_passes(375,'18,4'),70)
        def run(total, successes, old_passes, limit=70, available=None):
            # Pad a recovers additional boards even though it loses the last one.
            trial = deepcopy(original)
            for r in trial['rules'].values():
                r['threshold'] += 1
            def inspect(board, frame, reference, sample, *_, **kwargs):
                rows = []
                for n,k in enumerate(('a','b','c'),1):
                    changed = frame['rules'][k]['threshold'] != original['rules'][k]['threshold']
                    passed = sample in (successes if changed else old_passes)[k]
                    rows.append(dict(index=n,status='В допуске' if passed else 'Отклонение'))
                return rows
            count = total if available is None else available
            controls = [(str(i),i,IDENTITY) for i in range(count)]
            result = SeriesResult(trial)
            with patch('series_training.inspect_frame',side_effect=inspect):
                validate_series(self.board,original,result,'U',self.image,original['rules'],controls,
                                automatic=True,complete=count==total,expected_controls=total,
                                min_success=limit,progress=lambda _:None)
            return {k for k in original['rules'] if result.frame['rules'][k]!=original['rules'][k]}
        proposed = dict(a=range(6),b=range(6),c=range(4))
        old = dict(a={0,1,6},b=range(7),c=())
        self.assertEqual(run(7,proposed,old),{'a'})
        self.assertEqual(run(7,proposed,old,limit=90),set())
        self.assertEqual(run(10,dict(a=range(7),b=range(8),c=()),dict(a=(),b=(),c=())),{'b'})
        self.assertEqual(run(7,dict(a=range(5),b=range(4),c=()),dict(a=(),b=(),c=()),available=5),{'a'})
        self.assertEqual(run(7,dict(a=range(7),b=range(6),c=()),dict(a=(),b=(),c=()),limit=100),{'a'})
