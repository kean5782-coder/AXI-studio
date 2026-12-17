# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Event
from unittest.mock import patch

from PIL import Image
from shapely.geometry import box, mapping

from cad import Board, IDENTITY
from inspection import make_frame
from order_inspection import Capture, board_summary, capture_groups, capture_rules, check_capture, match_photo, order_sources, violations
from order_panel import inspect_order
from result_archive import connection, create_archive, read_archive, read_board, read_photo, save_capture, save_single
from series_training import capture_name


class OrderInspection(unittest.TestCase):
    def test_out_of_order_frames_keep_their_positions_and_cancel_as_one_board(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', LOCALAPPDATA=tmp):
            folder = Path(tmp)/'serial'
            folder.mkdir()
            board = Board({'a':box(2,2,7,7)}, {'U':dict(x=4,y=4,angle=0,pins=['a'])})
            photo = Image.new('L',(12,12),160)
            frames = [make_frame(name, photo, {'kind':'8bit'}, IDENTITY, []) for name in ('a.png','b.png')]
            for frame in frames:
                frame.update(targets=['U'], rules={'a':dict(threshold=90, area_delta=5, gray_delta=5)})
                (folder/frame['name']).touch()
            for cancel in (False, True):
                written, stop, events = Event(), Event(), Queue()
                def measure(board, frames, indices, *args, **kw):
                    i, = indices
                    if i == 0:
                        self.assertTrue(written.wait(3))
                    return Capture(i, folder/frames[i]['name'], IDENTITY, photo=photo), [
                        dict(ref='U', pin='a', status='В допуске', index=1)]
                def save(db, number, pos, capture, rows):
                    save_capture(db, number, pos, capture, rows)
                    if pos == 1:
                        if cancel:
                            stop.set()
                        written.set()
                with patch('order_panel.FRAME_WORKERS', 2), patch('order_panel.check_capture', measure), patch('order_panel.save_capture', save):
                    inspect_order(folder, board, frames, True, events, stop)
                messages = dict(events.queue)
                archive, names = messages['boards']
                self.assertEqual(names, ['serial'])
                self.assertIn('error' if cancel else 'done', messages)
                self.assertEqual([c.index for c, _ in read_board(archive, 0)], [] if cancel else [0,1])
                self.assertEqual(read_archive(archive)[2][0][1], None if cancel else 'В допуске: 1')

    def test_archive_preserves_repeated_measurements_and_rolls_back_incomplete_board(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', LOCALAPPDATA=tmp):
            board = Board({'a':box(2, 2, 5, 5)}, {'U':dict(x=3, y=3, angle=0, pins=['a'])})
            image = Image.new('L', (10, 10), 153)
            frame = make_frame('ref.png', image, {'kind':'8bit'}, IDENTITY, [])
            rows = [dict(ref='U', pin='a', index=1, status='В допуске', fill=98)]
            first = save_single(board, frame, '1.png', image, IDENTITY, rows, 'По точкам')
            rows[0].update(status='Отклонение', fill=53)
            image.putpixel((3, 3), 22)
            second = save_single(board, frame, '1.png', image, IDENTITY, rows, 'По точкам')
            self.assertNotEqual(first, second)
            self.assertEqual(read_archive(first)[2], [('1.png', 'В допуске: 1')])
            capture, saved = read_board(first, 0)[0]
            self.assertEqual((capture.note, saved[0]['fill'], read_photo(first, 0, 0).getpixel((3, 3))),
                             ('По точкам', 98, 153))
            self.assertEqual(read_board(second, 0)[0][1], rows)
            self.assertEqual(read_photo(second, 0, 0).getpixel((3, 3)), 22)

            path = create_archive('Заказ', board, [frame], ['Плата 1'])
            with self.assertRaises(InterruptedError):
                with connection(path, 'rw') as db:
                    save_capture(db, 0, 0, Capture(0, photo=image), rows)
                    raise InterruptedError()
            self.assertEqual(read_archive(path)[2], [('Плата 1', None)])
            self.assertEqual(read_board(path, 0), [])

    def test_flat_sources_and_unambiguous_frame_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('10.png', '2.bmp', 'notes.txt'):
                (folder/name).touch()
            flat = order_sources(folder, True)
            self.assertEqual([name for name, _, _ in flat], ['2.bmp', '10.png'])
            self.assertEqual(match_photo(flat[0][1], 'sample.png', True), folder/'2.bmp')
            (_, images, _), = order_sources(folder, False)
            self.assertEqual(match_photo(images, '2.tif', False), folder/'2.bmp')
            with self.assertRaisesRegex(ValueError, 'несколько'):
                match_photo([*images, folder/'2.jpg'], '2.tif', False)

    def test_board_in_one_numbered_scan_keeps_its_serial(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            board = folder/'board-01'
            scan = board/'Сканирование 2'
            scan.mkdir(parents=True)
            image = scan/'10.png'
            image.touch()
            self.assertEqual(order_sources(folder, False), [('board-01', [image], '')])
            (board/'Сканирование 3').mkdir()
            (name, images, error), = order_sources(folder, False)
            self.assertEqual((name, images), ('board-01', []))
            self.assertIn('несколько', error)
            direct = board/'10.png'
            direct.touch()
            self.assertEqual(order_sources(folder, False), [('board-01', [direct], '')])

    def test_auto_profiles_share_a_capture_and_unreadable_photo_is_reported(self):
        photo = Image.new('L', (80, 80))
        first = make_frame('10 (1).png', photo, {'kind':'8bit'}, IDENTITY, [])
        first.update(targets=['U'], auto_capture=dict(source='10 (1).png', detail=20))
        other = dict(first, name='10 (1).png (резкость 40)', auto_capture=dict(source='10 (1).png', detail=40))
        third = dict(first, targets=['V'])
        self.assertEqual(capture_groups([first, other, third]), [[0,1],[2]])
        self.assertEqual(capture_name(dict(name=other['name'])), '10 (1).png')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'10 (1).png'
            path.write_bytes(b'not an image')
            _, rows = check_capture(Board(), [first,other], [0,1], [path], False, True, lambda i: photo, {})
            self.assertEqual(rows[0]['status'], 'Не проверен')

    def test_overlapping_captures_use_full_component_then_pad_clearance(self):
        photo = Image.new('L', (100, 100))
        board = Board({p:box(x, 45, x+4, 55) for p,x in [('a', 4), ('b', 42), ('c', 120)]},
                      {'U':dict(pins=['a','b']), 'V':dict(pins=['c'])})
        full = make_frame('full.png', photo, {'kind':'8bit'}, IDENTITY, [])
        full.update(targets=['U','V'], rules=dict.fromkeys(board.pads, {'threshold':90}))
        partial = dict(full, name='edge.png', matrix=(1,0,0,1,-30,0))
        frames = [partial, full]
        def selected():
            rules = capture_rules(board, frames, capture_groups(frames))
            return [set(rules[i]) for i in range(len(frames))]
        self.assertEqual(selected(), [{'c'}, {'a','b'}])
        # A large component spans the two captures. Keep each unique pad and use its deepest view for b.
        board.parts = {'U':dict(pins=['a','b','c'])}
        for frame in frames:
            frame['targets'] = ['U']
        self.assertEqual(selected(), [{'c'}, {'a','b'}])
        # An excluded or untrained nominal view cannot displace a trained measurement.
        full['local_ignore'] = {'U':[mapping(board.pads['b'])]}
        self.assertEqual(selected(), [{'b','c'}, {'a'}])
        full['local_ignore'] = {}
        full['auto_capture'] = dict(source='full.png', detail=20)
        frames.append(dict(full, rules={'a':full['rules']['a']}, auto_capture=dict(source='full.png', detail=40)))
        self.assertIn('b', selected()[0])

    def test_worst_observation_and_only_violated_limits(self):
        first = dict(ref='U', pin='a', status='В допуске')
        other = dict(first, status='Отклонение', fill=50, shift=12, rule=dict(fill_min=60,fill_max=100,shift_max=12))
        summary = board_summary([(None, [first, dict(first, pin='b', status='Пропущена')]), (None, [other])])
        self.assertEqual(summary, 'Отклонение: 1 · Без замера: 1')
        self.assertEqual(violations(other), ['Заполнение 50.00% (допуск 60–100%)'])
        self.assertEqual(len(violations(dict(rule=dict(area_delta=5, gray_delta=3), area=2, ref_area=12,
                                             gray=12, ref_gray=15))), 1)
