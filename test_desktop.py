# SPDX-FileCopyrightText: 2026 kean5782-coder
# SPDX-License-Identifier: GPL-3.0-or-later
"""Запустить явно на Windows: python test_desktop.py. Проверяет рабочие окна Tk."""

import csv
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np
import cv2
from PIL import Image, ImageColor
from shapely.geometry import Point, box, mapping, shape

from app import AboutDialog, AlignmentDialog, GROUP_COLOR, PadDimensionsDialog, PnpDialog, Studio, ToneDialog
from cad import Board, IDENTITY, xy
from contacts import contact_rule
from imaging import NEUTRAL, adjust_photo
from inspection import load_document, make_frame, save_document
from order_inspection import check_capture
from pad_review import OutlineDialog
from photo_training import BACKGROUND, SOLDER, VOID, PhotoDialog
from series_dialog import BoardPicker, ComponentPicker, SeriesDialog, choose_board_photos
from series_training import automatic_component
from test_imaging import board_image
from test_workflow import GERBER, PNP
from training import pad_geometry
from views import PAD, PNP as PAD_COLOR, ReferenceDialog, SELECT, SKIPPED_COLOR
from references import ReferenceEditor


def check_local_references(app, folder):
    photos = folder / 'References'
    photos.mkdir()
    Image.new('L', (60, 40), 200).save(photos/'!Zone.png')
    Image.new('L', (30, 30), 130).save(photos/'Alt.png')
    parts = {r: dict(ref=r, part='IC', side='TOP', x=x, y=0, angle=0, pins=[])
             for r,x in [('U1',0),('U2',12),('U3',24)]}
    board = Board({'p':box(-1,-1,1,1)}, parts)
    app.install(board, [], None)
    with patch('app.filedialog.askdirectory', return_value=str(photos)):
        app.import_references()
    app.update()
    data = board.references['photos']
    assert app.pending_key is None and list(data) == ['zone', 'alt']
    assert not data['alt']['positions'] and not data['zone']['positions']
    app.board_ref = 'U1'
    def correct():
        editor = next(w for w in app.winfo_children() if isinstance(w, ReferenceEditor))
        editor.edit('add')
        editor.ref.set('U3')
        editor.edit('add')
        editor.rows.selection_set(1)
        editor.ref.set('U2')
        editor.edit('replace')
        editor.frame_box.set('alt')
        editor.refresh()
        editor.edit('add')
        editor.rows.selection_set(0)
        editor.edit('remove')
        editor.ref.set('U3')
        editor.edit('add')
        editor.ok()
    app.after(25, correct)
    app.edit_references()
    assert app.frame is None and app.pending_key == 'zone' and app.reference.size == (60, 40)
    assert app.frame_combo.current() == 0 and not app.test_combo['values']
    assert [p['ref'] for p in data['zone']['positions']] == ['U1','U2']
    assert [p['ref'] for p in data['alt']['positions']] == ['U3']
    view = app.board_view
    app.mask_on.set(False)
    view.fit((-5,-5,30,5))
    app.update()
    assert view.tk.call(str(view.image_tk), 'get', *map(round,view.screen((0,0)))) != ImageColor.getrgb(view.cget('bg'))
    app.mask_on.set(True)
    path = folder / 'selected.map.json'
    save_document(path, board, bound_only=True)
    app.open_path(path)
    app.inspect_ref.set('U3')
    app.choose_training_component()
    assert app.pending_key == 'alt' and app.reference.size == (30,30)
    app.frame_combo.current(0)
    app.choose_reference_frame()
    def align():
        dlg = next(w for w in app.winfo_children() if isinstance(w, AlignmentDialog))
        dlg.left_pts, dlg.right_pts = [(0,0),(12,0)], [(10,20),(46,20)]
        dlg.accept()
    app.after(25, align)
    app.realign()
    assert app.frame['targets'] == ['U1','U2'] and app.pending_key is None and len(app.test_combo['values']) == 1
    recipe = folder/'selected.recipe.json'
    save_document(recipe, app.board, app.frames)
    app.open_path(recipe)
    assert list(app.pending_photos()) == ['alt'] and app.board.references['photos']['zone']['image'] == app.frame['image']
    replacement = folder/'Плата 2'
    replacement.mkdir()
    Image.new('L', (30,30), 175).save(replacement/'Alt.png')
    before = app.frames
    with patch('app.filedialog.askdirectory', return_value=str(replacement)):
        try:
            app.change_reference_board()
        except ValueError as error:
            assert 'zone' in str(error)
        else:
            raise AssertionError('Принята папка без совмещённого кадра')
        assert app.frames is before and not app.dirty
        Image.new('L', (60, 40), 220).save(replacement/'Zone.png')
        # Low-detail frames require manual registration. Cancelling leaves the whole program intact.
        original_wait = app.wait_window
        def cancel_alignment(window):
            if isinstance(window, AlignmentDialog):
                window.destroy()
            else:
                return original_wait(window)
        with patch.object(app, 'wait_window', side_effect=cancel_alignment):
            app.change_reference_board()
        assert app.frames is before and not app.dirty and app.reference.getpixel((0,0)) == 200
        def place(window):
            if isinstance(window, AlignmentDialog):
                window.left_pts = [(10,20),(46,20)]
                window.right_pts = [(12,19),(48,19)]
                window.accept()
            else:
                return original_wait(window)
        with patch.object(app, 'wait_window', side_effect=place):
            app.switch_board_button.invoke()
    assert app.reference_folder == replacement and app.reference.getpixel((0,0)) == 220
    np.testing.assert_allclose(xy(app.frame['matrix'], (0,0)), (12,19))
    assert app.frame['targets'] == ['U1','U2'] and app.pending_photos()['alt']['positions'] == data['alt']['positions']
    app.save()
    app.open_path(recipe)
    assert app.frame['reference_board']['label'] == replacement.name and app.reference_folder == replacement
    assert app.board.references['photos']['zone']['image'] == app.frame['image']
    assert str(folder) not in recipe.read_text(encoding='utf-8')
    app.install(Board(), [], None)


def gesture(view, event, point):
    x, y = view.screen(point)
    view.event_generate(event, x=round(x), y=round(y))


def check_live_gerber_pan(app):
    view = app.board_view
    x0, y0, x1, y1 = app.board.pads['1'].bounds
    edge = x1, (y0+y1)/2
    view.fit_bounds = None
    view.scale = 20
    view.ox, view.oy = -30-edge[0]*20, 120+edge[1]*20
    view.refresh()
    app.update()
    previous = view.image_tk
    view.event_generate('<ButtonPress-3>', x=50, y=100)
    view.event_generate('<B3-Motion>', x=150, y=100)
    deadline = time.monotonic()+2
    while view.image_tk is previous and time.monotonic() < deadline:
        app.update()
    # The original image ended at x=0. This pad must appear while RMB is still down.
    assert view.image_tk is not previous
    x, y = map(round, view.screen(edge))
    assert view.tk.call(str(view.image_tk), 'get', x, y) == ImageColor.getrgb(PAD)
    view.event_generate('<ButtonRelease-3>', x=150, y=100)
    app.fit_board()


def check_remembered_folders(app, folder):
    projects = []
    board = Board({'p':box(1,1,2,2)}, {'D3':dict(x=1.5, y=1.5, part='D', side='TOP', angle=0, pins=['p'])})
    for n in (1, 2):
        project = folder / f'Модель {n}' / 'Плата.map.json'
        photos = project.parent / 'Снимки'
        photos.mkdir(parents=True)
        Image.new('L', (8,8)).save(photos / f'{n}.png')
        save_document(project, board)
        app.open_path(project)
        assert app.path is None and app.reference_folder is None
        with patch('app.filedialog.askdirectory', return_value=str(photos)):
            app.choose_reference_folder()
        assert not app.dirty
        projects.append((project, photos))
    for project, photos in projects:
        app.open_path(project)
        assert app.reference_folder == photos and list(app.zone_photos.values()) == [[next(photos.iterdir()).name]]
    project, photos = projects[0]
    Image.new('L', (8,8)).save(photos / '26.png')
    app.open_path(project)
    assert app.zone_photos[26] == ['26.png']
    recipe = project.with_suffix('.recipe.json')
    with patch('app.filedialog.asksaveasfilename', return_value=str(recipe)):
        assert app.save()
    with patch('app.filedialog.askdirectory', return_value=''):
        app.choose_reference_folder()
    moved = photos.rename(project.parent / 'Новые снимки')
    app.open_path(recipe)
    assert app.reference_folder == photos and app.zone_photos is None and 'недоступна' in app.offer_label.cget('text')
    moved.rename(photos)
    app.open_path(recipe)
    assert app.zone_photos[26] == ['26.png']
    with patch('app.filedialog.askdirectory', return_value=str(projects[1][1])):
        app.choose_reference_folder()
    app.open_path(project)
    assert app.reference_folder == photos
    app.open_path(recipe)
    assert app.reference_folder == projects[1][1]
    app.install(Board(), [], None)
    assert app.reference_folder is None and not app.zone_photos


def make_zone_pdf(folder):
    """Two labelled rectangles, each with a leader and a circled zone number."""
    commands = []
    for x, label, zone in [(300, 'U17 U42', 4), (700, 'D3', 26)]:
        commands.append(f"""q 1 0 0 1 {x} 500 cm
-50 -30 100 60 re S
BT /F1 12 Tf -12 0 Td ({label}) Tj ET
50 0 m 80 0 l S
80 0 m 80 11 89 20 100 20 c 111 20 120 11 120 0 c
120 -11 111 -20 100 -20 c 89 -20 80 -11 80 0 c S
BT /F1 12 Tf 94 -4 Td ({zone}) Tj ET Q
""")
    stream = ''.join(commands)
    objects = [
        '<< /Type /Catalog /Pages 2 0 R >>',
        '<< /Type /Pages /Count 1 /Kids [3 0 R] >>',
        '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 1000] '
        '/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>',
        '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
        f'<< /Length {len(stream)} >>\nstream\n{stream}endstream',
    ]
    doc = '%PDF-1.4\n'
    xref = 'xref\n0 6\n0000000000 65535 f \n'
    for i, obj in enumerate(objects, 1):
        xref += f'{len(doc):010} 00000 n \n'
        doc += f'{i} 0 obj\n{obj}\nendobj\n'
    doc += xref + f'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(doc)}\n%%EOF\n'
    path = folder / 'zones.pdf'
    path.write_bytes(doc.encode('ascii'))
    return path


def check_zone_preview(app, folder, pdf_path):
    parts = {name: dict(ref=ref, part='IC', x=15, y=15, angle=0, pins=[], side=side)
             for name, ref, side in [('U17', 'U17', 'TOP'), ('БОТ · A/U42', 'U42', 'BOTTOM'),
                                     ('U17000', 'U17000', 'TOP')]}
    parts['D3'] = dict(parts['U17'], ref='D3', x=115, pins=['d'])
    app.install(Board({'d': box(114,14,116,16)}, parts), [], None)
    app.tabs.select(app.train_tab)
    with patch('app.filedialog.askopenfilename', return_value=str(pdf_path)):
        app.choose_zone_pdf()
    preview = app.zone_preview
    for ref in parts:
        app.ref_combo.set(ref)
        app.ref_combo.event_generate('<<ComboboxSelected>>')
        app.update()
        assert preview.ref == parts[ref]['ref']
        assert preview.canvas.winfo_ismapped() and not app.train_view.winfo_ismapped()
        assert len(preview.hits) == (0 if ref == 'U17000' else 1)
        assert (preview.image is None) == (ref == 'U17000')
    assert not preview.map.regions and preview.worker is None
    c = preview.canvas
    with patch.object(preview.map, 'render', wraps=preview.map.render) as render:
        for _ in range(3):
            c.event_generate('<MouseWheel>', x=80, y=100, delta=120)
        app.update()
        assert render.call_count == 1 and preview.zoom > 2
    _, _, crop, old_rect = preview.viewport()
    dx = 30 if crop[0] >= 30 else -30
    c.event_generate('<ButtonPress-3>', x=80, y=100)
    c.event_generate('<B3-Motion>', x=80+dx, y=100)
    app.update()
    assert preview.viewport()[3][0] == old_rect[0]+dx
    assert c.coords(c.find_all()[-1])[0] == old_rect[0]+dx-3
    c.event_generate('<ButtonRelease-3>', x=80+dx, y=100)
    app.zoom_part(app.train_view, 'D3')
    app.update()
    assert preview.center is None
    assert app.current_zones() == [26]
    assert sorted(n for n, _ in preview.map.regions[0]) == [4, 26]
    photos = folder/'Эталоны по зонам'
    photos.mkdir()
    for name in ('Кадр_026.png','126.png','26_1.png','04.bmp','Зона 4.tif'):
        Image.new('L', (50,50), 160).save(photos/name)
    with patch('app.filedialog.askdirectory', return_value=str(photos)):
        app.choose_reference_folder()
    assert app.photo_choice.get() == 'Кадр_026.png' and app.offer_add.instate(['!disabled'])
    app.ref_combo.set('U17')
    app.ref_combo.event_generate('<<ComboboxSelected>>')
    assert set(app.photo_choice.cget('values')) == {'04.bmp','Зона 4.tif'} and app.offer_add.instate(['disabled'])
    app.photo_choice.current(0)
    app.photo_choice.event_generate('<<ComboboxSelected>>')
    assert app.offer_add.instate(['!disabled'])
    app.frames.append(make_frame('4.png', Image.new('L', (50,50)), {'kind':'8bit'}, IDENTITY, []))
    app.select_frame(0)
    app.update()
    assert app.train_view.winfo_ismapped() and preview.canvas.winfo_ismapped()
    app.zone_switch.invoke()
    app.update()
    assert not preview.canvas.winfo_ismapped()
    app.ref_combo.set('D3')
    app.ref_combo.event_generate('<<ComboboxSelected>>')
    assert app.photo_choice.get() == 'Кадр_026.png'
    with patch('app.AlignmentDialog') as dialog, patch.object(app,'wait_window'), \
            patch('app.filedialog.askopenfilename', side_effect=AssertionError('Unexpected file picker')):
        dialog.return_value.result = None
        app.offer_add.invoke()
        assert len(app.frames) == 1
        dialog.return_value.result = ((1,0,0,1,-100,0), [], 0.)
        app.offer_add.invoke()
    assert app.frame['name'] == 'Кадр_026.png' and app.inspect_ref.get() == 'D3'
    assert not app.offer_add.winfo_manager()
    for ref, index in [('U17',0),('D3',1)]:
        app.ref_combo.set(ref)
        app.ref_combo.event_generate('<<ComboboxSelected>>')
        app.update()
        assert app.frame_index == app.frame_combo.current() == index and app.inspect_ref.get() == ref
    dest = folder / 'zones.recipe.json'
    with patch('app.filedialog.asksaveasfilename', return_value=str(dest)):
        app.save()
    app.install(Board(), [], None)
    assert preview.map is None
    app.open_path(dest)
    app.update()
    assert preview.ref == 'U17' and preview.image and app.board.zones_pdf == pdf_path.read_bytes()
    assert app.reference_folder == photos and app.zone_photos[26] == ['Кадр_026.png']
    app.ref_combo.set('D3')
    app.ref_combo.event_generate('<<ComboboxSelected>>')
    assert app.frame_index == 1 and app.inspect_ref.get() == 'D3'
    # A large page can finish indexing after the operator has already chosen a component.
    with patch.object(preview, 'zones', return_value=None):
        app.ref_combo.set('U17')
        app.choose_training_component()
        assert app.frame_index == 1
    preview.event_generate('<<ZoneRegionsReady>>')
    assert app.frame_index == 0 and app.inspect_ref.get() == 'U17'
    app.install(Board(app.board.pads, parts), app.frames, None)
    app.frames[1]['name'] = 'ранее привязанный снимок.png'
    app.frames[1]['targets'] = ['D3']
    app.ref_combo.set('D3')
    app.ref_combo.event_generate('<<ComboboxSelected>>')
    assert app.frame_index == 1 and app.inspect_ref.get() == 'D3'


def check_via_alignment(app, folder):
    def face(x, y, angle):
        center = Point(x, y)
        return Board({'via': center.buffer(1).difference(center.buffer(.45)),
                      'pad': box(x+2, y-.5, x+3, y+.5)}, view_angle=angle)

    def select(start, end):
        gesture(app.board_view, '<ButtonPress-1>', start)
        gesture(app.board_view, '<B1-Motion>', end)
        gesture(app.board_view, '<ButtonRelease-1>', end)

    empty = {'TOP': None, 'BOTTOM': None}
    app.install(Board.stack(face(4, 5, 0), face(21, 13, 30), empty), [], None)
    app.face_view.set('Совмещённо')
    app.change_face()
    app.mask_on.set(False)
    app.datum_button.invoke()
    app.update()
    assert app.face_view.get() == 'TOP' and app.mask_on.get()
    select((5.6, 5), (5.6, 5))
    select((2.8, 3.8), (7.2, 6.2))
    assert app.datums == empty and not app.board_history
    select((2.8, 3.8), (5.6, 6.2))
    np.testing.assert_allclose(app.datums['TOP'], (4, 5))
    assert app.face_view.get() == 'BOTTOM' and app.mode.get() == 'datum'
    app.update()
    select((21.2, 13.1), (21.2, 13.1))
    np.testing.assert_allclose(app.datums['BOTTOM'], (21, 13))
    assert len(app.board_history) == 2
    path = folder/'переходное.recipe.json'
    with patch('app.filedialog.asksaveasfilename', return_value=str(path)):
        app.save()
    app.undo_board()
    assert app.datums['BOTTOM'] is None
    app.open_path(path)
    app.face_view.set('Совмещённо')
    app.change_face()
    app.update()
    for key in ('via', 'BOTTOM:via'):
        np.testing.assert_allclose(app.cad_board.pads[key].centroid.coords[0], (4, 5))
    assert any(app.board_view.itemcget(i, 'text') == 'общая точка'
               for i in app.board_view.find_all() if app.board_view.type(i) == 'text')


def check_review_outline(app, folder):
    ball = Point(53.5,62.5).buffer(10,quad_segs=32)
    board = Board({'a':ball, 'b':box(82,55,94,67)}, {'U':dict(x=54,y=63,part='IC',side='TOP',angle=0,pins=['a','b'])})
    values = np.full((110,130),220,'uint8')
    cv2.circle(values,(53,62),10,55,-1)
    values[55:67,82:94] = 55
    frame = make_frame('шар.png',Image.fromarray(values),{'kind':'8bit'},IDENTITY,[])
    frame.update(targets=['U'],rules={k:contact_rule(threshold=90,fill_min=90,fill_max=110) for k in board.pads},
                 outlines={'a':mapping(ball.union(box(51,26,56,61)))})
    app.install(board,[frame],None)
    app.tabs.select(app.train_tab)
    app.auto_light.set(False)
    rotated = (0,-1,1,0,110,0)
    files = []
    for i in range(2):
        path = folder/f'поворот-{i}.png'
        values[4,8+i] = i
        Image.fromarray(np.rot90(values,-1)).save(path)
        files.append(path)

    def wait_result(dlg):
        deadline = time.monotonic()+12
        while dlg.running and time.monotonic()<deadline:
            dlg.update()
            time.sleep(.01)
        assert not dlg.running

    failures = []
    def review():
        dlg = next(w for w in app.winfo_children() if isinstance(w,SeriesDialog))
        try:
            wait_result(dlg)
            pane = dlg.review_pane
            assert pane.pin == 'a' and pane.row['status']=='Отклонение'
            def edit(mode, points):
                deadline = time.monotonic()+5
                def draw():
                    win = next(w for w in dlg.winfo_children() if isinstance(w,OutlineDialog))
                    if not win.view.winfo_ismapped() and time.monotonic()<deadline:
                        dlg.after(30,draw)
                        return
                    try:
                        win.mode.set(mode)
                        win.begin()
                        for event,point in points:
                            gesture(win.view,event,xy(rotated,point))
                        win.ok()
                        if win.result is None:
                            raise AssertionError((win.points,win.hint.cget('text'),win.view.winfo_ismapped()))
                    except Exception as error:
                        failures.append(error)
                    finally:
                        if win.winfo_exists():
                            win.cancel()
                dlg.after(60,draw)
                pane.outline_button.invoke()
                if failures:
                    raise failures[0]
            polygon = [(47,55),(63,60),(56,69),(49,64)]
            edit('По вершинам',[('<ButtonPress-1>',p) for p in polygon])
            for vertex,expected in zip(pane.geom.exterior.coords,polygon):
                assert np.linalg.norm(np.subtract(vertex,expected))<.4, (vertex,expected,pane.draft is None,pane.photo.matrix)
            assert pane.row is None and pane.apply_button.instate(['disabled'])
            pane.reset()
            assert pane.geom.equals(shape(frame['outlines']['a']))
            edit('Круг',[('<ButtonPress-1>',(53.5,62.5)),('<ButtonRelease-1>',(63.5,62.5))])
            pane.boards.selection_set('1')
            dlg.update()
            assert pane.row is None and pane.geom.hausdorff_distance(ball)<.4
            pane.check_button.invoke()
            wait_result(dlg)
            for photo,rows in zip(pane.session.photos,pane.trial.rows,strict=True):
                assert rows['a']['status']=='В допуске' and rows['b'] is photo.rows['b']
            assert app.frame is frame and not app.frame_history
            pane.apply_button.invoke()
        except Exception as error:
            failures.append(error)
        finally:
            dlg.close()
    with patch('app.filedialog.askopenfilenames',return_value=files), \
            patch('series_training.auto_register',return_value=(rotated,1.)):
        app.after(100,review)
        app.train_series(check_only='files')
    if failures:
        raise failures[0]
    assert len(app.frame_history)==1 and app.dirty
    recipe = folder/'контур основы.json'
    with patch('app.filedialog.asksaveasfilename',return_value=str(recipe)):
        app.save(True)
    _, (saved,) = load_document(recipe)
    assert shape(saved['outlines']['a']).hausdorff_distance(ball)<.4
    app.undo_training()
    assert app.frame['outlines']==frame['outlines']


def check_series_training(app, folder):
    board = Board({'a':box(46,42,68,64)}, {'U':dict(x=57,y=53,part='IC',side='TOP',angle=0,pins=['a'])})
    values = np.random.default_rng(25).integers(85, 235, (160,190), dtype='uint8')
    values[42:64,46:68] = 35
    image = Image.fromarray(values)
    frame = make_frame('10.png', image, {'kind':'8bit'}, IDENTITY, [])
    frame.update(targets=['U'], rules={'a':contact_rule(pad_method='roi', roi_delta=5, roi_min=95)})
    app.install(board, [frame], None)
    app.tabs.select(app.train_tab)
    app.auto_light.set(False)
    app.update()
    photos = []
    for name, level in [('Исправная 1',112), ('Исправная 2',155), ('Отложенная',113)]:
        path = folder/name/'10.png'
        path.parent.mkdir()
        values[42:64,46:68] = level
        Image.fromarray(values).save(path)
        photos.append(path)
    button, = [w for panel in app.train_side.winfo_children() for w in panel.winfo_children()
               if w.winfo_class() == 'TButton' and w.cget('text') == 'По серии плат…']
    assert button.winfo_ismapped()
    def drive():
        dlg = next(w for w in app.winfo_children() if isinstance(w, SeriesDialog))
        dlg.add_paths(photos[:2], 'Обучение')
        dlg.add_paths(photos[2:], 'Контроль')
        dlg.start()
        def finish():
            if dlg.running:
                dlg.after(50, finish)
            else:
                try:
                    assert dlg.preview and dlg.preview.checks[0]['after'] == 1, dlg.report.get('1.0','end')
                    dlg.apply_button.invoke()
                finally:
                    if dlg.winfo_exists():
                        dlg.close()
        dlg.after(50, finish)
    app.after(60, drive)
    button.invoke()
    assert len(app.frame['examples']) == 2 and app.dirty and len(app.frame_history) == 1
    app.raw_sample = Image.open(photos[2]).copy()
    app.run_check(IDENTITY, fit_light=False)
    row, = app.results
    assert row['roi_match'] == 100 and row['example_count'] == 3 and 'Исправная 1' in row['example_name']
    report = folder/'серия.csv'
    with patch('app.filedialog.asksaveasfilename', return_value=str(report)):
        app.export_results()
    with report.open(encoding='utf-8-sig', newline='') as fh:
        exported, = csv.DictReader(fh, delimiter=';')
        assert exported['Лучший образец'] == row['example_name'] and exported['Сравнено образцов'] == '3'
    def cancel():
        dlg = next(w for w in app.winfo_children() if isinstance(w, SeriesDialog))
        dlg.table.selection_set(dlg.table.get_children()[0])
        dlg.remove()
        dlg.close()
    app.after(60, cancel)
    button.invoke()
    assert len(app.frame['examples']) == 2 and len(app.frame_history) == 1
    app.undo_training()
    assert not app.frame.get('examples')
    source = folder/'Автоматическая серия'
    for i in range(5):
        board_folder = source/f'Плата {i}'
        board_folder.mkdir(parents=True)
        values[10,12+i] = i
        values[42:64,46:68] = 112+i
        Image.fromarray(values).save(board_folder/'10.png')
    automatic, = [w for panel in app.train_side.winfo_children() for w in panel.winfo_children()
                  if w.winfo_class() == 'TButton' and w.cget('text') == 'Автообучение компонента…']
    assert automatic.winfo_ismapped()
    def pick_boards():
        picker = next(w for w in app.winfo_children() if isinstance(w,BoardPicker))
        picker.list.selection_clear(0,'end')
        picker.list.selection_set(1,2)
        picker.ok()
    with patch('series_dialog.filedialog.askdirectory',return_value=str(source)):
        app.after(80,pick_boards)
        picked = choose_board_photos(app,'10.png','Контрольные платы')
    assert picked == tuple(source/f'Плата {i}'/'10.png' for i in (1,2))

    def run_automatic(directory, check_pad=False):
        finished = []
        trials = []
        displayed = Event()
        def watch(*args, observe, **kwargs):
            def show(*snapshot):
                observe(*snapshot)
                if not displayed.is_set():
                    assert displayed.wait(3), 'Снимок автообучения не появился в рабочем окне'
            return automatic_component(*args, observe=show, **kwargs)
        def close_report():
            dlg = next(w for w in app.winfo_children() if isinstance(w, SeriesDialog))
            if dlg.running:
                if getattr(dlg,'live_image',None) and dlg.work_bar['value'] < 100:
                    displayed.set()
                dlg.after(40, close_report)
            elif check_pad and not trials and dlg.review_pane:
                pane = dlg.review_pane
                trials.append(None)
                pane.values['roi_min'].set('94')
                pane.check_button.invoke()
                dlg.after(40,close_report)
            elif check_pad and len(trials)==1 and dlg.review_pane:
                pane = dlg.review_pane
                trials.append(pane.trial)
                trials.append((pane.roi.winfo_height(),pane.inputs['roi_min'][0].winfo_ismapped()))
                trials.append(app.frame['rules']['a']['roi_min'])
                pane.values['roi_delta'].set('7')
                pane.inputs['roi_min'][2].invoke()
                pane.bulk_button.invoke()
                dlg.after(40,close_report)
            else:
                if check_pad and dlg.review_pane:
                    pane = dlg.review_pane
                    trials.append((pane.bulk_key.get(),pane.values['roi_delta'].get(),dlg.info.get()))
                finished.append((dlg.preview, dlg.report.get('1.0','end'), dlg.work_bar['value']))
                dlg.close()
        with patch('app.filedialog.askdirectory', return_value=str(directory)), patch('app.automatic_component',watch):
            app.after(70, close_report)
            automatic.invoke()
        result, message, percent = finished[0]
        assert result and result.profiles, message
        assert displayed.is_set() and percent == 100
        assert 'Срабатывания' in message and 'со всеми предложениями' in message
        if check_pad:
            assert len(trials)==5 and trials[1],message
            assert trials[1].frame['rules']['a']['roi_min']==94 and trials[3]==95
            assert trials[2][0]>30 and trials[2][1],trials[2]
            assert trials[4][:2]==('roi_min','7') and 'Срабатывания по серии' in trials[4][2],trials[4]
            assert app.frame['rules']['a']['roi_min']==94 and app.frame['rules']['a']['roi_delta']==5
            assert len(app.frame_history)==2
            app.undo_training()
            assert app.frame['rules']['a']['roi_min']==95
        return result

    result = run_automatic(source,check_pad=True)
    assert len(result.checks) == 2 and app.frame.get('auto_capture')
    assert app.dirty and len(app.frame_history) == 1 and len(app.frame['examples']) == 3
    app.undo_training()
    assert not app.frame.get('auto_capture') and not app.frame.get('examples')

    base = np.random.default_rng(4).integers(180, 240, (160,190), dtype='uint8')
    base[42:64,46:68] = 42
    blank = make_frame('10.png', Image.fromarray(base), {'kind':'8bit'}, IDENTITY, [])
    app.install(board, [blank], None)
    two_modes = folder/'Два режима съёмки'
    two_modes.mkdir()
    for name, pixels in [('sharp', base), ('soft', cv2.GaussianBlur(base, (0,0), 1.7))]:
        for i in range(4):
            photo = pixels.copy()
            photo[8,12+i] = i
            Image.fromarray(photo).save(two_modes/f'{name}-{i}.png')
    with patch('series_training.auto_register', return_value=(IDENTITY, 1.)):
        result = run_automatic(two_modes)
    assert len(app.frames) == len(result.profiles) == 2 and len(app.frame_history) == 1
    app.auto_pose.set(True)
    with patch('app.filedialog.askopenfilename', return_value=str(two_modes/'soft-1.png')), \
            patch('order_inspection.auto_register', return_value=(IDENTITY, 1.)):
        app.open_sample()
    assert app.frame_index == 1 and app.results and app.results[0]['status'] == 'В допуске'
    app.undo_training()
    assert app.frames == [blank] and app.frame_index == app.frame_combo.current() == app.test_combo.current() == 0
    assert not app.frame_history and len(app.frame_combo.cget('values')) == 1

    # Defer through the actual buttons, reload a clean project, then use the saved boards offline.
    checkpoint = folder/'Незаконченный досмотр.axitrain'
    def dialog():
        return next(w for w in app.winfo_children() if isinstance(w, SeriesDialog))
    def wait_result(dlg):
        deadline = time.monotonic()+15
        while dlg.running and time.monotonic()<deadline:
            dlg.update()
            time.sleep(.01)
        assert not dlg.running

    app.install(board, [frame], None)
    with patch('app.filedialog.askdirectory', return_value=str(source)), \
            patch('series_dialog.filedialog.asksaveasfilename', return_value=str(checkpoint)):
        app.after(5, lambda:dialog().defer_button.invoke())
        automatic.invoke()
    assert checkpoint.is_file() and 'отложено' in app.status.get()
    for path in source.glob('*/10.png'):
        path.rename(path.with_suffix('.moved'))

    def reopen(action):
        errors = []
        app.install(Board(), [], None)
        def drive():
            dlg = dialog()
            try:
                action(dlg)
            except Exception as exc:
                errors.append(exc)
            finally:
                if dlg.winfo_exists():
                    dlg.close()
        with patch('app.automatic_component', side_effect=AssertionError('Повтор автообучения')), \
                patch('app.filedialog.askdirectory', side_effect=AssertionError('Повтор выбора папки')), \
                patch('app.filedialog.askopenfilename', return_value=str(checkpoint)):
            app.after(60, drive)
            app.open_file(training=True)
        if errors:
            raise errors[0]

    def rework(dlg):
        wait_result(dlg)
        pane = dlg.review_pane
        history = len(app.frame_history)
        assert history <= 1 and len(pane.session.photos)==2
        assert 'со всеми предложениями' in dlg.report.get('1.0','end')
        pane.values['roi_delta'].set('7')
        pane.check_button.invoke()
        wait_result(dlg)
        pane.apply_button.invoke()
        assert app.frame['rules']['a']['roi_delta']==7 and len(app.frame_history)==history+1
        pane.values['roi_min'].set('94')
        pane.train_button.invoke()
        wait_result(dlg)
        assert pane.trial and pane.draft and pane.trial.frame['rules']['a']['roi_min']==94, pane.outcome.cget('text')
        pane.boards.selection_set('1')
        pane.overlays.set(False)
        dlg.pages.select(1)
        original = checkpoint.read_bytes()
        with patch('training_session.json.dump', side_effect=OSError('Диск заполнен')), \
                patch('series_dialog.messagebox.showerror') as error:
            dlg.defer_button.invoke()
            assert error.called and dlg.winfo_exists() and checkpoint.read_bytes()==original
        with patch('series_dialog.filedialog.asksaveasfilename', return_value=str(checkpoint)):
            dlg.defer_button.invoke()
    reopen(rework)

    def edit_pending(dlg):
        pane = dlg.review_pane
        assert app.frame['rules']['a']['roi_delta']==7 and app.frame['rules']['a']['roi_min']==95
        assert dlg.pages.index('current')==1 and pane.boards.selection()==('1',) and not pane.overlays.get()
        assert pane.draft and pane.trial and pane.trial.original is app.frame
        assert pane.values['roi_min'].get()=='94' and pane.apply_button.instate(['!disabled'])
        dlg.pages.select(pane)
        pane.apply_button.invoke()
        assert app.frame['rules']['a']['roi_min']==94 and app.dirty
        pane.values['roi_delta'].set('7,')
        with patch('series_dialog.messagebox.askyesnocancel', return_value=None):
            dlg.request_close()
            assert dlg.winfo_exists()
        with patch('series_dialog.messagebox.askyesnocancel', return_value=True):
            dlg.request_close()
    reopen(edit_pending)

    def finish(dlg):
        pane = dlg.review_pane
        assert pane.values['roi_delta'].get()=='7,' and pane.trial is None
        assert app.frame['rules']['a']['roi_min']==94 and pane.apply_button.instate(['disabled'])
        dlg.close_button.invoke()
    reopen(finish)


def check_auto_measure(app, folder):
    pads = dict(dark=box(12, 12, 32, 32), light=box(92, 12, 112, 32), roi=box(45, 12, 65, 32),
                flat=box(45, 48, 65, 68), edge=box(0, 48, 12, 68), old=box(98, 48, 116, 68))
    board = Board(pads, {'U':dict(x=60, y=40, angle=0, side='TOP', part='IC', pins=list(pads))})
    values = np.full((80, 140), 120, 'uint8')
    values[:, 75:] = 242
    values[12:32, 12:32], values[12:32, 92:112], values[48:68, 98:116] = 30, 165, 100
    image = Image.fromarray(values)
    frame = make_frame('авто', image, {'kind':'8bit'}, IDENTITY, [])
    frame['targets'] = ['U']
    frame['rules'] = dict(dark=contact_rule(threshold=8, fill_min=101, void_contrast=40),
                          flat=contact_rule(threshold=15), roi=contact_rule(pad_method='roi', roi_delta=12),
                          old=dict(threshold=9, area_delta=10., gray_delta=20.))
    saved = deepcopy(frame)
    app.install(board, [frame], None)
    app.pin_tree.selection_set(list(pads))
    app.update()
    app.param['threshold'].set('')
    auto, = [w for panel in app.train_side.winfo_children() for w in panel.winfo_children()
             if w.winfo_class() == 'TButton' and w.cget('text') == 'Авто измерение']
    assert auto.winfo_ismapped()
    auto.invoke()
    app.update()
    rows = app.preview_rows
    assert frame == saved and not app.dirty and not app.frame_history
    assert rows['dark']['rule'] == dict(saved['rules']['dark'], threshold=75)
    assert rows['dark']['overlap'] == 100 and rows['dark']['reasons'] == ['Заполнение']
    assert rows['light']['rule']['threshold'] == 203 and rows['light']['status'] == 'В допуске'
    assert rows['roi']['roi_match'] == 100 and rows['roi']['rule'] == saved['rules']['roi']
    assert rows['old']['rule'] == dict(saved['rules']['old'], threshold=171)
    assert rows['flat']['paste_fit_error'] and rows['flat']['rule'] == saved['rules']['flat']
    assert rows['edge']['status'] == 'Пропущена' and app.param['threshold'].get() == '—'
    expected = {k: row['rule'].copy() for k, row in rows.items() if k != 'edge'}
    app.pin_tree.selection_set('flat')
    app.update()
    assert 'по текущему порогу 15' in app.training_detail.cget('text')
    app.pin_tree.selection_set('light')
    app.update()
    assert app.param['threshold'].get() == '203'
    app.param['threshold'].set('5')
    app.preview()
    assert app.preview_rows['light']['overlap'] == 0
    auto.invoke()
    assert app.param['threshold'].get() == '203' and app.preview_rows['light']['overlap'] == 100
    app.select_all_pins()
    app.update()
    app.teach()
    assert frame['rules'] == expected
    recipe = folder / 'Авто измерение.json'
    with patch('app.filedialog.asksaveasfilename', return_value=str(recipe)):
        app.save(True)
    app.open_path(recipe)
    app.update()
    assert app.frame['rules']['light']['threshold'] == 203 and app.frame['rules']['dark']['threshold'] == 75
    values[12:32, 92:112] = 242
    app.raw_sample = app.sample = Image.fromarray(values)
    app.run_check(IDENTITY, fit_light=False)
    light = next(row for row in app.results if row['pin'] == 'light')
    assert light['rule']['threshold'] == 203 and 'Контакт не найден' in light['reasons']


def check_reference_training(app, folder):
    pads = dict(a=box(17, 17, 29, 27), b=box(78, 20, 90, 34), flat=box(50, 48, 60, 58))
    board = Board(pads, {'U':dict(x=23,y=22,part='IC',side='TOP',angle=0,pins=['a']),
                         'V':dict(x=85,y=27,part='BGA',side='TOP',angle=0,pins=['b','flat'])})
    values = np.full((72, 114), 220, 'uint8')
    values[14:31, 12:33], values[17:37, 75:95], values[18:23, 44:49] = 55, 140, 50
    image = Image.fromarray(values)
    frame = make_frame('контуры', image, {'kind':'8bit'}, IDENTITY, [])
    frame.update(targets=['U'],rules={'a':contact_rule(void_max=15, void_contrast=40)})
    saved = deepcopy(frame)
    app.install(board, [frame], None)
    app.update()
    controls = {w.cget('text'):w for panel in app.train_side.winfo_children() for w in panel.winfo_children()
                if w.winfo_class() in ('TButton','TCheckbutton')}
    mode, auto, teach = (controls[name] for name in ('Обучение по эталону','Авто измерение','Обучить'))
    assert mode.winfo_ismapped() and not app.reference_training.get()
    mode.invoke()
    app.pin_tree.selection_set('a')
    app.update()
    app.param['threshold'].set('62')
    controls['Измерить'].invoke()
    assert shape(app.preview_rows['a']['reference_outline']).equals(box(12,14,33,31))
    teach.invoke()
    assert app.frame['rules']['a']['threshold'] == 62
    assert shape(app.frame['outlines']['a']).equals(box(12,14,33,31))
    app.undo_training()
    app.install(board, [deepcopy(saved)], None)
    frame = app.frame
    app.pin_tree.selection_set('a')
    app.update()
    auto.invoke()
    assert set(app.preview_rows) == {'a'} and frame == saved and not app.dirty
    assert pad_geometry(board, app.training_frame(), 'a').equals(box(12,14,33,31))
    mode.invoke()
    assert not app.preview_rows and pad_geometry(board, app.training_frame(), 'a').equals(pads['a'])
    mode.invoke()
    app.train_view.fit((0, 0, 114, 72))
    app.update()
    def click(point):
        for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
            gesture(app.train_view, event, point)
        app.update()
    click((55, 40))
    assert not app.pin_tree.selection()
    auto.invoke()
    app.update()
    assert set(app.preview_rows) == set(pads) and not app.preview_rows['flat']['reference_outline']
    assert app.preview_rows['b']['rule']['bga'] and app.preview_rows['a']['rule']['void_max'] == 15
    assert frame == saved and not app.frame_history
    x, y = app.train_view.screen((12, 23))
    assert any(app.train_view.itemcget(i, 'fill') == SELECT for i in app.train_view.find_overlapping(x-1,y-1,x+1,y+1)
               if app.train_view.type(i) == 'line')
    click((76.5, 25))  # the proposed outline extends outside the original Gerber
    assert app.inspect_ref.get() == 'V' and app.pin_tree.selection() == ('b',)
    teach.invoke()
    app.update()
    assert set(frame['outlines']) == {'b'} and 'flat' not in frame['rules']
    assert app.preview_rows['a']['reference_outline']
    app.undo_training()
    app.update()
    assert app.frame == saved
    click((55, 40))
    auto.invoke()
    teach.invoke()
    app.update()
    assert set(app.frame['outlines']) == {'a', 'b'} and len(app.frame_history) == 1
    assert set(app.frame['targets']) == {'U', 'V'} and app.frame['rules']['a']['void_contrast'] == 40
    assert app.frame['rules']['a']['threshold'] != app.frame['rules']['b']['threshold']
    recipe = folder / 'Контуры эталона.json'
    with patch('app.filedialog.asksaveasfilename', return_value=str(recipe)):
        app.save(True)
    app.open_path(recipe)
    app.update()
    assert shape(app.frame['outlines']['b']).equals(box(75,17,95,37))
    assert app.board.pads['b'].equals(pads['b'])
    values[14:31,12:33] = 220
    app.raw_sample = app.sample = Image.fromarray(values)
    app.run_check(IDENTITY, fit_light=False)
    by_pin = {r['pin']:r for r in app.results}
    assert 'Контакт не найден' in by_pin['a']['reasons'] and by_pin['b']['overlap'] == 100
    mode.invoke()


def check_direct_edits_and_board_training(app, folder):
    pads = dict(a=box(20,20,40,40), b=box(54,20,74,40), c=box(82,20,102,40))
    part = dict(x=30,y=30,part='IC',angle=0,side='TOP')
    board = Board(pads, {'U':dict(part,pins=['a','b']), 'V':dict(part,pins=['c'])})
    values = np.random.default_rng(17).integers(190,235,(90,132),dtype='uint8')
    for pad in pads.values():
        l,t,r,b = map(int,pad.bounds)
        values[t:b,l:r] = 50
    frame = make_frame('1.png',Image.fromarray(values),{'kind':'8bit'},IDENTITY,[])
    frame.update(targets=['U','V'],rules={k:contact_rule(pad_method='roi') for k in pads})
    app.install(board,[frame],None)
    app.update()
    view = app.train_view
    view.fit((0,0,132,90))
    app.pin_tree.selection_set('a')
    app.update()
    def drag(start, end):
        for event,pt in [('<ButtonPress-1>',start),('<B1-Motion>',end),('<ButtonRelease-1>',end)]:
            gesture(view,event,pt)
        app.update()
    drag((30,30),(35,33))
    geom = pad_geometry(board,app.frame,'a')
    assert geom.centroid.distance(Point(35,33)) < .6
    l,t,r,b = geom.bounds
    drag((r,(b+t)/2),(r+5,(b+t)/2))
    resized = pad_geometry(board,app.frame,'a').bounds
    np.testing.assert_allclose(resized,(l,t,r+5,b),atol=.6)
    app.undo_training()
    app.undo_training()
    assert pad_geometry(board,app.frame,'a').equals(pads['a'])
    source = folder/'общая серия'
    for i in range(5):
        path = source/f'плата {i}'/'1.png'
        path.parent.mkdir(parents=True)
        values[5,5+i] = i
        Image.fromarray(values).save(path)
    buttons = {w.cget('text'):w for panel in app.train_side.winfo_children() for w in panel.winfo_children()
               if w.winfo_class()=='TButton'}
    errors = []
    def finish():
        dialog = next(w for w in app.winfo_children() if isinstance(w,SeriesDialog))
        if dialog.running:
            dialog.after(40,finish)
            return
        try:
            assert dialog.work_bar['value']==100 and dialog.review_pane, dialog.report.get('1.0','end')
            sessions = dialog.review_pane.sessions
            if dialog.board_wide:
                assert set(sessions)=={'0:U','0:V'} and all(s.frame is app.frame for s in sessions.values())
                dialog.review_pane.profile.current(1)
                dialog.review_pane.select_profile()
                assert dialog.review_pane.pin=='c'
                with patch('series_dialog.filedialog.asksaveasfilename',return_value=folder/'общий.axitrain'):
                    dialog.defer()
            else:
                assert list(sessions[0].defaults)==['a']
                assert sessions[0].frame['rules']['a']['pad_method']=='edge'
        except Exception as error:
            errors.append(error)
        finally:
            if dialog.winfo_exists():
                dialog.close()
    with patch('series_dialog.filedialog.askdirectory',return_value=str(source)), patch(
            'series_training.auto_register',return_value=(IDENTITY,1.)):
        app.pin_tree.selection_set('a')
        app.update()
        combo = app.method_boxes['pad_method']
        combo.set('Контур по границе')
        combo.event_generate('<<ComboboxSelected>>')
        app.update()
        assert app.frame['training_methods']=={'a':'edge'} and app.pin_tree.set('a','Обучение')=='Граница'
        assert app.paste_levels['paste_edge'][1].winfo_ismapped() and not app.paste_levels['threshold'][1].winfo_ismapped()
        app.pin_tree.selection_set(('a','b'))
        app.update()
        assert combo.get()=='—' and [r['pad_method'] for r in app.rules_from_form(('a','b')).values()]==['edge','roi']
        app.pin_tree.selection_set('a')
        app.update()
        app.after(100,finish)
        buttons['Автообучение выделенных…'].invoke()
        assert app.frame['rules']['b']==frame['rules']['b'] and all('b' not in e['roi'] for e in app.frame['examples'])
        app.undo_training()
        app.undo_training()
        def pick():
            picker = next(w for w in app.winfo_children() if isinstance(w,ComponentPicker))
            picker.ok()
            app.after(90,finish)
        app.after(80,pick)
        buttons['Общее автообучение…'].invoke()
    if errors:
        raise errors[0]
    assert len(app.frame_history)==1 and app.dirty
    def restored():
        dialog = next(w for w in app.winfo_children() if isinstance(w,SeriesDialog))
        errors.append((dialog.board_wide,dialog.review_pane.pin,dialog.review_pane.session.ref))
        dialog.close()
    app.after(80,restored)
    app.open_path(folder/'общий.axitrain')
    assert errors==[(True,'c','V')],errors


def check_frame_edges(app):
    pads = dict(inside=box(12, 12, 20, 20), edge=box(0, 22, 8, 30),
                cut=box(56, 12, 64, 20), outside=box(68, 30, 76, 38))
    board = Board(pads, {'U':dict(x=40, y=25, side='TOP', part='BGA', angle=0, pins=list(pads))})
    image = Image.new('L', (60, 50), 180)
    anchors = [((10, 10), (10, 10)), ((30, 20), (30, 20))]
    frame = make_frame('фрагмент', image, {'kind':'8bit'}, IDENTITY, anchors)
    app.install(board, [frame], None)
    app.update()

    def line_color(view, key):
        x, y = view.screen(pads[key].exterior.coords[0])
        return {view.itemcget(i, 'fill') for i in view.find_overlapping(x-2, y-2, x+2, y+2)
                if view.type(i) == 'line'}

    def check_gray(view):
        view.fit((-8, -5, 85, 58))
        app.update()
        for key in ('edge', 'cut', 'outside'):
            assert line_color(view, key) == {SKIPPED_COLOR}, key

    dialog = AlignmentDialog(app, board, image, anchors=anchors, mirror_y=False)
    try:
        check_gray(dialog.views[1])
        assert line_color(dialog.views[1], 'inside') == {PAD_COLOR}
    finally:
        dialog.destroy()
    check_gray(app.train_view)
    app.select_all_pins()
    assert app.pin_tree.selection() == ('inside',)
    for key in ('edge', 'cut', 'outside'):
        assert app.pin_tree.set(key, 'На эталоне') == 'Пропущена'
    app.pin_tree.selection_set(list(pads))
    app.update()
    app.teach()
    assert set(frame['rules']) == {'inside'}
    app.tabs.select(app.test_tab)
    app.test_modes.select(app.single_tab)
    app.raw_sample = app.sample = image
    app.run_check(IDENTITY, fit_light=False)
    app.result_tree.selection_set('edge')
    check_gray(app.test_view)
    assert all(app.result_tree.set(k, 'Результат') == 'Пропущена' for k in ('edge', 'cut', 'outside'))


def check_order(app, folder):
    reference = board_image()
    values = np.array(reference)
    board = Board({'a':box(152,108,174,128), 'b':box(104,94,121,113)},
                  {ref:dict(x=150,y=100,part='IC',side='TOP',angle=0,pins=[pin])
                   for ref,pin in [('U1','a'), ('U2','b')]})
    frames = [make_frame(name, reference, {'kind':'8bit'}, IDENTITY, []) for name in ('10.png','11.png')]
    for frame in frames:
        frame.update(targets=['U1','U2'], rules={p:contact_rule(pad_method='roi',roi_delta=3,roi_min=98)
                                                for p in board.pads})
    app.install(board, frames, None)
    app.tabs.select(app.test_tab)
    panel = app.order
    app.test_modes.select(panel)
    panel.auto_light.set(False)
    root = folder/'заказ'
    for name in ('Плата 10', 'Плата 2'):
        directory = root/name
        directory.mkdir(parents=True)
        reference.save(directory/'10.png')
    values[108:128,152:174] = 250
    Image.fromarray(values).save(root/'Плата 2'/'11.png')
    displayed = Event()
    def watch(*args, observe):
        def hold_first_pad(stage, photo, done=0, total=0, row=None, bounds=None):
            observe(stage, photo, done, total, row, bounds)
            if bounds and not displayed.is_set():
                assert displayed.wait(5), 'В окне не появилась текущая площадка'
        return check_capture(*args, observe=hold_first_pad)
    with patch('order_panel.filedialog.askdirectory', return_value=str(root)), patch('order_panel.check_capture', watch):
        panel.choose()
        try:
            end = time.monotonic() + 4
            while 'площадка №' not in panel.live_text.cget('text') and time.monotonic() < end:
                app.update()
                time.sleep(.01)
            assert panel.live_view.winfo_ismapped() and panel.live_image and panel.live_view.find_all()
            assert panel.live_photo.width < reference.width and panel.live_photo.mode == 'RGB'
            assert ((np.asarray(panel.live_photo) == (255,152,79)).all(axis=2)).any()
            assert panel.work_bar['value'] == 12 and 'Осталось плат 2, кадров 4' in panel.remaining.cget('text')
            assert 'Плата 2' in panel.progress.cget('text') and '1/2' in panel.live_text.cget('text')
            panel.next.invoke()
            assert panel.pages.select() == str(panel.result_page) and panel.board_index == 1
            panel.prev.invoke()
            panel.pages.select(panel.live_page)
            app.update()
            assert panel.live_image and panel.work_bar['value'] == 12
        finally:
            displayed.set()
    end = time.monotonic() + 20
    while panel.repeat.instate(['disabled']) and time.monotonic() < end:
        app.update()
        time.sleep(.01)
    app.update()
    assert panel.pages.select() == str(panel.result_page) and panel.work_bar['value'] == 100
    assert 'Осталось плат 0, кадров 0' in panel.remaining.cget('text')
    assert len(panel.saved) == 2 and panel.prev.instate(['disabled'])
    assert 'Плата 2' in panel.combo.get() and 'Отклонение: 1' in panel.summary.cget('text')
    assert panel.table.item(panel.table.selection()[0], 'values')[1] == 'U1'
    assert 'допуск ≥ 98%' in panel.limits.cget('text') and panel.image is not None
    assert panel.shapes and panel.view.find_all()
    panel.reference_button.invoke()
    app.update()
    dialog = next(w for w in panel.winfo_children() if isinstance(w, ReferenceDialog))
    left, right = dialog.views
    assert 'U1' in dialog.title() and left.fit_bounds == right.fit_bounds != (0, 0, *reference.size)
    for view, expected in [(left, 45), (right, 250)]:
        x, y = view.screen((163, 118))
        assert app.tk.call(str(view.image_tk), 'get', round(x), round(y))[0] == expected
    right.event_generate('<MouseWheel>', x=80, y=90, delta=120)
    app.update()
    assert left.fit_bounds is None and (left.scale, left.ox, left.oy) == (right.scale, right.ox, right.oy)
    old_x = right.ox
    for event, x in [('<ButtonPress-3>', 80), ('<B3-Motion>', 102), ('<ButtonRelease-3>', 102)]:
        left.event_generate(event, x=x, y=90)
    app.update()
    assert right.ox == left.ox == old_x + 22
    dialog.destroy()
    defect, = panel.table.selection()
    x, _, width, _ = panel.table.bbox(defect, 'Позиция')
    x += width//2
    y = next(y for y in range(40) if panel.table.identify_region(x, y) == 'heading')
    for reverse in (False, True):
        for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
            panel.table.event_generate(event, x=x, y=y)
        app.update()
        refs = [panel.table.set(i, 'Позиция') for i in panel.table.get_children()]
        assert refs == sorted(refs, reverse=reverse) and panel.table.selection() == (defect,)
        assert panel.table.heading('Позиция', 'text').endswith('▼' if reverse else '▲')
    other = next(i for i in panel.shapes if i != panel.selected)
    gesture(panel.view, '<Button-1>', panel.shapes[other].centroid.coords[0])
    app.update()
    assert panel.selected == other and 'U2' in panel.detail.cget('text')
    closeup = panel.view.fit_bounds
    assert closeup != (0, 0, *reference.size)
    switch = next(w for w in panel.photo_name.master.winfo_children() if w.cget('text') == 'Обводки')
    switch.invoke()
    app.update()
    assert panel.view.fit_bounds == closeup
    assert [panel.view.type(i) for i in panel.view.find_all()] == ['image']
    panel.fit()
    gesture(panel.view, '<Button-1>', (163, 118))
    app.update()
    assert panel.table.selection() == (defect,) and 'допуск ≥ 98%' in panel.limits.cget('text')
    switch.invoke()
    app.update()
    assert any(panel.view.type(i) == 'line' for i in panel.view.find_all())
    panel.only_issues.set(True)
    panel.fill()
    assert len(panel.table.get_children()) == 1
    panel.only_issues.set(False)
    panel.fill()
    refs = [panel.table.set(i, 'Позиция') for i in panel.table.get_children()]
    assert refs == sorted(refs, reverse=True) and panel.table.selection() == (defect,)
    panel.only_issues.set(True)
    panel.fill()
    panel.fit()
    app.update()
    gesture(panel.view, '<Button-1>', panel.shapes[other].centroid.coords[0])
    assert panel.view.fit_bounds == (0, 0, *reference.size)
    x, y, width, height = panel.table.bbox(defect, '#1')
    for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
        panel.table.event_generate(event, x=x+width//2, y=y+height//2)
    app.update()
    assert panel.view.fit_bounds != (0,0,*reference.size)
    panel.next.invoke()
    assert 'Плата 10' in panel.combo.get() and panel.next.instate(['disabled'])
    assert panel.image is None and 'Нет кадра 11.png' in panel.detail.cget('text')
    panel.reference_button.invoke()
    app.update()
    dialog = next(w for w in panel.winfo_children() if isinstance(w, ReferenceDialog))
    assert len(dialog.views) == 1 and dialog.views[0].image_tk
    dialog.destroy()
    panel.prev.invoke()
    assert panel.image and 'допуск ≥ 98%' in panel.limits.cget('text')
    archive = panel.archive
    panel.prepared = {0: {'roi': {}}}
    app.touch()
    assert not panel.saved and panel.image is None and not panel.prepared
    (root/'Плата 2'/'11.png').unlink()
    app.install(Board(), [], None)
    with patch('order_panel.filedialog.askopenfilename', return_value=str(archive)):
        panel.choose_archive()
    app.update()
    assert not app.frames and len(panel.saved) == 2 and 'Плата 2' in panel.combo.get()
    assert panel.image.getpixel((163, 118)) == 250 and 'допуск ≥ 98%' in panel.limits.cget('text')
    panel.next.invoke()
    assert 'Нет кадра 11.png' in panel.detail.cget('text')


def check_training_map(app):
    pads = {ref:box(x-4,20,x+4,28) for ref,x in [('Q1',20),('Q2',120),('Q3',220)]}
    board = Board(pads,{ref:dict(x=g.centroid.x,y=24,side='TOP',part='IC',angle=0,pins=[ref])
                        for ref,g in pads.items()})
    image = Image.new('L',(50,50),180)
    frames = [make_frame(ref,image,{'kind':'8bit'},(1,0,0,1,dx,0),[]) for ref,dx in [('Q1',0),('Q3',-200)]]
    frames[0].update(targets=['Q1'],rules={'Q1':contact_rule()})
    app.install(board,frames,None)
    app.update()
    app.apply_to_group()
    v = app.train_view
    v.fit((0,0,240,50))
    app.update()
    for ref,color in [('Q1',PAD_COLOR),('Q2',GROUP_COLOR),('Q3',PAD_COLOR)]:
        x,y = v.screen(pads[ref].exterior.coords[0])
        assert any(v.itemcget(i,'fill')==color for i in v.find_overlapping(x-1,y-1,x+1,y+1)
                   if v.type(i)=='line'), ref
    app.undo_training()
    assert 'Q2' not in app.training_map_pads()[0]


def check_crosshair(view):
    view.update()
    # A Windows modal grab redirects synthetic Motion events away from the target canvas.
    grab = view.grab_current()
    if grab:
        grab.grab_release()
        view.update()
    try:
        view.crosshair.set(True)
        view.event_generate('<Motion>', x=70, y=80)
        view.update()
        assert len(view.find_withtag('crosshair')) > 4, (view,view.pointer,view.winfo_ismapped())
        view.crosshair.set(False)
        view.event_generate('<Motion>', x=71, y=81)
        view.update()
        assert not view.find_withtag('crosshair')
    finally:
        if grab:
            grab.grab_set()


def review_training(app, folder, pin, other):
    def select(*pins):
        app.pin_tree.selection_set(pins)
        app.update()

    select(other)
    app.param['threshold'].set('5')
    app.teach()
    app.update()
    select(pin)
    app.param['fill_max'].set('180')
    app.param['fill_min'].set('120')
    app.param['bga'].set(True)
    app.teach()
    app.update()
    app.select_all_pins()
    app.update()
    app.preview()
    app.update()
    assert app.preview_rows[other]['rule']['threshold'] == 5, 'Общий замер потерял индивидуальный порог'
    assert app.preview_rows[pin]['rule']['fill_min'] == 120
    assert 'void_contrast' in app.preview_rows[pin]['rule']
    assert app.param['threshold'].get() == '—'
    assert app.param['bga'].get() == -1 and app.bga_check.instate(['alternate'])
    app.param['bridge_max'].set('2')
    app.teach()
    app.update()
    rules = deepcopy(app.frame['rules'])
    assert rules[other]['threshold'] == 5 and rules[pin]['threshold'] != 5
    assert all(rules[k]['bridge_max'] == 2 for k in (pin, other))
    assert rules[pin]['bga'] and not rules[other]['bga']
    recipe = folder / 'Индивидуальные правила.recipe.json'
    with patch('app.filedialog.asksaveasfilename', return_value=str(recipe)):
        app.save(True)
    app.open_path(recipe)
    app.update()
    select(pin)
    app.param['threshold'].set('255')
    before, history = deepcopy(app.frame), len(app.frame_history)
    app.check_reference()
    app.update()
    assert app.frame == before and not app.dirty and len(app.frame_history) == history
    assert app.param['threshold'].get() == '255' and app.pin_tree.selection() == (pin,)
    assert all(app.preview_rows[k]['status'] == 'Отклонение' for k in (pin, other))
    assert all(app.preview_rows[k]['rule'] == rules[k] for k in (pin, other))
    app.next_deviation()
    app.update()
    assert app.pin_tree.selection() == (other,)
    app.param['threshold'].set('128')
    app.preview()
    app.update()
    assert app.preview_rows[other]['status'] == 'В допуске' and app.preview_rows[pin]['status'] == 'Отклонение'
    assert app.frame == before
    app.check_reference()
    app.update()
    assert app.preview_rows[other]['status'] == 'Отклонение' and app.param['threshold'].get() == '128'
    app.teach()
    app.update()
    assert app.preview_rows[other]['status'] == 'В допуске' and app.preview_rows[pin]['status'] == 'Отклонение'
    assert app.frame['rules'][other]['threshold'] == 128 and app.frame['rules'][pin] == rules[pin]
    app.next_deviation()
    app.update()
    assert app.pin_tree.selection() == (pin,)
    app.save()
    app.open_path(recipe)
    app.update()
    app.check_reference()
    assert app.preview_rows[other]['status'] == 'В допуске' and app.preview_rows[pin]['status'] == 'Отклонение'
    app.frame['rules'].pop(other)
    app.check_reference()
    assert app.preview_rows[other]['status'] == 'Не обучена' and other not in app.frame['rules']


def run(destination):
    app = Studio()
    app.geometry('1100x720+50+50')
    errors = []
    app.report_callback_exception = lambda cls, error, tb: errors.append(error)
    app.update()
    try:
        folder = Path(destination)
        gerber, pnp = folder/'mask.gts', folder/'pnp.txt'
        gerber.write_text(GERBER)
        pnp.write_text(PNP)
        with patch('app.filedialog.askopenfilename', return_value=str(gerber)):
            app.import_gerber()
        check_live_gerber_pan(app)
        def modal(cls, action):
            def drive():
                dialog = next((w for w in app.winfo_children() if isinstance(w, cls)), None)
                if (dialog is None or not dialog.winfo_viewable()
                        or any(not v.winfo_viewable() or v.winfo_width() <= 1 for v in getattr(dialog, 'views', ()))):
                    app.after(20, drive)
                    return
                try:
                    action(dialog)
                finally:
                    if dialog.winfo_exists():
                        dialog.destroy()
            app.after(60, drive)
        def check_about(dialog):
            assert dialog.title() == 'О программе' and dialog.terms.winfo_ismapped()
            text = dialog.terms.get('1.0', 'end-1c')
            assert text == Path(__file__).with_name('LICENSE').read_text(encoding='utf-8')
            assert text.lstrip().startswith('GNU GENERAL PUBLIC LICENSE')
            assert 'Version 3, 29 June 2007' in text and 'END OF TERMS AND CONDITIONS' in text
            assert dialog.terms.cget('state') == 'disabled'
        with patch('app.webbrowser.open') as browser:
            modal(AboutDialog, check_about)
            app.project_menu.invoke('О программе…')
            browser.assert_not_called()
        assert not errors, errors
        modal(PnpDialog, lambda win: win.accept())
        with patch('app.filedialog.askopenfilename', return_value=str(pnp)):
            app.import_pnp()
        app.update()
        assert len(app.board.parts) == 3
        before = deepcopy(app.board.to_dict())
        app.two_faces.set(True)
        app.toggle_faces()
        app.face_view.set('BOTTOM')
        app.change_face()
        with patch('app.filedialog.askopenfilename', return_value=str(gerber)):
            app.import_gerber()
        # Headerless PnP with the side flag in column 9, as in machine exports.
        pnp.write_text('Q1\tM\tPart A\t\t1\t2\t3\t0\tno\n'
                       'Q2\tM\tPart A\t\t1\t8\t3\t90\tNO\n'
                       'Q3\tM\tPart A\t\t1\t14\t3\t90\tNO\n'
                       'Q4\tM\tPart A\t\t1\t2\t3\t0\tYES\n')
        def assign_rows(win):
            win.side.set('Обе стороны')
            for var, value in zip(win.columns, (1, 3, 6, 7, 8, 9, 0)):
                var.set(str(value))
            assert len(win.side_values.get_children()) == 2
            win.accept()
            assert win.result is None
            def assign(flag, face):
                win.side_values.selection_set(flag)
                next(w for w in win.mapping_bar.winfo_children()
                     if 'text' in w.keys() and w.cget('text') == face).invoke()
            assign('vyes', 'TOP')
            assign('vno', 'BOTTOM')
            assert win.preview.exists('TOP · Q4') and win.preview.exists('BOTTOM · Q1')
            assign('vyes', 'BOTTOM')
            assign('vno', 'TOP')
            win.side.set('BOTTOM')
            assert set(win.preview_rows()) == {'Q4'}
            win.side.set('Обе стороны')
            win.preview_rows()
            assert win.preview.exists('BOTTOM · Q4')
            win.preview.selection_set('TOP · Q3')
            win.set_rows_side('BOTTOM')
            win.accept()
        modal(PnpDialog, assign_rows)
        with patch('app.filedialog.askopenfilename', return_value=str(pnp)):
            app.import_pnp()
        assert set(app.faces['TOP'].parts) == {'Q1', 'Q2'}
        assert set(app.faces['BOTTOM'].parts) == {'Q3', 'Q4'}
        placement = next(w for w in app.board_side.winfo_children()
                         if 'text' in w.keys() and w.cget('text') == 'Положение PnP')
        controls = {w.cget('text'): w for w in placement.winfo_children()}
        top = app.faces['TOP'].to_dict()
        controls['↶ 90°'].invoke()
        rotated = app.cad_board.to_dict()
        controls['Отразить Y'].invoke()
        assert app.cad_board.center('Q3') == (8, -3) and app.cad_board.center('Q4') == (8, 9)
        assert app.faces['TOP'].to_dict() == top and app.cad_board.to_dict()['pads'] == rotated['pads']
        saved_bottom = Board.from_dict(app.board.to_dict()).split_faces()['BOTTOM']
        np.testing.assert_allclose(saved_bottom.center('Q3'), (8, -3))
        controls['Отменить шаг'].invoke()
        assert app.cad_board.to_dict() == rotated
        controls['Отменить шаг'].invoke()
        for side in ('TOP', 'BOTTOM'):
            app.face_view.set(side)
            app.change_face()
            app.mode.set('datum')
            app.update()
            for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                gesture(app.board_view, event, (1, 3))
        app.turn_map(False, 33)
        original = app.cad_board.to_dict()
        marks = dict(app.datums)
        top = app.faces['TOP'].to_dict()
        turn = next(w for w in app.board_bar.winfo_children() if w.cget('text') == 'Поворот и отражение ▾')
        menu = app.nametowidget(turn.cget('menu'))
        layer = app.nametowidget(menu.entrycget('Слой Gerber относительно PnP', 'menu'))
        def view_offset(point):
            # Measure from the landmark, so fitting the viewport cannot affect the comparison.
            view = app.board_view
            return (np.array(view.screen(point)) - view.screen(app.datums['BOTTOM'])) / view.scale

        for label, signs in [('Отразить слева направо', (-1, 1)), ('Отразить сверху вниз', (1, -1))]:
            pad = app.cad_board.pads['1']
            offsets = np.array([view_offset(p) for p in pad.exterior.coords])
            layer.invoke(label)
            mirrored = app.cad_board.pads['1']
            np.testing.assert_allclose([view_offset(p) for p in mirrored.exterior.coords], offsets * signs, atol=1e-9)
            assert '1' in app.cad_board.query(mirrored.centroid)
            assert app.faces['TOP'].to_dict() == top and app.cad_board.parts == original['parts']
            restored = Board.from_dict(app.board.to_dict()).split_faces()['BOTTOM']
            assert restored.pads['1'].hausdorff_distance(mirrored) < 1e-9
            app.undo_board()
            assert app.cad_board.to_dict() == original and app.datums == marks
        app.turn_map(False, -33)
        app.face_view.set('Совмещённо')
        app.change_face()
        assert all(p is not None for p in app.datums.values())
        np.testing.assert_allclose(app.board.center('БОТ · Q4'), (2, 3))
        app.install(Board.from_dict(before), [], None)
        app.update()
        geom = next(iter(app.board.pads.values()))
        app.turn_map(True,90)
        turned = next(iter(app.board.pads.values())).bounds
        assert abs(turned[2]-turned[0] - (geom.bounds[3]-geom.bounds[1]))<1e-5
        assert app.board.center('Q1') == (2,3)
        app.undo_board()
        app.turn_map(False,32)
        app.update()
        assert app.board.to_dict() == dict(before, view_angle=32)
        p=(3.,4.)
        np.testing.assert_allclose(app.board_view.world(*app.board_view.screen(p)),p)
        app.turn_map(False,-32)
        app.update()
        # Exercise manual translation and the area → PnP alignment.
        v = app.board_view
        app.mode.set('move')
        gesture(v, '<ButtonPress-1>', (2, 3))
        gesture(v, '<ButtonRelease-1>', (2, 4))
        assert abs(app.board.center('Q1')[1]-4) < .05
        app.mode.set('align')
        gesture(v, '<ButtonPress-1>', (0, 1.5))
        gesture(v, '<ButtonRelease-1>', (4, 4.5))
        for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
            gesture(v, event, app.board.center('Q1'))
        assert app.mode.get() == 'bind'
        gesture(v, '<ButtonPress-1>', (0, 1.5))
        gesture(v, '<ButtonRelease-1>', (4, 4.5))
        assert [len(p['pins']) for p in app.board.parts.values()] == [2, 2, 0]
        map_file = folder/'карта.map.json'
        with patch('app.messagebox.askyesnocancel', return_value=False), patch(
                'app.filedialog.asksaveasfilename', return_value=str(map_file)):
            app.export_map()
        app.open_path(map_file)
        assert set(app.board.parts) == {'Q1', 'Q2'}
        app.update()
        scale = v.scale
        app.geometry('1250x820+50+50')
        app.update()
        assert v.scale > scale and abs(v.screen((4.75, 3))[0] - v.winfo_width()/2) < v.winfo_width()/4
        app.turn_map(False, 90)
        app.tabs.select(app.train_tab)
        app.update()

        img = np.full((100, 170), 200, dtype='uint8')
        img[40:60, 10:20] = 32
        img[47:51, 13:17] = 92
        img[40:60, 30:40] = 32
        ref_file = folder/'Эталон.png'
        Image.fromarray(img).save(ref_file)
        matrix = (10, 0, 0, -10, 5, 80)
        anchors = [(1, 3), (3, 3), (8, 2)]
        def check_cad_view(dlg):
            left, right = dlg.views
            check_crosshair(left)
            check_crosshair(right)
            assert (left.angle, right.angle) == (v.angle, 0), (left.angle, right.angle, v.angle)
            dlg.fit_all()
            board_axis = np.subtract(v.screen((1,0)), v.screen((0,0))) / v.scale
            dialog_axis = np.subtract(left.screen((1,0)), left.screen((0,0))) / left.scale
            np.testing.assert_allclose(dialog_axis, board_axis, atol=1e-9)
        def register(dlg):
            check_cad_view(dlg)
            for pt in anchors:
                gesture(dlg.views[0], '<Button-1>', pt)
                gesture(dlg.views[1], '<Button-1>', xy(matrix, pt))
            dlg.accept()
        modal(AlignmentDialog, register)
        with patch('app.filedialog.askopenfilename', return_value=str(ref_file)):
            app.add_frame()
        app.update()
        assert not errors, errors
        assert app.frame is not None and app.inspect_ref.get() == 'Q1'
        saved_anchors = deepcopy(app.frame['anchors'])
        saved_matrix = app.frame['matrix']
        np.testing.assert_allclose([a for a, _ in saved_anchors], anchors, atol=1e-9)
        np.testing.assert_allclose([xy(saved_matrix, p) for p in anchors], [xy(matrix, p) for p in anchors], atol=.55)
        app.turn_map(False, -58.5)
        def reopen(dlg):
            check_cad_view(dlg)
            assert list(zip(dlg.left_pts, dlg.right_pts)) == saved_anchors
            dlg.accept()
        modal(AlignmentDialog, reopen)
        app.realign()
        assert not errors, errors
        np.testing.assert_allclose(app.frame['matrix'], saved_matrix, atol=1e-9)
        def use_two_points(dlg):
            dlg.undo()
            dlg.undo()
            dlg.mirror.set(False)
            dlg.accept()
        modal(AlignmentDialog, use_two_points)
        app.realign()
        two_point_matrix = app.frame['matrix']
        def reopen_two_points(dlg):
            assert len(dlg.left_pts) == 2 and not dlg.mirror.get()
            dlg.accept()
        modal(AlignmentDialog, reopen_two_points)
        app.realign()
        assert not errors, errors
        np.testing.assert_allclose(app.frame['matrix'], two_point_matrix, atol=1e-9)
        app.undo_training()
        app.undo_training()
        np.testing.assert_allclose(app.frame['matrix'], saved_matrix, atol=1e-9)
        for mode in ('circle', 'rect'):
            app.start_poly(mode)
            for event, pt in [('<ButtonPress-1>', (2.0,1.4)), ('<B1-Motion>', (2.4,1.7)),
                              ('<ButtonRelease-1>', (2.4,1.7))]:
                gesture(app.train_view, event, xy(matrix, pt))
            app.update()
            new, = app.frame['added']['Q1']
            geom = pad_geometry(app.board, app.frame, new)
            assert geom.area > .04
            with patch('app.simpledialog.askstring', return_value='120'):
                app.resize_selected()
            assert abs(pad_geometry(app.board, app.frame, new).area / geom.area - 1.44) < 1e-6
            app.undo_training()
            app.undo_training()
            assert not app.frame['added'].get('Q1')
        app.select_all_pins()
        app.group_name.set('Контакты')
        app.assign_group()
        app.select_group()
        app.update()
        app.preview()
        app.update()
        assert all('overlap' in row for row in app.preview_rows.values())
        assert not app.frame['rules']
        app.teach()
        pin = app.board.parts['Q1']['pins'][0]
        app.pin_tree.selection_set(pin)
        app.update()
        def automatic(dlg):
            dlg.suggest('both')
            dlg.update()
            assert dlg.contact.auto_paste and dlg.contact.auto_void
            assert dlg.apply_button.instate(['!disabled'])
        trained = deepcopy(app.frame['rules'])
        modal(PhotoDialog, automatic)
        app.train_photo()
        assert app.frame['rules'] == trained
        def set_width(dlg):
            dlg.entries[3].delete(0,'end')
            dlg.entries[3].insert(0,'1,25')
            dlg.ok()
        modal(PadDimensionsDialog,set_width)
        app.edit_dimensions()
        assert abs(pad_geometry(app.board,app.frame,pin).area - 2.5) < 1e-6
        app.undo_training()
        app.pin_tree.selection_set(pin)
        app.update()
        def paint_examples(dlg, shape=True):
            dlg.update_idletasks()
            c = dlg.contact
            for brush, intensity in [(SOLDER,32), (VOID,92)] + ([(BACKGROUND,200)] if shape else []):
                roi = ~c.nominal if brush == BACKGROUND else c.nominal
                cells = np.argwhere((c.values == intensity) & roi)
                y,x = cells[len(cells)//2]
                dlg.brush.set(brush)
                for event in ('<ButtonPress-1>', '<ButtonRelease-1>'):
                    gesture(dlg.view, event, (x+.5,y+.5))
            assert c.cavities.sum() == 16 and not c.errors,c.errors
            dlg.apply_button.invoke()
        modal(PhotoDialog, paint_examples)
        app.train_photo()
        app.update()
        assert 'void_contrast' in app.frame['rules'][pin] and pin in app.frame['outlines']
        other = app.board.parts['Q1']['pins'][1]
        app.apply_to_pads()
        app.update()
        assert app.frame['rules'][pin]['void_contrast'] == app.frame['rules'][other]['void_contrast']
        assert other in app.frame['outlines'] and other not in app.board.parts['Q2']['pins']
        app.undo_training()
        assert other not in app.frame['outlines'] and 'void_contrast' not in app.frame['rules'][other]
        app.undo_training()
        assert pin not in app.frame['outlines']
        app.pin_tree.selection_set(pin)
        app.update()
        def draw_pad(win):
            win.mode.set('По вершинам')
            win.begin()
            x, y, r, b = app.board.pads[pin].bounds
            for pt in [(x, y), (r, y), (r, b)]:
                gesture(win.view, '<ButtonPress-1>', xy(matrix, pt))
            win.ok()
        modal(OutlineDialog, draw_pad)
        app.edit_pad_outline()
        assert len(shape(app.frame['outlines'][pin]).exterior.coords) == 4
        assert app.pin_tree.selection() == (pin,)
        app.undo_training()
        assert pin not in app.frame['outlines']
        app.pin_tree.selection_set(pin)
        app.start_poly('pad')
        for pt in list(app.board.pads[pin].exterior.coords)[:-1]:
            gesture(app.train_view, '<ButtonPress-1>', xy(matrix, pt))
        app.finish_poly()
        app.start_poly('ignore')
        for pt in [(0, 0), (1, 0), (1, 1)]:
            gesture(app.train_view, '<ButtonPress-1>', xy(matrix, pt))
        app.finish_poly()
        app.update()
        assert len(app.frame['local_ignore']['Q1']) == 1 and not app.frame['ignore']
        app.start_poly('new')
        for pt in [(1.65,.9), (2.45,.9), (2.1,1.6)]:
            gesture(app.train_view, '<ButtonPress-1>', xy(matrix, pt))
        app.finish_poly()
        app.update()
        manual, = app.frame['added']['Q1']
        original = pad_geometry(app.board, app.frame, manual)
        app.start_move()
        for event, pt in [('<ButtonPress-1>', (2.2,1.5)), ('<B1-Motion>', (2.5,1.9)),
                          ('<ButtonRelease-1>', (2.5,1.9))]:
            gesture(app.train_view, event, xy(matrix, pt))
        app.update()
        assert pad_geometry(app.board, app.frame, manual).centroid.distance(original.centroid) > .2
        app.delete_selected()
        assert manual not in app.frame['outlines']
        app.undo_training()
        assert manual in app.frame['outlines']
        app.pin_tree.selection_set(manual)
        app.update()
        app.param['bga'].set(True)
        app.param['round_min'].set('77')
        app.teach()
        app.update()
        assert app.frame['rules'][manual]['round_min'] == 77
        assert not app.frame['added'].get('Q2')
        app.apply_to_group()
        app.update()
        clone, = app.frame['added']['Q2']
        assert app.frame['rules'][clone]['bga'] and len(app.board.parts['Q2']['pins']) == 2
        app.set_training_ref('Q2')
        app.board_ref = 'Q1'
        def check_focus(dlg):
            assert dlg.views[0].fit_bounds == app.part_bounds('Q2', frame=app.frame)
        modal(AlignmentDialog, check_focus)
        with patch('app.filedialog.askopenfilename', return_value=str(ref_file)):
            app.add_frame()
        app.pin_tree.selection_set(clone)
        app.update()
        assert app.param['bga'].get() and float(app.param['round_min'].get()) == 77
        app.undo_training()
        assert 'Q2' not in app.frame['targets'] and not app.board.training_defaults
        app.set_training_ref('Q1')
        app.pin_tree.selection_set(manual)
        app.update()
        app.delete_selected()
        recipe = folder/'Плата.recipe.json'
        with patch('app.filedialog.asksaveasfilename', return_value=str(recipe)):
            app.save()
        app.open_path(recipe)
        app.update()
        assert app.frame['groups'][pin] == 'Контакты' and app.frame['outlines'][pin] and app.frame['local_ignore']['Q1']
        app.tabs.select(app.test_tab)
        app.test_modes.select(app.single_tab)
        app.update()
        app.auto_pose.set(False)
        app.auto_light.set(False)
        img[40:60, 30:40] = 220
        sample = folder/'Другая плата.png'
        Image.fromarray(img).save(sample)
        with patch('app.filedialog.askopenfilename', return_value=str(sample)):
            app.open_sample()
        assert not app.results
        app.same_pose()
        app.update()
        assert sorted(r['status'] for r in app.results) == ['В допуске', 'Отклонение']
        Image.fromarray(np.roll(img, (3, 7), axis=(0, 1))).save(sample)
        with patch('app.filedialog.askopenfilename', return_value=str(sample)):
            app.open_sample()
        assert not app.results
        app.turn_map(False, -90)
        def register_shift(dlg):
            assert all(view.angle == 0 for view in dlg.views)
            for a, b in [(15, 48), (36, 20), (85, 60)]:
                gesture(dlg.views[0], '<Button-1>', (a, b))
                gesture(dlg.views[1], '<Button-1>', (a+7, b+3))
            with patch('views.messagebox.showinfo', side_effect=AssertionError):
                dlg.accept()
        modal(AlignmentDialog, register_shift)
        app.register_sample()
        app.update()
        assert sorted(r['status'] for r in app.results) == ['В допуске', 'Отклонение']
        report = folder/'Контроль.csv'
        with patch('app.filedialog.asksaveasfilename', return_value=str(report)):
            app.export_results()
        with report.open(encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f, delimiter=';'))
        assert {r['Результат'] for r in rows} == {'Отклонение', 'В допуске'}
        assert all(r['Заполнение %'] and r['Мин. округлость BGA %'] for r in rows)
        assert any('Контакт не найден' in r['Причины'] for r in rows)
        app.result_tree.selection_set(pin)
        app.update()
        modal(PhotoDialog, lambda dlg: paint_examples(dlg, shape=False))
        app.train_photo(sample=True)
        app.update()
        assert 'void_contrast' in app.frame['rules'][pin] and not app.results
        review_training(app, folder, pin, other)
        app.pin_tree.selection_set(other)
        app.update()
        mode = app.method_boxes['pad_method']
        mode.set('Сравнение ROI')
        mode.event_generate('<<ComboboxSelected>>')
        app.update()
        assert app.roi_panel.winfo_ismapped() and not app.paste_panel.winfo_ismapped()
        app.param['roi_delta'].set('12')
        app.param['roi_min'].set('95')
        app.teach()
        app.update()
        assert app.frame['rules'][other]['pad_method'] == 'roi'
        app.pin_tree.selection_set(pin)
        app.update()
        def use_edges(dlg):
            dlg.method.set('По контурам')
            dlg.method.event_generate('<<ComboboxSelected>>')
            dlg.edge.set('24')
            dlg.update()
            assert dlg.fit_button.winfo_ismapped() and dlg.apply_button.instate(['!disabled'])
            dlg.apply_button.invoke()
        modal(PhotoDialog,use_edges)
        app.train_photo()
        app.update()
        assert app.frame['rules'][pin]['void_method'] == 'contour'
        app.select_all_pins()
        app.update()
        assert app.method_boxes['pad_method'].get() == '—'
        app.preview()
        assert app.preview_rows[other]['roi_match'] == 100 and 'void_count' in app.preview_rows[pin]
        app.save()
        app.open_path(app.path)
        app.update()
        app.tabs.select(app.test_tab)
        sample_image = np.array(app.reference)
        sample_image[40:60,30:40] = 243
        Image.fromarray(sample_image).save(sample)
        with patch('app.filedialog.askopenfilename',return_value=str(sample)):
            app.open_sample()
        app.same_pose()
        app.update()
        by_pin = {r['pin']:r for r in app.results}
        assert by_pin[other]['roi_match'] == 0 and by_pin[other]['status'] == 'Отклонение'
        assert by_pin[pin]['void_level'] is None and by_pin[other]['reasons'] == ['Совпадение ROI']
        assert app.result_tree.item(other,'values')[-1] == '0.0'
        with patch('app.filedialog.asksaveasfilename', return_value=str(report)):
            app.export_results()
        with report.open(encoding='utf-8-sig',newline='') as f:
            exported = {r['Режим площадки']:r for r in csv.DictReader(f,delimiter=';')}
        assert exported['Сравнение ROI']['Совпадение ROI %'] == '0.0'
        assert exported['Контур пасты']['Поиск пустот'] == 'По контурам'

        reference = board_image()
        board = Board({'p':box(152,108,174,128)}, {'U':dict(x=160,y=119,angle=0,side='TOP',part='Q',pins=['p'])})
        frame = make_frame('Эталон',reference,{'kind':'8bit'},IDENTITY,[])
        frame.update(targets=['U'],rules={'p':contact_rule(pad_method='roi',roi_delta=15)})
        app.install(board,[frame],None)
        app.update()
        app.turn_map(False,90)
        assert app.board_view.angle == 90 and app.dirty
        tone = {**NEUTRAL,'brightness':13.,'contrast':1.12}
        def set_tone(dlg):
            dlg.set_tone(tone)
            dlg.accept()
        modal(ToneDialog,set_tone)
        app.tune_reference()
        np.testing.assert_array_equal(app.reference,adjust_photo(reference,tone))
        assert app.frame['photo'] == tone and app.dirty
        app.undo_training()
        np.testing.assert_array_equal(app.reference,reference)
        assert 'photo' not in app.frame
        modal(ToneDialog,set_tone)
        app.tune_reference()
        photo_recipe = folder/'Экспозиция.json'
        with patch('app.filedialog.asksaveasfilename',return_value=str(photo_recipe)):
            app.save(True)
        app.open_path(photo_recipe)
        assert app.board_view.angle == 90
        app.tabs.select(app.test_tab)
        app.auto_pose.set(True)
        app.auto_light.set(True)
        values = np.array(adjust_photo(reference,dict(brightness=22,contrast=.85)))
        values[108:128,152:174] = 230
        warp = cv2.getRotationMatrix2D((194,143),4,1.02)
        warp[:,2] += [7,-5]
        Image.fromarray(cv2.warpAffine(values,warp,reference.size)).save(sample)
        with patch('app.filedialog.askopenfilename',return_value=str(sample)):
            app.open_sample()
        app.update()
        assert 'Автосовмещение' in app.pose_info and app.exposure_info == 'Автоподбор'
        assert app.results[0]['roi_match'] < 2 and not app.dirty
        app.reference_button.invoke()
        app.update()
        dialog = next(w for w in app.winfo_children() if isinstance(w, ReferenceDialog))
        left, right = dialog.views
        for view, photo, point in [(left, app.reference, (153,118)), (right, app.sample, xy(app.sample_matrix,(153,118)))]:
            x, y = view.screen(xy(app.sample_matrix, (153,118)))
            pixel = app.tk.call(str(view.image_tk), 'get', round(x), round(y))[0]
            assert abs(pixel - photo.getpixel(tuple(map(round, point)))) < 12
        dialog.destroy()
        old_tone = app.sample_tone.copy()
        modal(ToneDialog,lambda dlg:dlg.set_tone(NEUTRAL))
        app.tune_sample()
        assert app.sample_tone == old_tone
        def reset_sample(dlg):
            dlg.set_tone(NEUTRAL)
            dlg.auto()
            assert dlg.current()['brightness'] < -10
            dlg.set_tone(NEUTRAL)
            dlg.accept()
        modal(ToneDialog,reset_sample)
        app.tune_sample()
        assert app.sample_tone == NEUTRAL and not app.dirty
        app.auto_light.set(False)
        app.toggle_exposure()
        app.auto_light.set(True)
        app.toggle_exposure()
        assert app.sample_tone == old_tone and app.results[0]['status'] == 'Отклонение'
        Image.new('L',reference.size,130).save(sample)
        with patch('app.filedialog.askopenfilename',return_value=str(sample)):
            app.open_sample()
        assert not app.results and app.sample_matrix is None and 'точкам' in app.registration_label.cget('text')
        check_frame_edges(app)
        check_training_map(app)
        check_crosshair(app.train_view)
        check_auto_measure(app, folder)
        check_reference_training(app, folder)
        check_series_training(app, folder)
        check_review_outline(app, folder)
        check_direct_edits_and_board_training(app, folder)
        check_order(app, folder)
        check_via_alignment(app, folder)
        check_remembered_folders(app, folder)
        check_local_references(app, folder)
        check_zone_preview(app, folder, make_zone_pdf(folder))
        assert not errors, errors
        print('Desktop workflow OK: CAD rotation, training, automatic pose/exposure, photo controls, pad suggestions, frame edges, inspection and CSV')
    finally:
        app.destroy()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', LOCALAPPDATA=temp):
        run(temp)
