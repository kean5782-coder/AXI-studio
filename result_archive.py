# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
"""Локальные архивы проверок. Каждая полностью измеренная плата записывается одной транзакцией."""

import io
import json
import os
import sqlite3
import tempfile
import zlib
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path

from PIL import Image

from inspection import parse_document, recipe_document
from order_inspection import Capture, board_summary


def archive_folder():
    return Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'AXI Studio' / 'Результаты проверок'


def pack(value):
    return zlib.compress(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode(), 4)


def unpack(data):
    return json.loads(zlib.decompress(data))


@contextmanager
def connection(path, mode='ro'):
    with closing(sqlite3.connect(path.as_uri() + '?mode=' + mode, uri=True)) as db, db:
        yield db


def create_archive(label, board, frames, names):
    folder = archive_folder()
    folder.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime('%Y-%m-%d %H-%M-%S')
    with tempfile.NamedTemporaryFile(dir=folder, prefix=f'{stamp} {label[:72]} ', suffix='.axiresult', delete=False) as f:
        path = Path(f.name)
    try:
        with connection(path, 'rw') as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE recipe (data BLOB NOT NULL)')
            db.execute('CREATE TABLE boards (id INTEGER PRIMARY KEY, name TEXT, summary TEXT)')
            db.execute('CREATE TABLE captures (board INTEGER, pos INTEGER, data BLOB, photo BLOB, PRIMARY KEY(board,pos))')
            # The measured contours are in the rows. Training samples are unnecessary for playback.
            document = recipe_document(board, [{k:v for k,v in frame.items() if k != 'examples'} for frame in frames])
            document.pop('component_defaults', None)
            db.execute('INSERT INTO recipe VALUES (?)', (pack(document),))
            db.executemany('INSERT INTO boards(id,name) VALUES (?,?)', enumerate(names))
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def save_capture(db, number, pos, capture, rows):
    photo = None
    if capture.photo is not None:
        stream = io.BytesIO()
        capture.photo.save(stream, 'PNG', compress_level=4)
        photo = stream.getvalue()
    data = [capture.index, capture.path.name if capture.path else '', capture.matrix, capture.note, rows]
    db.execute('INSERT INTO captures VALUES (?,?,?,?)', (number, pos, pack(data), photo))


def finish_board(db, number, results):
    summary = board_summary(results)
    db.execute('UPDATE boards SET summary=? WHERE id=?', (summary, number))
    return summary


def save_single(board, frame, name, sample, matrix, rows, note):
    path = create_archive(name, board, [frame], [name])
    capture = Capture(0, Path(name), matrix, note=note, photo=sample)
    try:
        with connection(path, 'rw') as db:
            save_capture(db, 0, 0, capture, rows)
            finish_board(db, 0, [(capture, rows)])
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def read_archive(path):
    with connection(path) as db:
        board, frames = parse_document(unpack(db.execute('SELECT data FROM recipe').fetchone()[0]))
        boards = db.execute('SELECT name,summary FROM boards ORDER BY id').fetchall()
    return board, frames, boards


def read_board(path, number):
    with connection(path) as db:
        results = []
        for (blob,) in db.execute('SELECT data FROM captures WHERE board=? ORDER BY pos', (number,)):
            index, name, matrix, note, rows = unpack(blob)
            results.append((Capture(index, Path(name) if name else None, matrix, note=note), rows))
        return results


def read_photo(path, number, pos):
    with connection(path) as db:
        (data,) = db.execute('SELECT photo FROM captures WHERE board=? AND pos=?', (number, pos)).fetchone()
    if data is not None:
        with Image.open(io.BytesIO(data)) as image:
            return image.copy()
