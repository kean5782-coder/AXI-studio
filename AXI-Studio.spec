# -*- mode: python ; coding: utf-8 -*-
# © 2026 kean5782-coder. AXI Studio — только для некоммерческого использования. См. LICENSE.
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfile
import sys

from PyInstaller.utils.hooks import copy_metadata

a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=[],
    datas=copy_metadata('gerbonara') + [('LICENSE', '.')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['gerbonara.newstroke'],
    noarchive=False,
    optimize=0,
)
# Only still images are processed. Omit the optional video decoder.
a.binaries = [entry for entry in a.binaries if not Path(entry[0]).name.startswith('opencv_videoio_ffmpeg')]
# PyInstaller can silently exclude tkinter when its Tcl probe cannot read init.tcl.
modules = {name for name, *_ in a.pure}
files = {Path(name).as_posix() for name, *_ in a.binaries + a.datas}
if 'tkinter' not in modules or not {'_tkinter.pyd', '_tcl_data/init.tcl', '_tk_data/tk.tcl'} <= files:
    raise SystemExit('Сборка остановлена: проверьте доступ Python к Tcl/Tk и повторите с --clean.')
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='AXI-Studio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

# Keep notices readable without launching the executable.
for name in ('LICENSE', 'THIRD_PARTY_NOTICES.md'):
    copyfile(Path(SPECPATH) / name, Path(DISTPATH) / name)
notices = Path(DISTPATH, 'licenses')
notices.mkdir(exist_ok=True)
python_license = Path(sys.base_prefix, 'LICENSE.txt')
if python_license.is_file():
    copyfile(python_license, notices / 'Python.txt')
for dest, source, _ in a.datas:
    if Path(dest).name == 'license.terms':
        copyfile(source, notices / (Path(dest).parent.name + '.terms'))
for name in ('gerbonara', 'shapely', 'numpy', 'pillow', 'opencv-python-headless', 'pypdfium2'):
    package = distribution(name)
    for file in package.files or ():
        if file.parts[0].endswith('.dist-info') and (
                'licenses' in file.parts or file.name.startswith(('LICENSE', 'NOTICE', 'COPYING'))):
            target = notices.joinpath(*file.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(file.locate(), target)
