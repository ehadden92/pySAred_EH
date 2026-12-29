"""Collect an offline preflight record in a clean source extraction. Use an approved venv."""
from pathlib import Path
import os, sys, json, hashlib, subprocess, platform, importlib.metadata as md
os.environ['HDF5_PLUGIN_PRELOAD']='::'
os.environ['OPENBLAS_NUM_THREADS']='1'
root=Path.cwd()
if not sys.flags.isolated: raise SystemExit('Run python -I from a trusted venv')
if sys.prefix==sys.base_prefix: raise SystemExit('Use a dedicated venv')
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest=root/'MANIFEST_SHA256.txt'
for line in manifest.read_text().splitlines():
    expected,name=line.split('  ',1)
    p=root/name
    if not p.resolve().is_relative_to(root) or digest(p)!=expected:
        raise SystemExit('Source manifest mismatch')
subprocess.run([sys.executable,'-I','-m','pip','check'],check=True,stdout=sys.stderr)
sys.path.insert(0,str(root))
import importlib.util
if md.version('pillow')!='13.0.0+pysared.1' or any(importlib.util.find_spec(m) is not None for m in ['PIL.ImageMath','PIL._imagingmath']):
    raise SystemExit('Pillow environment requires review')
from PIL import Image
import io
with io.BytesIO() as data:
    Image.new('RGB',(3,3),'red').save(data,format='PNG')
    data.seek(0)
    with Image.open(data) as image:
        if image.getpixel((1,1))!=(255,0,0):raise RuntimeError('PNG check failed')
import site_check
from PySide6 import QtWidgets
app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
report=site_check.check()
qt=Path(md.distribution('PySide6-Essentials').locate_file('PySide6/Qt/lib/libQt6Gui.so.6')).resolve()
if digest(qt)!=json.loads((root/'qtfix/qt-hashes.json').read_bytes())[qt.name] or str(qt) not in Path('/proc/self/maps').read_text():
    raise SystemExit('Patched QtGui required')
report['patched_qtgui_sha256']=digest(qt)
from packaging_windows import launcher
if launcher.program.EH_VERSION!='2.0.0':raise SystemExit('Unexpected version')
launcher.check_bundle()
if report['platform_plugin'] in ('offscreen','minimal'):
    raise SystemExit('Use a graphical session for the display check')
native={}
for d in md.distributions():
    for item in d.files or []:
        if '.so' in item.name and (item.name.endswith('.so') or '.so.' in item.name):
            path=Path(d.locate_file(item))
            if path.is_file() and path.resolve().is_relative_to(Path(sys.prefix).resolve()):
                native[str(item)]=digest(path)
report.update(scope='2.0.0 graphical synthetic preflight only',manifest_sha256=digest(manifest),
              system=platform.freedesktop_os_release().get('PRETTY_NAME'),native_wheel_files=native,
              distributions=sorted((d.metadata['Name'],d.version) for d in md.distributions()))
report['checks'].extend(['ImageMath modules absent','PNG round trip','Source manifest','Installed dependency consistency','GUI defaults','Synthetic replay, export, covariance and row indices'])
result=json.dumps(report,indent=2)
if len(sys.argv)>1:
    with open(sys.argv[1],'x',encoding='utf8') as out:out.write(result+'\n')
else:print(result)
