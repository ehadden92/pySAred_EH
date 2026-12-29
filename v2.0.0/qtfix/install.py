"""Install the verified, locally patched QtGui into the dedicated environment."""
import base64,csv,hashlib,importlib.metadata as md,json,os,shutil,sys,tempfile
from pathlib import Path
if sys.prefix==sys.base_prefix or not sys.flags.isolated:raise SystemExit('Use python -I in a clean venv')
here=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
dest='PySide6/Qt6Gui.dll' if sys.platform=='win32' else 'PySide6/Qt/lib/libQt6Gui.so.6'
dist=md.distribution('PySide6-Essentials')
if dist.version!='6.12.1':raise SystemExit('Unexpected Qt version')
target=Path(dist.locate_file(dest))
if not target.is_file() or target.is_symlink() or not target.resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit('Unexpected target')
record,=[Path(dist.locate_file(n)) for n in dist.files if n.name=='RECORD' and '.dist-info' in str(n)]
with record.open(encoding='utf8',newline='') as f:rows=list(csv.reader(f))
entry,=[row for row in rows if row[0]==dest]
def rec(d):return 'sha256='+base64.urlsafe_b64encode(bytes.fromhex(d)).decode().rstrip('=')
if entry[1]!=rec(sha(target)):raise ValueError('Unverified base library')
directory=Path(os.environ['PYSARED_QT_DIR']).resolve()
lib=directory/target.name
expected=json.loads((here/'qt-hashes.json').read_text())[target.name]
if lib.is_symlink():raise ValueError('Unexpected QtGui symlink')
data=lib.read_bytes()
if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('QtGui digest mismatch')
with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
    p=Path(tmp)/target.name
    p.write_bytes(data)
    if sha(p)!=expected:raise ValueError('QtGui copy mismatch')
    if sys.platform=='linux':
        import subprocess,re
        output=subprocess.check_output(['readelf','-d',str(p)],env=dict(os.environ,LC_ALL='C'),text=True)
        if re.findall(r'(?:RUNPATH|RPATH).*?\[(.*?)\]',output)!=['$ORIGIN']:raise ValueError('Unsafe QtGui search path')
    p.replace(target)
entry[1:]=[rec(expected),str(target.stat().st_size)]
with record.open('w',encoding='utf8',newline='') as f:csv.writer(f).writerows(rows)
from PySide6 import QtGui
if sys.platform=='win32':
    import ctypes
    w=ctypes.WinDLL('kernel32',use_last_error=True)
    w.GetModuleHandleW.restype=ctypes.c_void_p
    buf=ctypes.create_unicode_buffer(32768)
    handle=w.GetModuleHandleW('Qt6Gui.dll')
    if not handle or not w.GetModuleFileNameW(ctypes.c_void_p(handle),buf,len(buf)) or not Path(buf.value).samefile(target):raise ValueError('QtGui not loaded from expected path')
else:
    if str(target.resolve()) not in Path('/proc/self/maps').read_text():raise ValueError('QtGui not loaded from expected path')
print('VERIFIED loaded patched QtGui',expected)


