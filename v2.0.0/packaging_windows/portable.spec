# Windows supplies the Universal CRT. The user or site supplies Microsoft VC++ x64.
from pathlib import Path
import sys
blas=list((Path(sys.prefix)/'Lib/site-packages/scipy_openblas64/lib').glob('*.dll'))
if not blas: raise RuntimeError('No BLAS DLL')
root = Path(SPECPATH).parent
notices = ['LICENSE','LICENSE-upstream-MIT.txt','NOTICE.md','AUTHORS.md',
           'THIRD_PARTY_NOTICES.txt','REBUILD.md','RIGHTS_AND_PERMISSIONS.md',
           'CITATION.cff','SECURITY.md','INSTALL.md','README.md','CURVATURE.md','MANIFEST_SHA256.txt','pySAred_EH.py']
import hashlib
qt_hash=root/'qtgui.sha256'
qt_dll=Path(sys.prefix)/'Lib/site-packages/PySide6/Qt6Gui.dll'
qt_hash.write_text(hashlib.sha256(qt_dll.read_bytes()).hexdigest())
notices.append(qt_hash.name)
a = Analysis([str(root/'packaging_windows/launcher.py')], pathex=[str(root)],
    binaries=[(str(p),".") for p in blas],
    datas=[(str(root/n),'.') for n in notices]+[(str(root/'examples/two_slit_vertical'),'examples/two_slit_vertical')],
    hiddenimports=['matplotlib.backends.backend_qtagg'],
    excludes=['Cython','cython','pytest','_pytest','PIL.ImageMath','PIL._imagingmath'])
def keep(item):
    name = Path(item[0]).name.lower()
    if name.endswith('.dll') and name.startswith(('vcruntime','msvcp','msvcr','vcomp','concrt','ucrtbase','api-ms-win-','ext-ms-win-','vccorlib','mfc14','atl14')):
        print('System prerequisite:',name)
        return False
    return True
import hashlib, json
verified = json.loads((root/'packaging_windows/openssl.json').read_text())
binaries = []
for item in filter(keep,a.binaries):
    name = Path(item[0]).name.lower()
    if name in ('libssl-3-x64.dll','libcrypto-3-x64.dll','qopensslbackend.dll') or name in verified:
        continue
    if name.startswith(('libssl','libcrypto')) and name.endswith('.dll'):
        raise RuntimeError('Unexpected OpenSSL dependency')
    binaries.append(item)
for name, digest in verified.items():
    path = root/'verified-ssl'/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('OpenSSL integrity check failed')
    binaries.append((name,str(path),'BINARY'))
datas = list(filter(keep,a.datas))
pyz = PYZ(a.pure)
exe = EXE(pyz,a.scripts,binaries,datas,[],name='pySAred_EH_2.0.0_Windows_x64',
          debug=False,strip=False,upx=False,console=False)
