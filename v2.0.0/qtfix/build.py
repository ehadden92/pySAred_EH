"""Rebuild QtGui for the 6.12.1 PySide Essentials kit, using Qt's two official fixes."""
from pathlib import Path
import hashlib,sys,subprocess,shutil,urllib.request,tarfile,zipfile,os
win=sys.platform=='win32'
def run(*a,**kw):subprocess.run(a,check=True,**kw)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(name,url,h):
    p=Path(name)
    if not p.exists():
        with urllib.request.urlopen(url,timeout=180) as r,p.open('xb') as f:
            if not r.url.startswith('https://'):raise ValueError('insecure mirror')
            shutil.copyfileobj(r,f)
    if sha(p)!=h:raise ValueError(name)
    print('Verified',name,h,flush=True)
base='https://download.qt.io/official_releases/qt/6.12/'
get('fix.zip',base+'CVE-2026-124632-qtbase-6.12.zip','a3218e14cf7774af1f34eb91a4e12784a39d9f2071944c3a79d46920e0382ea1')
get('qt.tar.xz',base+'6.12.1/single/qt-everywhere-src-6.12.1.tar.xz','cedb7a6dd4aec5d1c9d03df46028a523c9a274869528a6f3041667f47d14966f')
src=Path('qt-everywhere-src-6.12.1/qtbase')
if src.exists():raise ValueError('Run in an empty build folder')
run('tar','-xf','qt.tar.xz',str(src.as_posix()))
if src.is_dir():
    with zipfile.ZipFile('fix.zip') as z:
        for i,h in enumerate(['5c8d6eef3ec33c8c2b5119ab25edd134e91f12cb852ebb999baaf8a0dd4119a0','3bd4eddb66b774d98de7c25c268eb1344c48c58e3b2bf9a4c22e76202255e751'],1):
            data=z.read(f'CVE-2026-124632-qtbase-6.12-000{i}.diff')
            if hashlib.sha256(data).hexdigest()!=h:raise ValueError(i)
            # The accompanying Qt test changes target a different test tree.
            # Apply each complete production diff and require a change each time.
            engine=src/'src/gui/text/freetype/qfontengine_ft.cpp'
            old=sha(engine)
            run('git','apply','--include=src/gui/text/freetype/qfontengine_ft.cpp','--whitespace=nowarn','-',input=data,cwd=src)
            if sha(engine)==old:raise ValueError('Patch skipped')
            print('APPLIED',i,old,sha(engine),flush=True)
    Path('patched').write_text(sha(src/'src/gui/text/freetype/qfontengine_ft.cpp'))
print('PATCHED',Path('patched').read_text(),flush=True)
opts=['-DQT_FEATURE_freetype=ON','-DQT_FEATURE_system_freetype=OFF','-DQT_FEATURE_system_harfbuzz=OFF','-DQT_FEATURE_system_png=OFF','-DQT_FEATURE_system_zlib='+('OFF' if win else 'ON'),'-DQT_BUILD_TESTS=OFF','-DQT_BUILD_EXAMPLES=OFF','-DQT_BUILD_BENCHMARKS=OFF','-DQT_BUILD_TOOLS_BY_DEFAULT=OFF','-DCMAKE_BUILD_TYPE=Release','-DCMAKE_INSTALL_PREFIX='+str(Path('inst').absolute())]
if win:
    # Qt uses headers only. Expose the same Vulkan interface as the Qt platform plugins.
    rev='217e93c664ec6704ec2d8c36fa116c1a4a1e2d40'
    run('git','init','-q','vk')
    run('git','-C','vk','fetch','--depth=1','https://github.com/KhronosGroup/Vulkan-Headers.git',rev)
    run('git','-C','vk','checkout','--detach',rev)
    if subprocess.check_output(['git','-C','vk','rev-parse','HEAD'],text=True).strip()!=rev:raise ValueError('Vulkan headers')
    opts+=['-DVulkan_INCLUDE_DIR='+Path('vk/include').absolute().as_posix(),'-DQT_FEATURE_vulkan=ON']
if not win:opts+=['-DQT_FEATURE_accessibility_atspi_bridge=ON','-DQT_FEATURE_wayland=ON','-DQT_FEATURE_xcb=ON','-DCMAKE_CXX_FLAGS_RELEASE=-O1 -DNDEBUG','-DCMAKE_INSTALL_RPATH=$ORIGIN','-DCMAKE_BUILD_RPATH_USE_ORIGIN=ON','-DQT_FEATURE_system_pcre2=OFF','-DQT_FEATURE_system_doubleconversion=OFF']
run('cmake','-G','Ninja','-S',src,'-B','b',*opts)
run('cmake','--build','b','--target','Gui','--parallel','3')
out=Path('out')
out.mkdir(exist_ok=True)
lib='Qt6Gui.dll' if win else 'libQt6Gui.so.6'
p=out/lib
shutil.copyfile(Path('b/bin' if win else 'b/lib')/lib,p)
if not win:
    # Remove CMake's empty build-tree search element and verify the installed lookup path.
    import re
    def paths():
        return re.findall(r'(?:RUNPATH|RPATH).*?\[(.*?)\]',subprocess.check_output(['readelf','-d',p],env=dict(os.environ,LC_ALL='C'),text=True))
    if paths()==['$ORIGIN:']:
        Path('rpath.cmake').write_text('file(RPATH_CHANGE FILE "out/libQt6Gui.so.6" OLD_RPATH "$ORIGIN:" NEW_RPATH "$ORIGIN")')
        run('cmake','-P','rpath.cmake')
    if paths()!=['$ORIGIN']:raise ValueError(paths())
    run('readelf','-d',p)
print('OUTPUT',lib,sha(p))
shutil.copyfile('fix.zip',out/'fix.zip')
shutil.copyfile('patched',out/'patched.txt')

