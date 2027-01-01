"""Build and test a portable Windows x64 candidate. Never publish or sign."""
from pathlib import Path
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'pySAred_EH'
OUTPUT = NAME + '_2.0.0_Windows_x64'
NOTICES = ('LICENSE', 'LICENSE-upstream-MIT.txt', 'NOTICE.md', 'AUTHORS.md',
           'THIRD_PARTY_NOTICES.txt', 'REBUILD.md', 'RIGHTS_AND_PERMISSIONS.md', 'CITATION.cff', 'SECURITY.md', 'INSTALL.md', 'README.md', 'CURVATURE.md')


def run(*args, **kwargs):
    subprocess.run([sys.executable, '-m', *args], cwd=ROOT, check=True, **kwargs)


def freeze(temp):
    dist = temp / 'dist'
    run('PyInstaller', '--clean', '--distpath', str(dist), '--workpath', str(temp / 'work'),
        str(ROOT / 'packaging_windows/portable.spec'))
    return dist / (OUTPUT + ('.exe' if os.name == 'nt' else ''))


def test_moved(exe, temp):
    # Only the executable travels. Run it outside both the source and build folders.
    folder = temp / 'Relocated application'
    folder.mkdir()
    moved = folder / exe.name
    shutil.copy2(exe, moved)
    work = temp / 'Empty working directory'
    work.mkdir()
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1')
    for key in ('PYTHONHOME', 'PYTHONPATH', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH'):
        env.pop(key, None)
    env['PATH']=os.pathsep.join([str(Path(env['SYSTEMROOT'])/'System32'),env['SYSTEMROOT']])
    subprocess.run([str(moved), '--self-test'], cwd=work, check=True, timeout=240, env=env)
    if moved.read_bytes() != exe.read_bytes():
        raise RuntimeError('Relocated executable changed')


def main():
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise SystemExit('Build on 64-bit Windows with x64 Python 3.13.')
    if sys.version_info[:2] != (3, 13) or sys.maxsize < 2**32:
        raise SystemExit('Use x64 Python 3.13.')
    out = ROOT / 'candidate'
    if out.exists() and any(out.iterdir()):
        raise SystemExit('Move the earlier candidate outside this folder before rebuilding.')
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    run('pip', 'check')
    run('pytest', '-q', *[p.name for p in sorted(ROOT.glob('test_*.py'))], env=env)
    run('packaging_windows.launcher', '--self-test', env=env)
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        exe = freeze(temp)
        test_moved(exe, temp)
        out.mkdir(exist_ok=True)
        for file in NOTICES:
            shutil.copy2(ROOT / file, out / file)
        with (out / 'build-environment.json').open('wb') as stream:
            run('pip', 'list', '--format=json', stdout=stream)
        shutil.copy2(exe, out / exe.name)
        with (out / exe.name).open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        (out / 'SHA256SUMS.txt').write_text(digest + '  ' + exe.name + '\n', encoding='ascii')
        print('Unsigned candidate passed automated checks:', out / exe.name)


if __name__ == '__main__':
    main()
