"""Reproduce the upstream source mirror and collect Qt attribution evidence."""
from pathlib import Path
import hashlib, json, os, re, tarfile, urllib.request, shutil
import posixpath
sources = {
 'qt-everywhere-src-6.12.1.tar.xz':('https://download.qt.io/official_releases/qt/6.12/6.12.1/single/', 'cedb7a6dd4aec5d1c9d03df46028a523c9a274869528a6f3041667f47d14966f'),
 'pyside-setup-everywhere-src-6.12.1.tar.xz':('https://download.qt.io/official_releases/QtForPython/pyside6/PySide6-6.12.1-src/', '0aa1cc6fccad1a3d326c01a793597d2c7cc9c81a9da2c2dd37e5d0bab04f2300')}
out=Path('qt-evidence')
out.mkdir(exist_ok=True)
manifest={}
with (out/'Qt-source-notices.txt').open('w',encoding='utf8') as report:
    report.write('Upstream notice inventory for review. Includes optional features. Match this list against the final binaries before redistribution.\n')
    seen={}
    for filename,(url,digest) in sources.items():
        p=Path(filename)
        if not p.exists():
            with urllib.request.urlopen(url+filename,timeout=120) as response,p.open('wb') as f:
                if not response.url.startswith('https://'):raise ValueError('Require HTTPS mirror')
                shutil.copyfileobj(response,f)
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError(filename)
        print('Verified',filename,digest)
        manifest[filename]=dict(url=url+filename,sha256=digest)
        with tarfile.open(p,'r|xz') as archive:
            for entry in archive:
                if not entry.isfile(): continue
                path=entry.name
                if filename.startswith('qt-everywhere') and path.split('/')[1] not in ('qtbase','qtdeclarative','qtsvg','qtshadertools','qtimageformats','qttools','qtnetworkauth','qttranslations','qtwebsockets','qtwayland','LICENSES'):continue
                if not (re.match(r'^(license|licence|copyright|notice|copying|qt_attribution|authors|credits)([-_.].*)?$',posixpath.basename(path),re.I) or '/LICENSES/' in path):continue
                if entry.size>4000000:raise ValueError(path)
                data=archive.extractfile(entry).read()
                if b'\x00' in data:continue
                key=hashlib.sha256(data).hexdigest()
                print('\n====',path,'====',file=report)
                if key in seen:print('See',seen[key],file=report)
                else:
                    print(data.decode('utf-8-sig',errors='replace'),file=report)
                    seen[key]=path
    print('Unique upstream notice files:',len(seen))
    if len(seen)<20:raise ValueError('Incomplete attribution inventory')
(out/'qt-sources.json').write_text(json.dumps(manifest,indent=2))
