"""Collect upstream archives beside a matching application source ZIP for private review."""
import hashlib,json,shutil,sys,zipfile,urllib.request,time,tarfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
app=Path(sys.argv[1])
out=Path(sys.argv[2])
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if not app.is_file() or app.name!='pySAred_EH-2.0.0-source.zip':
    raise ValueError('Wrong source kit')
with zipfile.ZipFile(app) as z:
    catalog=json.loads(z.read('pySAred_EH-2.0.0/source-archives.json'))
if catalog!=json.loads(Path(__file__).with_name('source-archives.json').read_bytes()):raise ValueError('Mismatched archive catalog')
out.mkdir(exist_ok=False)
def get(pair):
    key,entry=pair
    url=entry['url']
    base=url.split('/')[-1]
    if not base.endswith(('.zip','.tar.gz','.tar.xz','.tgz')):base=key+'-'+base+'.tar.gz'
    target=out/base
    if not url.startswith('https://') or Path(base).name!=base:raise ValueError('Invalid source')
    if not target.is_file() or digest(target)!=entry['sha256']:
        part=target.with_suffix('.partial')
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=180) as r,part.open('wb') as f:
                    if not r.url.startswith('https://'):raise ValueError('non-TLS mirror')
                    shutil.copyfileobj(r,f)
                if digest(part)!=entry['sha256']:raise ValueError('Source mismatch '+base)
                part.replace(target)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(5)
    print('VERIFY source',key,target.stat().st_size,flush=True)
    return (key,dict(entry,filename=base,size=target.stat().st_size))
with ThreadPoolExecutor(4) as pool:
    checked=dict(pool.map(get,catalog.items()))
if len(checked)!=22:raise ValueError('Incomplete catalog')
(out/'source-index.json').write_text(json.dumps(checked,indent=2))
shutil.copyfile(app,out/app.name)
(out/'SHA256SUMS.txt').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256SUMS.txt'))
print('VERIFY complete',len(checked),'upstream archives and application kit')

