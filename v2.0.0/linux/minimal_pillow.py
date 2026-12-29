"""Build a local-only minimal Pillow wheel for this dedicated Linux environment."""
from pathlib import Path
import base64,csv,hashlib,io,sys,zipfile
def sha(data):return hashlib.sha256(data).hexdigest()
original,=Path('original').glob('pillow-*.whl')
if sha(original.read_bytes())!='5f56499c1a74d2b862beb0c33b8016f99d095858455df9d21583bbbc1c15b582':
    raise ValueError('Unexpected Pillow input')
version='13.0.0+pysared.1'
folder='pillow-'+version+'.dist-info/'
output=Path(original.name.replace('-13.0.0-', '-'+version+'-'))
record=io.StringIO(newline='')
writer=csv.writer(record,lineterminator='\n')
removed=[]
def add(name,data):
    digest=base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
    out.writestr(zipfile.ZipInfo(name,(2026,12,29,0,0,0)),data,compress_type=zipfile.ZIP_DEFLATED)
    writer.writerow([name,'sha256='+digest,len(data)])
with zipfile.ZipFile(original) as src,zipfile.ZipFile(output,'x') as out:
    for old in src.namelist():
        if old.endswith('/') or old.endswith(('/RECORD','/RECORD.jws','/RECORD.p7s')):continue
        if old.startswith(('PIL/ImageMath.','PIL/_imagingmath.')):
            removed.append(old)
            continue
        name=old.replace('pillow-13.0.0.dist-info/',folder)
        data=src.read(old)
        if name==folder+'METADATA':
            data=data.replace(b'Version: 13.0.0\n',b'Version: '+version.encode()+b'\n',1)
            if b'Version: '+version.encode() not in data:raise ValueError('Metadata mismatch')
        add(name,data)
    print('VERIFY omitted',removed)
    if 'PIL/ImageMath.py' not in removed or not any(n.startswith('PIL/_imagingmath.') and n.endswith('.so') for n in removed):
        raise ValueError('Unexpected ImageMath module layout')
    add(folder+'LOCAL-CHANGES.txt',b'2026-12-29 pySAred_EH site build. Omitted PIL.ImageMath and PIL._imagingmath for GHSA-rr9w-vmjp-9cg9. All other Pillow runtime files unchanged.\n')
    writer.writerow([folder+'RECORD','',''])
    out.writestr(zipfile.ZipInfo(folder+'RECORD',(2026,12,29,0,0,0)),record.getvalue().encode())
print('VERIFY local Pillow',sha(output.read_bytes()),removed)
