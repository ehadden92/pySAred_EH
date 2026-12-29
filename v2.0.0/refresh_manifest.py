"""Refresh tracked entries in an edited source copy. Review newly added files separately."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
p=root/'MANIFEST_SHA256.txt'
names=[s.split('  ',1)[1] for s in p.read_text().splitlines()]
for name in names:
    if not (root/name).resolve().is_relative_to(root):
        raise ValueError('Path outside source')
p.write_bytes(''.join(hashlib.sha256((root/n).read_bytes()).hexdigest()+'  '+n+'\n' for n in names).encode())
