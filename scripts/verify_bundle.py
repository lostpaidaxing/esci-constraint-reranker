import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent
manifest = json.loads((root/'BUNDLE_MANIFEST.json').read_text(encoding='utf-8'))
for relative, info in manifest.items():
    file = root/relative
    if not file.is_file() or file.stat().st_size != info['bytes']:
        raise ValueError(f'Missing/wrong-size file: {relative}')
    h = hashlib.sha256()
    with file.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    if h.hexdigest() != info['sha256']:
        raise ValueError(f'Checksum mismatch: {relative}')
print(f'Verified {len(manifest)} bundled files.')
