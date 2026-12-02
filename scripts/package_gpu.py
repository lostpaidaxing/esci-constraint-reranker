"""Prepare a relocatable GPU kit, excluding venv/cache/credentials/raw 1.1GB data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import zipfile
from esci import ROOT
from esci.common import log_directory, path, sha256, write_json

items = []
items.append(path('logs/console/logs-tests.txt'))
for directory in ['esci','scripts','tests','configs','docs','prompts','reports','models/minilm-base']:
    for file in path(directory).rglob('*'):
        if file.is_file() and '__pycache__' not in file.parts and file.name != 'package_manifest.json':
            items.append(file)
for name in ['README.md','requirements.txt','requirements-tested.txt','pytest.ini','.gitignore','PREPARATION_STATUS.md','CURRENT_STATUS.md']:
    p = ROOT/name
    if p.exists():
        items.append(p)
for name in ['train.parquet','valid.parquet','test.parquet','query_manifest.parquet','manifest.json','audit_valid_50_queries.csv']:
    items.append(ROOT/'data/processed'/name)
for name in ['manifest.json','upstream_LICENSE','upstream_NOTICE','upstream_README.md']:
    items.append(ROOT/'data/raw'/name)
# Include only a completed supervised run, never a partial checkpoint being written.
finished_run = path('runs/e0_3060_seed42_v2')
if (finished_run/'completion.json').exists():
    items.extend(p for p in finished_run.rglob('*') if p.is_file())
    items.append(log_directory(finished_run)/'train_log.jsonl')
for baseline in ['runs/b1_pretrained', 'runs/bm25_valid']:
    items.extend(p for p in path(baseline).rglob('*') if p.is_file())
items = sorted(set(items))
inventory = {str(p.relative_to(ROOT)).replace('\\','/'): {'bytes':p.stat().st_size,'sha256':sha256(p)} for p in items}
dist = ROOT/'dist'; dist.mkdir(exist_ok=True)
archive = dist/'esci-gpu-ready.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for p in items:
        z.write(p,arcname=str(Path('esci-constraint-reranker')/p.relative_to(ROOT)))
    import json
    z.writestr('esci-constraint-reranker/BUNDLE_MANIFEST.json',json.dumps(inventory,indent=2))
with zipfile.ZipFile(archive) as z:
    bad = z.testzip()
    if bad:
        raise ValueError(f'Archive CRC check failed: {bad}')
write_json('reports/package_manifest.json', {'archive':str(archive),'bytes':archive.stat().st_size,
                                           'sha256':sha256(archive),'files':len(items), 'crc_verified':True})
print(f'GPU bundle verified: {archive} ({archive.stat().st_size/2**20:.1f} MiB)')
