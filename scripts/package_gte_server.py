"""Build the portable GTE scoring and training kit from completed local runs."""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from esci.common import log_directory, path
BASE = 'models/gte-reranker-modernbert-base'
RUN = 'runs/v2_gte_ordinary_seed42'
PREFIX = 'esci-gte-v2-server'


def read(name):
    return json.loads(path(name).read_text(encoding='utf-8'))


def main():
    splits = read('data/processed/manifest.json')['splits']
    selected = read(f'{RUN}/best_metrics.json')
    if selected['step'] != 1175 or read(f'{RUN}/completion.json')['smoke_only']:
        raise ValueError('The selected ordinary checkpoint has changed')
    names = [
        'scripts/env.sh', 'scripts/cloud_gte.sh', 'scripts/verify_bundle.py',
        'scripts/summarize_cloud_gte.py', 'requirements-cloud-gte.txt',
        'docs/SERVER_UPLOAD.md', 'docs/DATASET.md', 'docs/EXPERIMENT_PROTOCOL.md',
        'docs/CLOUD_TEACHER_PILOT.md', 'reports/GTE_SELF_MINING.md', 'reports/gte_self_mining.json',
        'reports/GTE_HARD_TRANSFER.md', 'reports/gte_hard_transfer.json',
        'configs/v2_gte_ordinary_3060.yaml', 'configs/v2_gte_hard50_3060.yaml',
        'runs/v2_gte_self/hard10.yaml', 'runs/v2_gte_self/hard50.yaml',
        'runs/v2_gte_self/pool/hard_pairs.parquet', 'runs/v2_gte_self/pool/manifest.json',
        'data/teacher/hard/hard_pairs.parquet', 'data/teacher/hard/manifest.json',
        'data/processed/manifest.json', 'data/processed/query_manifest.parquet',
        'data/raw/upstream_LICENSE', 'data/raw/upstream_NOTICE', 'data/raw/upstream_README.md',
        'data/raw/manifest.json', f'{RUN}/config.json', f'{RUN}/completion.json',
        f'{RUN}/best_metrics.json', f'{RUN}/provenance.json', f'{RUN}/train_log.jsonl',
        f'{BASE}/source.json', f'{BASE}/README.md', f'{RUN}/best/attributes.pt']
    names += [f'data/processed/{s}.parquet' for s in ('train', 'valid', 'test')]
    names += [f'esci/{name}.py' for name in ('__init__', 'common', 'metrics', 'model', 'score', 'train')]
    for directory in (BASE, f'{RUN}/best'):
        names += [f'{directory}/{n}' for n in ('config.json', 'model.safetensors', 'tokenizer.json',
                                               'special_tokens_map.json', 'tokenizer_config.json')]
    dist = ROOT / 'dist'
    dist.mkdir(exist_ok=True)
    archive = dist / f'{PREFIX}.zip'
    with tempfile.NamedTemporaryFile(dir=dist, suffix='.partial', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        manifest = {}
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for name in sorted(names):
                file = log_directory(RUN) / 'train_log.jsonl' if name == f'{RUN}/train_log.jsonl' else path(name)
                checksum = hashlib.sha256()
                length = 0
                with file.open('rb') as src, out.open(f'{PREFIX}/{name}', 'w') as dest:
                    for block in iter(lambda: src.read(2**20), b''):
                        if name.endswith('.sh'):
                            block = block.replace(b'\r\n', b'\n')
                        elif name.startswith('docs/') and name.endswith('.md'):
                            block = block.replace(b'results/reports/', b'reports/').replace(b'results/runs/', b'runs/')
                        dest.write(block)
                        checksum.update(block)
                        length += len(block)
                manifest[name] = {'sha256': checksum.hexdigest(), 'bytes': length}
            for split, metadata in splits.items():
                if metadata['sha256'] != manifest[f'data/processed/{split}.parquet']['sha256']:
                    raise ValueError('Split has changed: ' + split)
            original = next(f for f in read(f'{BASE}/source.json')['files'] if f['rfilename'] == 'model.safetensors')
            if original['lfs']['sha256'] != manifest[f'{BASE}/model.safetensors']['sha256']:
                raise ValueError('Base weights differ from pinned source')
            out.writestr(f'{PREFIX}/BUNDLE_MANIFEST.json', json.dumps(manifest, indent=2))
        with zipfile.ZipFile(temporary) as check:
            if check.testzip() is not None:
                raise ValueError('ZIP failed CRC verification')
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    with archive.open('rb') as f:
        print(f'{archive.name}  {archive.stat().st_size} bytes  {hashlib.file_digest(f, "sha256").hexdigest()}')


if __name__ == '__main__':
    main()
