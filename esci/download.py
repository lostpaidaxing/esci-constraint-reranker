"""Download the official Git LFS objects, verifying size AND SHA256."""
import argparse
import re
import time
import requests
from .common import path, sha256, write_json

FILES = ['shopping_queries_dataset_examples.parquet', 'shopping_queries_dataset_products.parquet']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--revision', default='main')
    args = ap.parse_args()
    session = requests.Session()
    root = f'https://raw.githubusercontent.com/amazon-science/esci-data/{args.revision}'
    manifest = {'repository': 'https://github.com/amazon-science/esci-data', 'revision': args.revision, 'files': {}}
    for name in FILES:
        pointer_url = f'{root}/shopping_queries_dataset/{name}'
        response = session.get(pointer_url, timeout=60)
        response.raise_for_status()
        pointer = response.text
        digest = re.search(r'oid sha256:([a-f0-9]{64})', pointer).group(1)
        size = int(re.search(r'size (\d+)', pointer).group(1))
        target = path('data/raw') / name
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f'https://media.githubusercontent.com/media/amazon-science/esci-data/{args.revision}/shopping_queries_dataset/{name}'
        if not (target.exists() and target.stat().st_size == size and sha256(target) == digest):
            part = target.with_suffix('.part')
            for attempt in range(3):
                try:
                    print(f'Downloading {name}: {size / 1e6:.1f} MB', flush=True)
                    with session.get(url, stream=True, timeout=(30, 120)) as r:
                        r.raise_for_status()
                        with part.open('wb') as out:
                            for block in r.iter_content(1024 * 1024):
                                out.write(block)
                    if part.stat().st_size != size or sha256(part) != digest:
                        raise ValueError(f'Integrity check failed for {name}')
                    part.replace(target)
                    break
                except (requests.RequestException, ValueError):
                    if attempt == 2:
                        raise
                    time.sleep(2)
        manifest['files'][name] = {'url': url, 'sha256': digest, 'bytes': size}
        write_json('data/raw/manifest.json', manifest)
    for name in ['LICENSE', 'NOTICE', 'README.md']:
        r = session.get(f'{root}/{name}', timeout=60)
        r.raise_for_status()
        (path('data/raw') / f'upstream_{name}').write_text(r.text, encoding='utf-8')
    print('Official data downloaded and verified.', flush=True)

if __name__ == '__main__':
    main()
