import argparse
import platform
import sys
import time
import requests
import torch
from .common import path, sha256, write_json

MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
REVISION = '233902d25c440f23af6f7d6e94d2946bac0bee0a'
FILES = ['config.json', 'model.safetensors', 'special_tokens_map.json',
         'tokenizer.json', 'tokenizer_config.json', 'vocab.txt', 'README.md']

def download_model():
    target = path('models/minilm-base'); target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        destination = target / name
        if not destination.exists():
            url = f'https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}'
            print(f'Downloading model file {name}', flush=True)
            part = destination.with_suffix(destination.suffix + '.part')
            with requests.get(url, stream=True, timeout=(30,120)) as response:
                response.raise_for_status()
                with part.open('wb') as f:
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
            part.replace(destination)
        hashes[name] = sha256(destination)
    write_json(target / 'download_manifest.json', {'model': MODEL, 'revision': REVISION, 'sha256': hashes})

def inspect():
    import transformers, pandas, pyarrow, numpy
    report = {'python': sys.version, 'platform': platform.platform(), 'executable': sys.executable,
              'torch': torch.__version__, 'transformers': transformers.__version__,
              'pandas': pandas.__version__, 'pyarrow': pyarrow.__version__, 'numpy': numpy.__version__,
              'cuda_available': torch.cuda.is_available(), 'gpu': None}
    if torch.cuda.is_available():
        report['gpu'] = {'name': torch.cuda.get_device_name(),
                         'total_mb': torch.cuda.get_device_properties(0).total_memory / 2**20,
                         'bf16_supported': torch.cuda.is_bf16_supported()}
        a = torch.randn(256,256,device='cuda')
        assert torch.isfinite(a @ a).all()
        torch.cuda.synchronize()
        report['gpu']['matrix_multiply_passed'] = True
    write_json('reports/environment.json', report)
    print(report, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--download-model', action='store_true')
    args = ap.parse_args()
    inspect()
    if args.download_model:
        download_model()
