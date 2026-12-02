"""ESCI experiment code. Keep all controllable caches inside the project."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for key, relative in {
    'HF_HOME': '.cache/huggingface', 'HF_HUB_CACHE': '.cache/huggingface/hub',
    'HF_DATASETS_CACHE': '.cache/huggingface/datasets', 'TORCH_HOME': '.cache/torch',
    'XDG_CACHE_HOME': '.cache', 'PIP_CACHE_DIR': '.cache/pip',
    'TMP': 'tmp', 'TEMP': 'tmp', 'TMPDIR': 'tmp',
    'MPLCONFIGDIR': '.cache/matplotlib', 'TRITON_CACHE_DIR': '.cache/triton',
    'CUDA_CACHE_PATH': '.cache/cuda',
}.items():
    # Deliberately override external defaults to honor project-local storage.
    location = ROOT / relative
    location.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(location)
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
