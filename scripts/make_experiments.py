"""Generate explicit next-stage configurations. Does not run training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import copy
import yaml
from esci.common import path

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='configs/baseline_3060.yaml')
args = ap.parse_args()
base = yaml.safe_load(path(args.base).read_text(encoding='utf-8'))
out = path('configs/generated'); out.mkdir(parents=True, exist_ok=True)
for fold in [0,1]:
    c = copy.deepcopy(base)
    c.update(exclude_fold=fold, output_dir=f'runs/oof_exclude_{fold}_seed42')
    (out / f'oof_{fold}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8')
for name in ['e1_hard','e2_attributes','e3_random_attributes']:
    c = copy.deepcopy(base)
    c['output_dir'] = f'runs/{name}_seed42'
    if name == 'e1_hard':
        c['hard_pairs'] = 'data/teacher/hard/hard_pairs.parquet'
        c['hard_fraction'] = .5
    else:
        # Use E0's ranking sampler to isolate attribute supervision in E2/E3.
        directory = 'random' if name.startswith('e3') else 'hard'
        c['annotations'] = f'data/teacher/{directory}/approved_annotations.json'
        c['attribute_weight'] = .2
    (out / f'{name}.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8')
print(f'Wrote configurations to {out}. Attribute runs require reviewed annotations.')
