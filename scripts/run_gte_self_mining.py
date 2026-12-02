"""Two-fold GTE mining followed by matched 10% and 50% RankNet experiments."""
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from esci.common import path, read_json, sha256

ROOT = path('runs/v2_gte_self')
POOL = 'runs/v2_gte_self/pool'
BASE = yaml.safe_load(path('configs/v2_gte_ordinary_3060.yaml').read_text(encoding='utf-8'))


def launch(*args):
    print('Running', *args, flush=True)
    subprocess.run([sys.executable, '-u', *map(str,args)], cwd=path('.'), check=True)


def train(name, **options):
    output = ROOT/name
    config = dict(BASE, output_dir=f'runs/v2_gte_self/{name}', **options)
    if (output/'config.json').exists() and read_json(output/'config.json') != config:
        raise ValueError(f'Existing configuration differs in {output}')
    cfg = ROOT/f'{name}.yaml'
    cfg.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
    if not (output/'completion.json').exists():
        launch('-m','esci.train','--config',cfg)
    return output


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = []
    for fold in (0,1):
        output = train(f'exclude_{fold}', exclude_fold=fold)
        scores = ROOT/f'fold_{fold}_predictions.parquet'
        if not scores.with_name(scores.stem + '_per_query.parquet').exists():
            launch('-m','esci.score','--split','train','--fold',fold,'--model',output/'best',
                   '--precision',BASE['precision'],'--batch-size',BASE['eval_batch_size'],'--output',scores)
        sources.append(scores)
    manifest = path(POOL)/'manifest.json'
    if not manifest.exists():
        launch('-m','esci.mine','--predictions',*sources,'--output',POOL,'--budget','0')
    recorded = read_json(manifest)['predictions']
    by_name = {Path(name.replace('\\', '/')).name: digest for name, digest in recorded.items()}
    if len(recorded) != len(sources) or by_name != {p.name: sha256(p) for p in sources}:
        raise ValueError('Mining manifest does not match GTE fold predictions')
    for fraction in (.10,.50):
        train(f'hard{round(fraction*100)}',hard_pairs=POOL+'/hard_pairs.parquet',hard_fraction=fraction)
    launch('scripts/report_gte_self_mining.py')


if __name__ == '__main__':
    main()
