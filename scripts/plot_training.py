import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import argparse
import json
import pandas as pd
from esci.common import log_directory, path, read_json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap=argparse.ArgumentParser()
ap.add_argument('--run',default='runs/e0_3060_seed42_v2')
args=ap.parse_args()
run=path(args.run)
logs=pd.read_json(log_directory(run)/'train_log.jsonl',lines=True)
valid=[]
for file in run.glob('validation_step_*.json'):
    step=int(file.stem.split('_')[-1])
    valid.append((step,read_json(file)['ndcg@10']))
valid.sort()
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
axes[0].plot(logs.step,logs.rank_loss.ewm(span=50).mean(),color='#1766a6')
axes[0].set(xlabel='Optimizer update',ylabel='RankNet loss',title='Last-microbatch loss, EWMA span=50')
if valid:
    axes[1].plot([x[0] for x in valid],[x[1] for x in valid],marker='o',label='E0 validation')
axes[1].axhline(read_json('runs/b1_pretrained/valid_predictions.json')['ndcg@10'],color='#d47719',linestyle='--',label='B1 pretrained')
axes[1].set(xlabel='Optimizer update',ylabel='NDCG@10',title='Full fixed validation partition')
axes[1].legend()
for ax in axes:
    ax.grid(alpha=.2)
fig.savefig(path('reports/e0_training_curve.png'),dpi=160)
plt.close(fig)
print('Wrote reports/e0_training_curve.png')
