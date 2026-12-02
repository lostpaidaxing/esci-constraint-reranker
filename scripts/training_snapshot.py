"""Read-only compact progress snapshot; does not start or stop jobs."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from esci.common import log_directory, path

run=path(sys.argv[1] if len(sys.argv)>1 else 'runs/e0_3060_seed42_v2')
completion=run/'completion.json'
if completion.exists():
    print(json.dumps({'status':'completed',**json.loads(completion.read_text())}))
else:
    logfile=log_directory(run)/'train_log.jsonl'
    if not logfile.exists():
        print(json.dumps({'status':'not_yet_logging','run':str(run)}))
    else:
        records=[json.loads(x) for x in logfile.read_text().splitlines() if x.strip()]
        print(json.dumps({'status':'progress_snapshot_not_process_liveness','last':records[-1],
                          'latest_validation':sorted(p.name for p in run.glob('validation_step_*.json'))}))
