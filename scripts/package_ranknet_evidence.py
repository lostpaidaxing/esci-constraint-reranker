"""Create the upload delta and verify every archived payload against its source."""
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from esci import ROOT


def main():
    output=ROOT.parent/'ESCI-upload'/'es-evidence'
    output.mkdir(parents=True,exist_ok=True)
    target=output/'ranknet50-evidence.zip'
    temp=target.with_suffix('.partial')
    files=['docs/RANKNET50_EVIDENCE.md','requirements-cloud-gte.txt',
           'esci/__init__.py','esci/common.py','esci/model.py','esci/evidence_rank.py','esci/ranknet_evidence.py',
           'esci/ranknet_audit.py','scripts/historical_scorecard.py','scripts/compare_es_evidence.py',
           'scripts/ranknet_recovery.py','scripts/es_applicability.py','scripts/prepare_es_evidence.py',
           'scripts/prepare_ranknet_evidence.py','scripts/prepare_ordinary_control.py','scripts/run_ranknet_evidence.sh','scripts/benchmark_ranknet_evidence.py',
           'scripts/report_ranknet_evidence.py','scripts/ranknet_historical_errors.py','results/reports/ranknet50_historical_pair_audit.json']
    files+=[f'data/ranknet_evidence/{name}' for name in ['train_meta.parquet','valid_meta.parquet','plan.parquet',
            'ordinary_tokens.npz','ordinary_plan.parquet','ordinary_pool_seen.npy','pool.parquet','pairs.parquet','pair_active.npy','train_tokens.npy','latency_requests.parquet','manifest.json']]
    files+=[f'data/es_evidence/{name}' for name in ['counterfactuals.parquet','cf_tokens.npy','valid_tokens.npy','valid_active.npy']]
    prefix='ranknet50-evidence/'
    sums={}
    with ZipFile(temp,'w',ZIP_DEFLATED,compresslevel=3) as z:
        for name in files:
            with (ROOT/name).open('rb') as f:
                sums[name]=hashlib.file_digest(f,'sha256').hexdigest()
            z.write(ROOT/name,prefix+name)
        z.writestr(prefix+'scripts/__init__.py',b'')
        sums['scripts/__init__.py']=hashlib.sha256(b'').hexdigest()
        z.writestr(prefix+'SHA256SUMS',''.join(f'{digest}  {name}\n' for name,digest in sorted(sums.items())))
    with ZipFile(temp) as z:
        for name,digest in sums.items():
            with z.open(prefix+name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                    raise IOError(name)
    temp.replace(target)
    print(target,target.stat().st_size,flush=True)

if __name__=='__main__':
    main()
