"""Build one self-contained Linux upload archive and verify its internal hashes."""
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from esci import ROOT

def main():
    folder=ROOT.parent/'ESCI-upload'/'es-evidence'
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/'es-evidence.zip'
    tmp=dest.with_suffix('.partial')
    files=['docs/ES_EVIDENCE.md','requirements-cloud-gte.txt','esci/__init__.py','esci/common.py',
           'esci/model.py','esci/evidence_rank.py','scripts/run_evidence.sh',
           'scripts/historical_scorecard.py','scripts/compare_es_evidence.py',
           'scripts/prepare_es_evidence.py','scripts/es_applicability.py','scripts/prepare_es_tokens.py',
           'results/reports/es_evidence_replay.json','results/reports/es_round1_positions.json',
           'results/reports/es_round1_sampling.json']
    inputs=['train_meta.parquet','train_tokens.npy','valid_meta.parquet','valid_tokens.npy',
            'pairs.parquet','cf_tokens.npy','counterfactuals.parquet','train_active.npy','valid_active.npy','manifest.json']
    files += ['data/es_evidence/'+name for name in inputs]
    files += ['models/trained/listwise/gte_ce/'+name for name in ['model.safetensors','config.json',
              'tokenizer.json','tokenizer_config.json','special_tokens_map.json']]
    prefix='es-evidence/'
    hashes={}
    with ZipFile(tmp,'w',ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for name in sorted(files):
            source=ROOT/name
            with source.open('rb') as f:
                hashes[name]=hashlib.file_digest(f,'sha256').hexdigest()
            z.write(source,prefix+name,compress_type=ZIP_STORED if name.endswith('.safetensors') else ZIP_DEFLATED)
        z.writestr(prefix+'scripts/__init__.py',b'')
        hashes['scripts/__init__.py']=hashlib.sha256(b'').hexdigest()
        z.writestr(prefix+'SHA256SUMS',''.join(f'{digest}  {name}\n' for name,digest in sorted(hashes.items())))
    with ZipFile(tmp) as z:
        for name,digest in hashes.items():
            with z.open(prefix+name) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                    raise IOError(name)
    tmp.replace(dest)
    print(dest,dest.stat().st_size,len(hashes),flush=True)

if __name__=='__main__':
    main()
