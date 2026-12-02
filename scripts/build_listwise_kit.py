"""Build an incremental server kit after verifying both OOF training partitions."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esci.common import sha256


def read(p):
    return json.loads(p.read_bytes())


def main():
    runs = ROOT / "results/runs"
    data = ROOT / "data/processed"
    train = pd.read_parquet(data / "train.parquet", columns=["example_id", "query_id", "fold"])
    valid = pd.read_parquet(data / "valid.parquet", columns=["example_id", "query_id"])
    assert set(train.query_id).isdisjoint(valid.query_id)
    digest = sha256(data / "train.parquet")
    oof = train[["example_id", "fold"]].copy()
    controls = valid[["example_id"]].copy()
    sources = []
    for student in ("minilm", "gte"):
        blocks = []
        for fold in (0, 1):
            if student == "minilm":
                run = runs / f"oof_exclude_{fold}_seed42"
                scores = runs / f"oof_{fold}_predictions.parquet"
            else:
                run = runs / f"v2_gte_self/exclude_{fold}"
                scores = runs / f"v2_gte_self/fold_{fold}_predictions.parquet"
            provenance, scoring = read(run / "provenance.json"), read(scores.with_suffix(".json"))
            held = train[train.fold == fold]
            assert provenance["train_sha256"] == scoring["data_sha256"] == digest
            assert provenance["exclude_fold"] == scoring["fold"] == fold and scoring["split"] == "train"
            assert scoring["model"].replace("\\", "/").endswith(run.name + "/best")
            assert set(provenance["training_query_ids"]) == set(train.loc[train.fold != fold, "query_id"])
            assert set(provenance["training_query_ids"]).isdisjoint(held.query_id)
            block = pd.read_parquet(scores)
            assert set(block.example_id) == set(held.example_id) and block.example_id.is_unique
            assert np.isfinite(block.score).all()
            blocks.append(block)
            sources.append(dict(student=student, fold=fold, rows=len(block), queries=held.query_id.nunique(),
                                scores_sha256=sha256(scores), provenance_sha256=sha256(run / "provenance.json")))
        oof = oof.merge(pd.concat(blocks).rename(columns={"score":student}), on="example_id", validate="one_to_one")
        pred = (runs / "e0_3060_seed42_v2/valid_predictions.parquet" if student == "minilm" else
                runs / "cloud_a100/gte_control/tuned/predictions.parquet")
        table = pd.read_parquet(pred, columns=["example_id", "score"])
        assert set(table.example_id) == set(valid.example_id) and np.isfinite(table.score).all()
        controls = controls.merge(table.rename(columns={"score":student}), on="example_id", validate="one_to_one")
    assert len(oof) == len(train) and len(controls) == len(valid)
    out = ROOT.parent / "ESCI-upload/listwise-v1.zip"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        kit = Path(tmp) / "listwise-v1"
        (kit / "esci").mkdir(parents=True)
        for source in ["__init__", "common", "listwise", "train", "metrics", "model"]:
            shutil.copyfile(ROOT / f"esci/{source}.py", kit / f"esci/{source}.py")
        for src, name in [("scripts/cloud_listwise.sh","run.sh"),("docs/LISTWISE_OOF.md","README.md"),
                          ("requirements-cloud-gte.txt","requirements-cloud-gte.txt")]:
            (kit/name).write_bytes((ROOT/src).read_bytes().replace(b"\r\n", b"\n"))
        oof.to_parquet(kit / "oof.parquet", compression="zstd", index=False)
        controls.to_parquet(kit / "ranknet_valid.parquet", compression="zstd", index=False)
        manifest = dict(train=digest, valid=sha256(data/"valid.parquet"), rows=len(oof), queries=train.query_id.nunique(),
                        sources=sources, weights={s:sha256(ROOT/"models"/m/"model.safetensors") for s,m in
                        [("minilm","minilm-base"),("gte","gte-reranker-modernbert-base")]},
                        files={f.relative_to(kit).as_posix():sha256(f) for f in sorted(kit.rglob("*")) if f.is_file()})
        (kit/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
        stage = out.with_suffix(".partial")
        with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for f in kit.rglob("*"):
                if f.is_file(): z.write(f,f.relative_to(kit.parent))
        with zipfile.ZipFile(stage) as z:
            assert z.testzip() is None
        stage.replace(out)
    print(out, out.stat().st_size, sha256(out))


if __name__ == "__main__":
    main()
