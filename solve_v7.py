"""Run from a separate directory containing the v7 source distribution."""
import argparse
from pathlib import Path
import subprocess
import sys
import hashlib
import json
from itertools import zip_longest
import numpy as np

from pipeline import datasets, splits
from solve import DATA, pattern, examples, save
from selection import load
from config import MODELS, WEIGHTS
from guard import verify, check_rows
from blend import predict
from evaluate import report
import combined

NAMES = ["lr42","cat42","expert42"]
MANIFEST = DATA / "experiments" / "v7_probabilities.json"


def fingerprint():
    source = Path(__file__).resolve().parent
    files = [source / name for name in ("config.py", "rank_safe.py", "segments.py", "combined.py", "solve_v7.py")]
    files.append(DATA / "experiments" / "final_manifest.json")
    files.extend(DATA / "experiments" / f"{i}_{name}.npz"
                 for i in range(5) for name in NAMES + ["nn42"])
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def unlabeled(rows):
    return {k: {"vertical": r["vertical"], "payload": r["payload"]} for k,r in rows.items()}


def subset(data, rows):
    keep = np.isin(data[0], list(rows))
    return tuple(x[keep] for x in data)


def validate(rows, rx, data):
    keys, tokens, values, probability = data
    if probability.shape != (len(keys),4) or not np.isfinite(probability).all():
        raise ValueError("Invalid candidate probabilities")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probability outside [0,1]")
    stored = zip(keys, tokens, values, strict=True)
    source = (candidate[:3] for candidate in examples(rows, rx))
    if any(x != y for x,y in zip_longest(stored,source)):
        raise ValueError("Candidate order, value or spelling changed")


def train_base():
    work = Path(__file__).resolve().parent
    for args in [
        ["solve.py", "--mode", "train"],
        ["prepare_model.py"],
        ["pipeline.py", "--models", "lr", "cat", "expert", "nn",
         "--epochs", "2", "--seed", "42"]
    ]:
        subprocess.run([sys.executable, "-B", *args], cwd=work, check=True)


def main():
    parser = argparse.ArgumentParser(description="Exact buyer prices, v7")
    parser.add_argument("--reuse", action="store_true", help="Use existing compatible probability caches")
    args = parser.parse_args()
    if not args.reuse:
        train_base()
    verify(MODELS)
    state = fingerprint()
    if args.reuse:
        if not MANIFEST.exists() or json.loads(MANIFEST.read_text(encoding="utf-8")) != state:
            raise ValueError("Missing or stale v7 probability manifest. Run without --reuse.")
    else:
        MANIFEST.write_text(json.dumps(state, sort_keys=True, indent=2), encoding="utf-8")
    train, val, test = datasets()
    blocks=[]
    for i, (tr, held) in enumerate(splits(train)):
        block = load([i], NAMES+["nn42:2"])
        validate(held,pattern(tr),block)
        blocks.append(block)
    oof=tuple(np.concatenate(x) for x in zip(*blocks))
    baseline=predict(unlabeled(train),oof,WEIGHTS)
    model=combined.fit(train,oof,baseline)
    if model[0] is None or not np.isfinite(model[0]).all() or not model[1]['groups']:
        raise ValueError("No ranking or boundary model")
    final=load(["final"],NAMES+["large42:2"])
    validate({**val,**test},pattern(train),final)
    pending={}
    for filename, rows in (("validation.csv",val),("answer.csv",test)):
        clean=unlabeled(rows)
        data=subset(final,clean)
        base=predict(clean,data,WEIGHTS)
        pred=check_rows(clean,combined.apply(model,clean,data,base))
        if any((pred[k]=="NONE") != (base[k]=="NONE") for k in pred):
            raise ValueError("Reranking changed the number of offers")
        pending[filename]=pred
        print(filename,len(pred),'changed',sum(base[k]!=pred[k] for k in pred))
        if rows is val:
            report(val,pred)
    for filename, pred in pending.items():
        save(filename,{k:{"target_price":s} for k,s in pred.items()})
        print(filename,hashlib.sha256((DATA / filename).read_bytes()).hexdigest())


if __name__=="__main__":
    main()
