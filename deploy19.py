# deploy17.py
"""Offline v17 inference. Run after run16.py and all six local fits.

python deploy17.py
python deploy17.py --models /path/to/model_outputs

Only the six prediction archives may come from --models.
Original v16 CSVs are preserved in ROOT/v16-inputs.
Prepared from supplied excerpts. Not executed.
"""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from preprocess18 import ROOT, combine, datasets, unlabeled, LABELS
from blend import predict
from config import WEIGHTS, THRESHOLDS
from guard import check_rows
from score import read_csv
from selection import metric
from solve import save
from service22 import policies, _KEYS


MODELS = (
    ("joint17",     "chron15", True),
    ("focus15",     "chron15", False),
    ("ru19result",  "ru19",    False),
    ("xlm19result", "chron15", False),
    ("joint20",     "order20", True),
    ("control21",   "ru19",    True),
)

POLICY = "svc22_vote"
NONE = "NONE"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def string(value):
    return value.decode("utf8") if isinstance(value, bytes) else str(value)


def digest(*paths):
    h = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
    return h.hexdigest()


def encoders(folder, idx, cats, folds, y):
    n = len(idx)
    codes = np.array([list(LABELS).index(c) for c in cats], np.int8)
    hashes = {}
    columns = []

    for name, pack, joint in MODELS:
        source = ROOT / (pack + ".npz")
        key = (pack, joint)

        if key not in hashes:
            with np.load(source, allow_pickle=False) as z:
                for field, expected in (
                    ("idx", idx), ("folds", folds),
                    ("cats", codes), ("y", y),
                ):
                    if field in z:
                        require(
                            np.array_equal(z[field], expected),
                            f"{pack} {field} alignment mismatch",
                        )
                if "lens" in z:
                    require(z["lens"].shape == (n,), pack + " length mismatch")

            paths = [source]
            if joint:
                paths.append(ROOT / "bags17.npz")
            hashes[key] = digest(*paths)

        with np.load(folder / (name + ".npz"), allow_pickle=False) as z:
            require(
                string(z["digest"].item()) == hashes[key],
                name + " digest mismatch",
            )
            p = z["p"]
            if "idx" in z:
                require(np.array_equal(z["idx"], idx), name + " idx mismatch")

        # Archive convention from solve_v16 is (epochs, candidates).
        require(
            p.ndim == 2 and p.shape[0] >= 2 and p.shape[1] == n,
            f"{name} unexpected probability shape {p.shape}",
        )
        require(
            np.isfinite(p).all() and np.all((p >= 0) & (p <= 1)),
            name + " invalid probabilities",
        )
        columns.append(p[1].astype(np.float64))
        print("Verified", name, p.shape, flush=True)

    enc = np.column_stack(columns)
    require(enc.shape == (n, 6), "Encoder alignment mismatch")
    return enc


def load_flags(idx):
    with np.load(ROOT / "roles16.npz", allow_pickle=False) as z:
        require(np.array_equal(z["idx"], idx), "roles16 idx mismatch")
        flags = z["flags"]
        names = [string(s) for s in z["names"].tolist()]

    require(
        flags.ndim == 2 and flags.shape[0] == len(idx)
        and flags.shape[1] in (30, 31),
        "Invalid roles16 shape",
    )
    require(
        len(set(names)) == len(names) <= flags.shape[1]
        and set(_KEYS).issubset(names),
        "Invalid roles16 names",
    )
    flags = flags[:, [names.index(k) for k in _KEYS]]
    require(np.isfinite(flags).all(), "Nonfinite role flags")
    return flags


def censored_labels(tr, full, idx, folds, y):
    keys = full[0][idx]
    positives = set(keys[y == 1])
    mask = y.copy()

    # An uncovered positive chat cannot train as a NONE example.
    for i, k in enumerate(keys):
        if folds[i] < 5 and tr[k]["target"] != NONE and k not in positives:
            mask[i] = -1

    with np.load(ROOT / "bags17.npz", allow_pickle=False) as z:
        covered = z["covered"].astype(bool)
        if "idx" in z:
            require(np.array_equal(z["idx"], idx), "bags17 idx mismatch")

    require(covered.shape == y.shape, "bags17 coverage shape mismatch")
    require(
        np.array_equal(mask == -1, (folds == 5) | ~covered),
        "bags17 censor coverage mismatch",
    )
    require(np.all(mask[folds == 5] == -1), "Held-out labels exposed")
    return mask


def read_predictions(path, group):
    rows = read_csv(path, ["chat_id", "target_price"])
    require(set(rows) == set(group), path.name + " key mismatch")
    return check_rows(
        unlabeled(group),
        {k: r["target_price"] for k, r in rows.items()},
    )


def apply(models=ROOT, output=ROOT.parent):
    models, output = Path(models), Path(output)
    tr, va, te = datasets()
    rows = {**tr, **va, **te}
    files = (("validation.csv", va), ("answer.csv", te))

    require(len(rows) == len(tr) + len(va) + len(te), "Overlapping splits")
    require(
        all(r["vertical"] in LABELS for r in rows.values()),
        "Unknown vertical",
    )

    idx, txt, seq, cats, folds, y, full = combine()
    del txt, seq
    n = len(idx)

    require(n > 0 and idx.shape == (n,), "Invalid candidate index")
    require(
        np.all(np.diff(idx) > 0)
        and idx[0] >= 0 and idx[-1] < len(full[0]),
        "Candidate index out of order or range",
    )
    require(
        all(a.shape == (n,) for a in (cats, folds, y))
        and np.isin(folds, range(6)).all()
        and np.isin(y, (-1, 0, 1)).all()
        and np.array_equal(folds == 5, y == -1),
        "Invalid candidate metadata or labels",
    )

    keys, raw = full[0][idx], full[1][idx]
    assigned = {}
    candidates = {}

    for k, word, cat, f in zip(keys, raw, cats, folds):
        require(k in rows and rows[k]["vertical"] == cat, "Category mismatch")
        require((k in tr) == (f < 5), "Candidate split mismatch")
        require(assigned.setdefault(k, f) == f, "Chat spans multiple folds")
        if cat == "Services":
            candidates.setdefault(k, set()).add(str(word))

    print("Candidates", n, "folds", np.bincount(folds, minlength=6), flush=True)

    # v5 supplies the Services OOF baseline. Held-out predictions come
    # directly from run16.py, including all three unchanged verticals.
    v5 = predict(unlabeled(rows), full, WEIGHTS, THRESHOLDS)
    require(set(v5) == set(rows), "v5 prediction key mismatch")
    base = dict(v5)
    originals = {}

    for name, group in files:
        path = ROOT.parent / name
        original = read_predictions(path, group)
        require(
            all(original[k] == v5[k] for k, r in group.items()
                if r["vertical"] == "Services"),
            name + " does not contain the expected v16 Services baseline",
        )
        originals[name] = path.read_bytes()
        base.update(original)

    enc = encoders(models, idx, cats, folds, y)
    flags = load_flags(idx)
    mask = censored_labels(tr, full, idx, folds, y)

    print("Running", POLICY, flush=True)
    pred = policies(
        base.copy(), full, idx, cats, folds, mask, enc, flags,
    )[POLICY]
    from refine18 import refine18
    pred=refine18(tr,va,te,base,pred,full,idx,cats,folds,mask,enc,flags,models)

    require(set(pred) == set(rows), "Policy prediction key mismatch")

    for k, new in pred.items():
        if new == base[k]:
            continue
        require(rows[k]["vertical"] == "Services", "Non-Services edit")
        require(
            isinstance(new, str)
            and (new == NONE or new in candidates.get(k, ())),
            "Unsupported Services literal",
        )

    held = {**va, **te}
    out = check_rows(unlabeled(held), {k: pred[k] for k in held})
    require(
        all(out[k] == base[k] for k, r in held.items()
            if r["vertical"] != "Services"),
        "Non-Services preservation failed",
    )

    from meta36 import decide
    from service22 import _families
    family = _families(full[3][idx].astype(np.float64), enc.astype(np.float64))
    final, _ = decide(rows, pred, family, keys, raw, folds, v5)
    require(all(final[k]==pred[k] for k,r in rows.items() if r['vertical']=='Services'), 'Unexpected Services edit')
    require(all(old==final[k] or old==NONE or final[k]==NONE for k,old in pred.items()), 'Unexpected replacement')
    out = check_rows(unlabeled(held), {k:final[k] for k in held})
    for name, group in files:
        edits = [(base[k], out[k]) for k in group if base[k] != out[k]]
        add = sum(a == NONE for a, b in edits)
        drop = sum(b == NONE for a, b in edits)
        print(name, "edits", len(edits), "add", add, "drop", drop,
              "swap", len(edits) - add - drop, flush=True)

    print("Validation v16", metric(va, base), flush=True)
    print("Validation v19", metric(va, out), flush=True)

    backup = ROOT / "v16-inputs"
    backup.mkdir(exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    for name, data in originals.items():
        path = backup / name
        if path.exists():
            require(path.read_bytes() == data, "Conflicting v16 backup " + name)
        else:
            path.write_bytes(data)
        require(path.read_bytes() == data, "Backup verification failed")

    # Verify both serialized outputs before replacing either destination.
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        for name, group in files:
            expected = {k: out[k] for k in group}
            save(stage / name, {
                k: {"target_price": value} for k, value in expected.items()
            })
            require(
                read_predictions(stage / name, group) == expected,
                name + " serialization mismatch",
            )

        for name, group in files:
            (stage / name).replace(output / name)
            require(
                read_predictions(output / name, group) == {k: out[k] for k in group},
                name + " final verification failed",
            )
            print("Saved", output / name, digest(output / name), flush=True)

    print("v19 complete. No submission made.", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    apply(args.models, args.output)
