# refine18.py
"""Offline v18 refinement of frozen control21_svc22_vote.

Integration in deploy17.py:

    from refine18 import refine18

    vote = policies(
        base.copy(), full, idx, cats, folds, mask, enc, flags,
    )[POLICY]

    pred = refine18(
        tr, va, te, base, vote, full, idx, cats, folds,
        mask, enc, flags, models,
    )

Input archives in solution/:
    presence28.npz
    ru19.npz
    order23.npz
    bags17.npz

Additional prediction archives in models/:
    presence28result.npz
    hard23.npz
    clean23.npz

No CSV writes, threshold selection or submission.
"""

import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import pipeline
import prep28

from preprocess18 import ROOT, LABELS
from service22 import _KEYS
from kernel18 import build_examples, crossfit_exact, apply_policy


NONE = "NONE"

N_TRAIN = 19861
N_SERVICES = 5502
N_CANDIDATES = 31545

HARD23_AUX_SHA256 = (
    "2912a67fb1304229d9d5f178377da7c9"
    "dc1431de43c129cad1beeb2a2fa18941"
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(*paths):
    """SHA256 of concatenated file contents, in argument order."""
    h = hashlib.sha256()

    for path in paths:
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)

    return h.hexdigest()


def _hex_digest(value, name):
    """Accept a scalar hexadecimal digest or 32 raw uint8 bytes."""
    a = np.asarray(value)

    if a.dtype == np.uint8 and a.shape == (32,):
        return a.tobytes().hex()

    _require(
        a.shape == () and a.dtype.kind in "US",
        name + " invalid digest representation",
    )

    value = a.item()

    if isinstance(value, bytes):
        value = value.decode("ascii")

    value = str(value).lower()

    _require(
        len(value) == 64
        and all(c in "0123456789abcdef" for c in value),
        name + " invalid SHA256",
    )

    return value


def _epoch2(p, n, name):
    """Archive layout is (epochs, rows). Epoch 2 is fixed."""
    p = np.asarray(p)

    _require(
        p.shape == (2, n),
        f"{name} unexpected probability shape {p.shape}",
    )
    _require(
        p.dtype.kind in "fiu"
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1)),
        name + " invalid probabilities",
    )

    return p[1].astype(np.float64, copy=True)


def _check_alignment(z, name, idx, fold):
    """Check optional candidate metadata without reordering rows."""
    if "idx" in z.files:
        _require(
            np.array_equal(z["idx"], idx),
            name + " candidate index mismatch",
        )

    for field in ("fold", "folds"):
        if field in z.files:
            _require(
                np.array_equal(z[field], fold),
                name + " fold mismatch",
            )


def _load_presence(tr, va, te, assignment, models):
    """Recover exactly the dialogue order used by prep28.run()."""
    source = ROOT / "presence28.npz"
    result = models / "presence28result.npz"

    ordered = list(prep28.ordered_rows(tr, va, te, assignment))

    keys = [item[0] for item in ordered]
    folds = np.asarray([item[2] for item in ordered], dtype=np.int8)
    labels = np.asarray([item[3] for item in ordered], dtype=np.int8)

    _require(
        len(keys) == N_SERVICES
        and len(set(keys)) == N_SERVICES,
        "Unexpected Services dialogue count or duplicate keys",
    )

    expected_keys = [
        k
        for group in (tr, va, te)
        for k, row in group.items()
        if row["vertical"] == "Services"
    ]

    _require(keys == expected_keys, "Services dialogue order mismatch")
    _require(set(folds.tolist()) == set(range(6)), "Missing presence fold")
    _require(
        np.array_equal(labels == -1, folds == 5),
        "Presence held-out labels exposed",
    )

    with np.load(result, allow_pickle=False) as z:
        digest = z["digest"]

        _require(
            digest.dtype == np.uint8 and digest.shape == (32,),
            "presence28result expected 32 raw SHA256 bytes",
        )

        expected_digest = digest.tobytes().hex()
        presence = _epoch2(z["p"], len(keys), "presence28result")

        for field in ("fold", "folds"):
            if field in z.files:
                _require(
                    np.array_equal(z[field], folds),
                    "presence28result fold mismatch",
                )

    # Includes prep28 schema, token, length and censor validation.
    arrays = prep28.verify_archive(source, expected_digest)

    _require(
        np.array_equal(arrays["folds"], folds),
        "presence28 training fold/order mismatch",
    )
    _require(
        np.array_equal(arrays["y"], labels),
        "presence28 training label/order mismatch",
    )
    _require(
        arrays["lens"].shape == (len(keys),),
        "presence28 dialogue count mismatch",
    )

    print(
        "Verified presence28result",
        "epoch", 2,
        "rows", len(keys),
        "folds", np.bincount(folds, minlength=6),
        flush=True,
    )

    return keys, folds, presence


def _load_joint(name, pack, models, idx, cats, fold, mask):
    """Load hard23 or clean23 using its original joint input digest."""
    source = ROOT / (pack + ".npz")
    bags = ROOT / "bags17.npz"
    result = models / (name + ".npz")
    n = len(idx)

    codes = np.asarray(
        [list(LABELS).index(c) for c in cats],
        dtype=np.int8,
    )

    with np.load(source, allow_pickle=False) as z:
        _check_alignment(z, pack, idx, fold)

        if "cats" in z.files:
            source_cats = z["cats"]
            _require(
                np.array_equal(source_cats, codes)
                or np.array_equal(source_cats, cats),
                pack + " category mismatch",
            )

        if "lens" in z.files:
            _require(
                z["lens"].shape == (n,),
                pack + " candidate count mismatch",
            )

        if "y" in z.files:
            y = z["y"]
            _require(
                y.shape == (n,)
                and np.isin(y, (-1, 0, 1)).all(),
                pack + " invalid labels",
            )
            _require(
                np.array_equal(y[mask >= 0], mask[mask >= 0]),
                pack + " covered training label mismatch",
            )
            _require(
                np.all(y[fold == 5] == -1),
                pack + " held-out labels exposed",
            )

    expected_digest = _digest(source, bags)

    with np.load(result, allow_pickle=False) as z:
        _check_alignment(z, name, idx, fold)

        digest = z["digest"]

        _require(
            digest.shape == () and digest.dtype.kind == "U"
            and digest.dtype.itemsize == 64 * np.dtype("U1").itemsize,
            name + " expected scalar U64 digest",
        )
        _require(
            _hex_digest(digest, name) == expected_digest,
            name + " joint input digest mismatch",
        )

        if name == "hard23":
            _require(
                "aux_digest" in z.files,
                "hard23 missing auxiliary digest",
            )
            _require(
                _hex_digest(z["aux_digest"], "hard23 auxiliary")
                == HARD23_AUX_SHA256,
                "hard23 auxiliary digest mismatch",
            )
        else:
            _require(
                "aux_digest" not in z.files,
                "clean23 unexpected auxiliary digest",
            )

        p = _epoch2(z["p"], n, name)

    print(
        "Verified", name,
        "pack", pack,
        "epoch", 2,
        "rows", n,
        flush=True,
    )

    return p


def _report_edits(name, group, vote, candidate):
    edits = [
        (vote[k], candidate[k])
        for k in group
        if vote[k] != candidate[k]
    ]

    add = sum(a == NONE for a, b in edits)
    drop = sum(b == NONE for a, b in edits)
    swap = len(edits) - add - drop

    _require(swap == 0, name + " unexpected price substitution")

    print(
        "v18 vs v17", name,
        "edits", len(edits),
        "add", add,
        "drop", drop,
        "swap", swap,
        flush=True,
    )


def refine18(
    tr, va, te, base, vote, full, idx, cats,
    fold, mask, enc, flags, models,
):
    """Apply the fixed calib29 calibration over exact v17 predictions."""
    models = Path(models)
    rows = {**tr, **va, **te}

    idx = np.asarray(idx)
    cats = np.asarray(cats)
    fold = np.asarray(fold)
    mask = np.asarray(mask)
    enc = np.asarray(enc)
    flags = np.asarray(flags)

    n = len(idx)

    _require(len(tr) == N_TRAIN, "Unexpected training size")
    _require(
        len(rows) == len(tr) + len(va) + len(te),
        "Overlapping dataset splits",
    )
    _require(
        set(rows) == set(base) == set(vote),
        "Baseline or v17 prediction key mismatch",
    )

    _require(
        n == N_CANDIDATES
        and idx.shape == (n,)
        and idx.dtype.kind in "iu"
        and np.all(idx[1:] > idx[:-1])
        and idx[0] >= 0
        and idx[-1] < len(full[0]),
        "Invalid candidate ordering or count",
    )
    _require(
        cats.shape == fold.shape == mask.shape == (n,),
        "Candidate metadata alignment mismatch",
    )
    _require(
        np.isin(fold, range(6)).all()
        and np.isin(mask, (-1, 0, 1)).all()
        and np.all(mask[fold == 5] == -1),
        "Invalid folds or censored labels",
    )
    _require(
        enc.shape == (n, 6)
        and np.isfinite(enc).all()
        and np.all((enc >= 0) & (enc <= 1)),
        "Invalid v17 encoder matrix",
    )
    _require(
        flags.shape == (n, len(_KEYS))
        and np.isfinite(flags).all(),
        "Invalid v17 role flags",
    )

    # Reproduce prep28's assignment on the entire training dataset.
    # This includes dialogues without any candidate rows.
    assignment = prep28.assign_folds(tr, pipeline.splits(tr))

    _require(
        set(assignment) == set(tr)
        and set(assignment.values()) == set(range(5)),
        "Incomplete training fold assignment",
    )

    candidate_keys = np.asarray(full[0])[idx]

    for k, category, f in zip(candidate_keys, cats, fold):
        _require(
            k in rows and rows[k]["vertical"] == category,
            "Candidate category/key mismatch",
        )
        _require(
            int(f) == (assignment[k] if k in tr else 5),
            "Candidate and prep28 training folds disagree",
        )

    # Preserve deploy17's censor contract, including uncovered positives.
    with np.load(ROOT / "bags17.npz", allow_pickle=False) as z:
        _check_alignment(z, "bags17", idx, fold)
        covered = z["covered"].astype(bool)

    _require(
        covered.shape == (n,)
        and np.array_equal(mask == -1, (fold == 5) | ~covered),
        "bags17 censor coverage mismatch",
    )

    _require(
        all(
            vote[k] == base[k]
            for k, row in rows.items()
            if row["vertical"] != "Services"
        ),
        "v17 changed a non-Services prediction",
    )

    keys, presence_folds, raw_presence = _load_presence(
        tr, va, te, assignment, models,
    )

    _require(
        set(keys) == {
            k for k, row in rows.items()
            if row["vertical"] == "Services"
        },
        "Incomplete Services presence coverage",
    )

    hard = _load_joint(
        "hard23", "ru19", models, idx, cats, fold, mask,
    )
    clean = _load_joint(
        "clean23", "order23", models, idx, cats, fold, mask,
    )

    print("Running fixed v18 exact calibration", flush=True)

    # Original calib29 kernel. Keep the v17-selected literal,
    # coherent witness, feature ordering and censoring unchanged.
    examples, x, labels, folds, coverage = build_examples(
        tr, vote, full, idx, cats, fold, mask, enc, flags,
        keys, presence_folds, raw_presence, hard, clean,
    )

    _require(
        len(examples) == len(x) == len(labels) == len(folds),
        "Calibration example alignment mismatch",
    )
    _require(
        np.all(labels[folds == 5] == -1),
        "Held-out labels entered calibration",
    )

    # Match the original fit environment and fixed hyperparameters.
    with threadpool_limits(limits=1):
        probabilities, fits = crossfit_exact(x, labels, folds)

    # base protects against indirect v16 price substitutions.
    # vote is the frozen v17 reference for every decision.
    candidate, policy_stats = apply_policy(
        rows, base, vote, examples, probabilities,
    )

    _require(
        set(candidate) == set(rows),
        "v18 prediction key mismatch",
    )

    _report_edits("train_oof", tr, vote, candidate)
    _report_edits("validation", va, vote, candidate)
    _report_edits("test", te, vote, candidate)

    print("v18 calibration complete", flush=True)

    return candidate
