"""data27.py — rebuild the v17 training packs from the v16 candidate pipeline.

Run with:
    python data27.py

Outputs:
    bags17.npz
    roles16.npz
    ru19.npz

Uses preprocess18.combine() as the authoritative candidate source, including
its existing selection.load dependencies. No additional prediction files,
previous training packs, or research utilities are loaded here.

Only training targets are used. Held-out rows are passed to feature
extraction without labels.

The reference array dtypes, column order, candidate order, clipping rules,
and NPZ member order are preserved. Bitwise equality requires verification
against the reference hashes in the target environment.
"""

from collections import defaultdict
from pathlib import Path
import hashlib

import numpy as np
from tokenizers import Tokenizer

from pipeline import datasets, splits
from solve import pattern
from solve_v7 import unlabeled
from preprocess18 import combine, exact, LABELS
from adv12 import evidence
from sense16 import signals16, _KEYS


ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def group(full, idx):
    """Preserve first-occurrence chat order and candidate order."""
    by = defaultdict(list)
    for i, k in enumerate(full[0][idx]):
        by[k].append(i)
    return {k: np.array(ix) for k, ix in by.items()}


def check_candidates(tr, full, idx, seq, cats, folds, y):
    n = len(idx)

    assert n > 0
    assert len(seq) == len(cats) == len(folds) == len(y) == n
    assert idx.dtype == np.int64
    assert folds.dtype == np.int8
    assert y.dtype == np.int8
    assert len(full[0]) == len(full[1])
    assert idx[0] >= 0 and idx[-1] < len(full[0])
    assert np.all(idx[1:] > idx[:-1])
    assert np.all((folds >= 0) & (folds <= 5))
    assert np.array_equal(folds == 5, y < 0)
    assert np.all(y[folds == 5] == -1)
    assert np.all(np.isin(cats, list(LABELS)))

    # Recheck labels exclusively against training rows.
    expected = np.fromiter(
        (
            int(tr[k]["target"] == s) if k in tr else -1
            for k, s in zip(full[0][idx], full[1][idx])
        ),
        dtype=np.int8,
        count=n,
    )
    assert np.array_equal(y, expected)


def collect_locations_and_roles(tr, held, full, idx, folds):
    """Recover exact candidate offsets and Services role indicators."""
    at = {i: j for j, i in enumerate(idx)}

    by = defaultdict(list)
    for i, k in enumerate(full[0]):
        by[k].append(i)

    loc = {}
    flags = np.zeros((len(idx), len(_KEYS)), np.int8)
    seen = np.zeros(len(idx), dtype=bool)

    # Each OOF pattern is constructed from its training partition.
    # The final pattern is constructed from all training rows.
    for f, (aa, bb) in enumerate([*splits(tr), (tr, held)]):
        rx = pattern(aa)

        for k, r, ms, ids, hits in exact(bb, rx, by, full):
            is_services = r["vertical"] == "Services"

            for i, hit in zip(ids, hits):
                j, a, b, raw = hit

                assert i not in loc
                loc[i] = hit[:3]

                if i not in at:
                    continue

                row = at[i]
                assert not seen[row]
                assert folds[row] == f
                seen[row] = True

                if is_services:
                    d = signals16(ms, j, a, b)
                    flags[row] = [bool(d[t]) for t in _KEYS]

    assert len(loc) == len(full[0])
    assert seen.all()

    return loc, flags


def roles_pack(idx, flags):
    """Reproduce roles16.npz without evaluation reports."""
    assert flags.shape == (len(idx), len(_KEYS))
    assert flags.dtype == np.int8
    assert np.all((flags == 0) | (flags == 1))

    path = ROOT / "roles16.npz"

    np.savez_compressed(
        path,
        idx=idx,
        names=_KEYS,
        flags=flags,
    )

    print(
        path.name,
        "shape", flags.shape,
        "active", int(flags.sum()),
        "sha256", digest(path),
        flush=True,
    )


def bags_pack(tr, rows, full, idx, folds, y, loc):
    """Reproduce bags17.npz directly from adv12.evidence."""
    names, x = evidence(rows, full, idx, loc)

    assert x.ndim == 2
    assert x.shape == (len(idx), len(names))
    assert np.isfinite(x).all()

    chats = group(full, idx)

    bag = np.empty(len(y), np.int32)
    literal = np.empty_like(bag)
    covered = np.ones(len(y), bool)

    for i, (k, j) in enumerate(chats.items()):
        raw = full[1][idx[j]]

        # np.unique assigns literal IDs in sorted substring order.
        unique, ids = np.unique(raw, return_inverse=True)

        bag[j] = i
        literal[j] = np.asarray(ids).ravel()

        if k in tr:
            covered[j] = (
                tr[k]["target"] == "NONE"
                or np.any(y[j] == 1)
            )

    # Keep the original evidence column order and NumPy memory layout.
    mask = np.array([
        not c.startswith("p_")
        and c not in ("amount_log", "bid_consensus")
        for c in names
    ])

    feats = np.clip(x[:, mask], -1., 1.).astype("f")

    assert feats.shape == (len(idx), int(mask.sum()))
    assert np.isfinite(feats).all()
    assert np.all(covered[folds == 5])

    path = ROOT / "bags17.npz"

    np.savez_compressed(
        path,
        bag=bag,
        literal=literal,
        covered=covered,
        feats=feats,
    )

    print(
        path.name,
        "chats", len(chats),
        "max_bag", max(map(len, chats.values())),
        "feats", feats.shape,
        "uncovered", int((~covered).sum()),
        "folds", np.unique(folds, return_counts=True),
        "sha256", digest(path),
        flush=True,
    )


def ru19_pack(seq, cats, folds, y):
    """Reproduce pack19's anchor-centered ru19 tokenization."""
    tok = Tokenizer.from_file(str(ROOT / "ru19" / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    chunks = tok.encode_batch(list(seq))

    ids = []
    lens = []
    pos = []

    for s, r in zip(seq, chunks):
        start = s.find(">>> ")
        assert start >= 0

        anchor = r.char_to_token(start + 4)
        assert anchor is not None

        a = max(1, min(len(r.ids) - 191, anchor - 92))

        clip = (
            [0]
            + r.ids[a:a + 190]
            + ([2] if a + 190 < len(r.ids) else [])
        )

        assert (
            1 not in clip
            and r.ids[0] == 0
            and r.ids[-1] == 2
            and clip[0] == 0
            and clip[-1] == 2
            and 0 < anchor - a + 1 < len(clip) - 1
        )

        pos.append(anchor - a + 1)
        ids.extend(clip)
        lens.append(len(clip))

    assert len(lens) == len(seq)
    assert len(ids) == sum(lens)
    assert max(lens) <= 192

    # Category order from the supplied preprocess18 reference.
    category_names = list(LABELS)
    assert category_names == [
        "Services",
        "Goods",
        "Realty",
        "Transport",
    ]

    path = ROOT / "ru19.npz"

    np.savez_compressed(
        path,
        tokens=np.array(ids, np.int32),
        lens=np.array(lens, np.int32),
        pos=np.array(pos, np.int32),
        folds=folds,
        y=y,
        cats=np.array(
            [category_names.index(c) for c in cats],
            np.int8,
        ),
    )

    print(
        path.name,
        "max_token", max(ids),
        "rows", len(lens),
        "tokens", len(ids),
        "min_len", min(lens),
        "max_len", max(lens),
        "len192", sum(length == 192 for length in lens),
        "sha256", digest(path),
        flush=True,
    )


def run():
    print("Collecting candidates with preprocess18.combine()", flush=True)

    idx, txt, seq, cats, folds, y, full = combine()
    del txt

    tr, va, te = datasets()

    check_candidates(tr, full, idx, seq, cats, folds, y)

    print(
        "Candidates", len(idx),
        "full", len(full[0]),
        "training", int((folds < 5).sum()),
        "held", int((folds == 5).sum()),
        flush=True,
    )

    # Match facts12's row construction and remove targets before evidence.
    rows = unlabeled({**tr, **va, **te})
    held = unlabeled({**va, **te})

    del va, te

    print("Collecting exact offsets and role signals", flush=True)

    loc, flags = collect_locations_and_roles(
        tr, held, full, idx, folds
    )

    del held

    roles_pack(idx, flags)
    del flags

    print("Building bag features", flush=True)

    bags_pack(tr, rows, full, idx, folds, y, loc)

    del loc, rows, full, tr

    print("Tokenizing ru19", flush=True)

    ru19_pack(seq, cats, folds, y)

    print("data27 complete", flush=True)


if __name__ == "__main__":
    run()
