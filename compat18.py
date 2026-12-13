# compat18.py
"""Standalone v17 compatibility layer for order23.py and react23.py.
Run python compat18.py first.
Unused legacy prediction return slots are None.
"""

import numpy as np

from preprocess18 import (
    ROOT, clean_messages, exact, pattern, splits, combine,
    datasets, unlabeled, load, NAMES, LABELS,
)
from data27 import group, check_candidates, collect_locations_and_roles
from sense16 import _KEYS


EXPECTED_ROWS = 31545


def data12():
    tr, va, te = datasets()
    a = load(range(5), NAMES + ["nn42:2"])
    b = load(["final"], NAMES + ["large42:2"])
    full = tuple(np.concatenate([u, v]) for u, v in zip(a, b))
    return tr, va, te, full, None, None, None


def batch():
    tr, va, te, full, base, _, _ = data12()

    with np.load(ROOT / "clean12.npz", allow_pickle=False) as z:
        idx, cats, folds, y = (
            z[k] for k in ("idx", "cats", "folds", "y")
        )

    assert len(idx) == EXPECTED_ROWS
    check_candidates(tr, full, idx, cats, cats, folds, y)

    return tr, va, te, full, base, idx, cats, folds, y


def run():
    idx, txt, seq, cats, folds, y, full = combine()
    tr, va, te = datasets()

    assert len(idx) == len(txt) == EXPECTED_ROWS
    check_candidates(tr, full, idx, seq, cats, folds, y)
    del seq

    codes = np.asarray([list(LABELS).index(c) for c in cats], np.int8)

    with np.load(ROOT / "ru19.npz", allow_pickle=False) as z:
        for name, expected in (
            ("folds", folds), ("y", y), ("cats", codes),
        ):
            assert np.array_equal(z[name], expected), name

    with np.load(ROOT / "bags17.npz", allow_pickle=False) as z:
        bag, literal = z["bag"], z["literal"]

    assert bag.shape == literal.shape == idx.shape
    chats = group(full, idx)

    for c, (k, j) in enumerate(chats.items()):
        assert np.all(bag[j] == c)
        _, ids = np.unique(full[1][idx[j]], return_inverse=True)
        assert np.array_equal(literal[j], np.asarray(ids).ravel())

    held = unlabeled({**va, **te})
    loc, flags = collect_locations_and_roles(tr, held, full, idx, folds)
    del loc

    assert flags.shape == (len(idx), len(_KEYS))
    assert flags.dtype == np.int8
    assert np.all((flags == 0) | (flags == 1))

    roles = ROOT / "roles16.npz"
    if roles.exists():
        with np.load(roles, allow_pickle=False) as z:
            assert np.array_equal(z["idx"], idx)
            assert np.array_equal(z["names"], np.asarray(_KEYS))
            assert np.array_equal(z["flags"], flags)
    else:
        np.savez_compressed(roles, idx=idx, names=_KEYS, flags=flags)

    pack = dict(text=np.asarray(txt), idx=idx, folds=folds, cats=cats, y=y)
    tmp = ROOT / "clean12.tmp.npz"
    np.savez_compressed(tmp, **pack)

    with np.load(tmp, allow_pickle=False) as z:
        assert set(z.files) == set(pack)
        for name, expected in pack.items():
            assert z[name].dtype == expected.dtype
            assert np.array_equal(z[name], expected), name

    tmp.replace(ROOT / "clean12.npz")


if __name__ == "__main__":
    run()
