import numpy as np,hashlib,os
SRC="ru19.npz"
BAGS="bags17.npz"
REACTIONS="react23.npz"
def input_digest():
    h = hashlib.sha256()
    for path in (SRC, BAGS):
        with open(path, "rb") as f:
            while True:
                block = f.read(8 * 1024 * 1024)
                if not block:
                    break
                h.update(block)
    return h.hexdigest()


def make_reactions():
    """
    Run on the preparation machine with e5eval and prepare12 available.
    Produce chat-aligned observed seller reaction flags for training.
    """
    import re
    from collections import defaultdict
    import compat18 as ev
    import compat18 as prep

    digest = input_digest()

    with np.load(SRC, allow_pickle=False) as z:
        folds = z["folds"]
        labels = z["y"]
        cats = z["cats"] if "cats" in z.files else None

    with np.load(BAGS, allow_pickle=False) as z:
        bag = z["bag"]
        literal = z["literal"]

    tr, va, te, full, base, idx, ecats, efold, ey, *_ = ev.batch()

    idx = np.asarray(idx)
    n = len(bag)

    assert idx.shape == (n,)
    assert len(np.unique(idx)) == n
    assert np.array_equal(np.asarray(efold), folds)

    known = folds != 5
    assert np.array_equal(np.asarray(ey)[known], labels[known])

    chats = ev.group(full, idx)
    nc = len(chats)
    assert np.array_equal(np.unique(bag), np.arange(nc))

    service = np.zeros(nc, dtype=np.bool_)
    reply = np.zeros(nc, dtype=np.bool_)
    seen = np.zeros(n, dtype=np.bool_)

    # Reconstruct the bags17 indexing and verify every literal slot.
    for c, (k, j) in enumerate(chats.items()):
        j = np.asarray(j, dtype=np.int64)
        r = tr.get(k, va.get(k, te.get(k)))
        assert r is not None
        assert np.all(bag[j] == c)
        raw = full[1][idx[j]]
        _, ids = np.unique(raw, return_inverse=True)
        assert np.array_equal(literal[j], np.asarray(ids).ravel())
        service[c] = r["vertical"] == "Services"
        seen[j] = True

    assert seen.all()

    if cats is not None:
        assert cats.shape == (n,)
        assert np.array_equal(cats == 0, service[bag])

    # The cue describes a response, never the truth of an offer.
    # Both acceptance and refusal can follow a genuine buyer offer.
    cue = re.compile(
        r"(?iu)\b(?:"
        r"соглас(?:ен|на|ны)|догов[оа]рились|"
        r"уступлю|скину|отдам|сделаю|готов(?:а|ы)?|"
        r"не\s+могу|не\s+получится|не\s+подойд[её]т|"
        r"маловато|дешевле|минимум|минимальная|"
        r"окончательная|последняя|без\s+торга|"
        r"за\s+столько|за\s+эту\s+цену"
        r")\b|"
        r"\d[\d \u00a0]*(?:[.,]\d+)?\s*"
        r"(?:₽|руб(?:лей|ля)?\b|р\b|тыс\b|к\b)"
    )

    at = {int(i): j for j, i in enumerate(idx)}
    by = defaultdict(list)
    for i, k in enumerate(full[0]):
        by[k].append(i)

    matched = 0

    # Same training-fold candidate reconstruction as roles16.
    # Validation and test chats do not supply reactions to training.
    for aa, bb in prep.splits(tr):
        pat = prep.pattern(aa)
        for k, r, ms, ids, hits in prep.exact(bb, pat, by, full):
            if r["vertical"] != "Services":
                continue

            for i, (j, a, b, s) in zip(ids, hits):
                row = at.get(int(i))
                if row is None:
                    continue

                c = int(bag[row])
                assert service[c]
                assert folds[row] != 5
                assert full[0][i] == k
                assert full[1][i] == s
                assert 0 <= j < len(ms)

                if ms[j]["side"]:
                    continue

                matched += 1

                # First nearby seller response. An intervening buyer
                # amount makes attribution ambiguous, so stop there.
                for m in ms[j + 1:j + 4]:
                    text = m["text"] or ""
                    if not m["side"]:
                        if re.search(r"\d", text):
                            break
                        continue

                    if cue.search(text):
                        reply[c] = True
                    break

    if matched == 0:
        raise RuntimeError("No aligned Services buyer occurrences")

    assert not np.any(reply & ~service)

    tmp = REACTIONS + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f,
            digest=np.array(digest),
            service=service,
            reply=reply,
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, REACTIONS)

    print(
        f"Saved {REACTIONS} chats={nc} "
        f"services={service.sum()} matched={matched} "
        f"reaction={reply.sum()} digest={digest}",
        flush=True,
    )



if __name__=='__main__':make_reactions()
