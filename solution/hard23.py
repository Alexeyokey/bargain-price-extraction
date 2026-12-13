# trainE5joint17.py
import os
import sys
import time
import math
import copy
import hashlib
import argparse
from typing import NamedTuple

sys.dont_write_bytecode = True
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
)

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModel


SEED = 213
BS = 80
MAX_CHAT = 79
STRIDE = MAX_CHAT + 1
EPOCHS = 2
NFEATS = 140

SRC = "ru19.npz"
BAGS = "bags17.npz"
DST = "hard23.npz"
REACTIONS = "react23.npz"

SERVICE_WEIGHT = 1.60
INTENT_WEIGHT = 0.35
REACTION_MULT = 1.50
EXPERIMENT = "hard23-v1"

DEV = "cuda"
BF = torch.bfloat16
GIB = 2**30
START = time.perf_counter()


def log(msg):
    torch.cuda.synchronize()
    print(f"[{time.perf_counter() - START:7.1f}s] {msg}", flush=True)


def roundup8(x):
    return (int(x) + 7) // 8 * 8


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


def configure_hard23(index, cats, bag, digest):
    n = index.n
    nc = index.nc
    first_rows = index.order[index.ptr[:-1]]

    service = None
    reply = np.zeros(nc, dtype=np.bool_)
    has_reactions = os.path.isfile(REACTIONS)

    if cats is not None:
        assert cats.shape == (n,)
        assert np.issubdtype(cats.dtype, np.integer)
        row_service = cats == 0
        service = row_service[first_rows]
        assert np.array_equal(
            row_service[index.order],
            np.repeat(service, index.size),
        ), "Inconsistent category within chat"

    if has_reactions:
        # bags17 assigns contiguous chat IDs in group iteration order.
        assert np.array_equal(bag[first_rows], np.arange(nc))

        with np.load(REACTIONS, allow_pickle=False) as z:
            if z["digest"].item() != digest:
                raise RuntimeError("Reaction input digest mismatch")
            ext_service = z["service"]
            reply = z["reply"]

        assert ext_service.shape == (nc,)
        assert ext_service.dtype == np.bool_
        assert reply.shape == (nc,)
        assert reply.dtype == np.bool_

        if service is None:
            service = ext_service
        else:
            assert np.array_equal(service, ext_service), (
                "cats=0 disagrees with Services metadata"
            )

        assert not np.any(reply & ~service)

    if service is None:
        raise RuntimeError(
            "Need ru19.npz cats or aligned react23.npz"
        )

    if not service.any():
        raise RuntimeError("No Services chats found")

    gold_count = np.add.reduceat(
        (index.slot == np.repeat(index.target, index.size))
        .astype(np.int64),
        index.ptr[:-1],
    )

    index.weights = hard23_weights(
        index.target, service, gold_count, reply
    )

    # Keep the original two-file digest for downstream compatibility.
    # Independently guard against changed flags or loss configuration.
    h = hashlib.sha256()
    h.update(EXPERIMENT.encode("ascii"))
    h.update(digest.encode("ascii"))
    h.update(np.asarray(
        [SERVICE_WEIGHT, INTENT_WEIGHT, REACTION_MULT],
        dtype="<f8",
    ).tobytes())
    h.update(bytes([int(has_reactions)]))
    h.update(service.tobytes())
    h.update(reply.tobytes())
    aux_digest = h.hexdigest()

    eligible = index.weights[:, 1] > 0
    pos = eligible & (index.target > 0)
    neg = eligible & (index.target == 0)

    assert not np.any(eligible & (index.target < 0))
    assert not np.any(eligible & ~service)

    log(
        f"hard23 services={service.sum()} "
        f"aux_positive={pos.sum()} aux_none={neg.sum()} "
        f"react_positive={(reply & pos).sum()} "
        f"react_none={(reply & neg).sum()} "
        f"reaction_file={has_reactions} "
        f"digest={digest} aux_digest={aux_digest}"
    )

    if not has_reactions:
        log("No react23.npz. Running hard-negative-only ablation")

    return aux_digest


def save_atomic(p, digest, aux_digest):
    tmp = DST + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(
            f,
            p=p,
            digest=np.array(digest),
            aux_digest=np.array(aux_digest),
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, DST)


class Batch(NamedTuple):
    rows: torch.Tensor
    slots: torch.Tensor
    target: torch.Tensor
    width: int
    weights: torch.Tensor


class ChatIndex:
    def __init__(self, bag, literal, covered, folds, y, lens):
        n = len(bag)
        assert n > 0
        assert all(a.shape == (n,) for a in (
            bag, literal, covered, folds, y, lens
        ))
        assert bag.dtype == np.int32
        assert literal.dtype == np.int32
        assert covered.dtype == np.bool_
        assert np.isin(folds, np.arange(6)).all()
        assert np.isin(y[folds != 5], (0, 1)).all()
        assert np.all(y[folds == 5] == -1)
        assert np.all(covered[folds == 5])

        # Sort only the indexing metadata. Original row IDs remain intact.
        order = np.lexsort((literal, bag)).astype(np.int64, copy=False)
        sb = bag[order]
        sl = literal[order]
        sy = y[order]
        sf = folds[order]
        sc = covered[order]

        new_chat = np.empty(n, dtype=bool)
        new_chat[0] = True
        new_chat[1:] = sb[1:] != sb[:-1]

        first = np.flatnonzero(new_chat)
        ptr = np.append(first, n).astype(np.int64, copy=False)
        size = np.diff(ptr)
        nc = len(first)

        assert size.min() >= 1
        assert size.max() <= MAX_CHAT, "Chat exceeds 79 occurrences"
        assert size.sum() == n

        chat_fold = sf[first].astype(np.int64, copy=False)
        chat_covered = sc[first]

        assert np.array_equal(sf, np.repeat(chat_fold, size)), (
            "A chat spans multiple folds"
        )
        assert np.array_equal(sc, np.repeat(chat_covered, size)), (
            "Inconsistent covered flags within a chat"
        )

        # Local literal slots start at 1. Slot 0 is always NONE.
        # Literal IDs may be reused across chats and need not be dense.
        new_literal = new_chat.copy()
        new_literal[1:] |= sl[1:] != sl[:-1]

        global_literal = np.cumsum(new_literal, dtype=np.int64)
        slot = global_literal - np.repeat(global_literal[first], size) + 1
        nlit = np.maximum.reduceat(slot, first)

        assert np.all((slot >= 1) & (slot < STRIDE))
        assert np.all((nlit >= 1) & (nlit <= size))

        # A covered chat has either one positive literal or true NONE.
        # Repeated positives of the same literal produce one target.
        known = chat_covered & (chat_fold != 5)
        target = np.maximum.reduceat(
            np.where(sy == 1, slot, 0), first
        ).astype(np.int64, copy=False)

        known_rows = np.repeat(known, size)
        expected = slot == np.repeat(target, size)

        assert np.array_equal(expected[known_rows], sy[known_rows] == 1), (
            "Covered chat has conflicting duplicate labels "
            "or multiple positive literals"
        )
        assert np.all(target[known] <= nlit[known])

        # Prevent accidental use of unknown targets as NONE.
        target[~known] = -1

        self.order = order
        self.ptr = ptr
        self.size = size
        self.slot = slot
        self.nlit = nlit
        self.new_literal = new_literal
        self.fold = chat_fold
        self.covered = chat_covered
        self.target = target
        self.maxlen = np.maximum.reduceat(lens[order], first)
        self.n = n
        self.nc = nc

        # Defaults preserve the original CE and its CPU self-test.
        self.weights = np.zeros((nc, 2), dtype=np.float32)
        self.weights[:, 0] = 1.0

    def positions(self, chats):
        """Expand chat IDs into contiguous positions in self.order."""
        chats = np.asarray(chats, dtype=np.int64)
        counts = self.size[chats]
        ends = np.cumsum(counts, dtype=np.int64)
        starts = ends - counts
        total = int(ends[-1]) if len(ends) else 0
        return (
            np.arange(total, dtype=np.int64)
            + np.repeat(self.ptr[chats] - starts, counts)
        )

    def rows(self, chats):
        return self.order[self.positions(chats)]

    def longest(self, chats, budget):
        if not len(chats):
            return chats
        a = chats[np.argsort(-self.maxlen[chats].astype(np.int64),
                             kind="stable")]
        count = np.cumsum(self.size[a])
        stop = min(len(a), int(np.searchsorted(count, budget)) + 1)
        return a[:stop]

    def split(self, k, smoke=False):
        train = np.flatnonzero(
            self.covered & (self.fold != 5) & (self.fold != k)
        )
        query = np.flatnonzero(self.fold == k)

        if smoke:
            # Exercise both auxiliary branches when available.
            original = train
            train = self.longest(original, 128)
            extra = []
            for positive in (False, True):
                eligible = original[
                    (self.weights[original, 1] > 0)
                    & ((self.target[original] > 0) == positive)
                ]
                if len(eligible):
                    # Prefer a reaction-weighted example.
                    j = np.argmax(self.weights[eligible, 1])
                    extra.append(int(eligible[j]))
            if extra:
                train = np.unique(np.concatenate((
                    train, np.asarray(extra, dtype=np.int64)
                )))
            query = self.longest(query, 64)

        assert np.all(self.target[train] >= 0)
        assert np.all(self.covered[train])
        assert np.all(self.fold[train] != 5)
        assert np.all(self.fold[train] != k)
        assert np.all(self.fold[query] == k)
        return train, query

    def batches(self, chats, rng=None, device=DEV):
        """
        Pack whole chats by maximum sequence length.

        Training randomizes ties and batch order. All row and scatter
        indices are constructed once on CPU and uploaded in bulk.
        """
        chats = np.asarray(chats, dtype=np.int64)
        if not len(chats):
            return []

        a = rng.permutation(chats) if rng is not None else chats
        a = a[np.argsort(self.maxlen[a], kind="stable")]
        sizes = self.size[a]

        cuts = [0]
        used = 0
        for i, count in enumerate(sizes.tolist()):
            if used + count > BS:
                cuts.append(i)
                used = 0
            used += count
        cuts.append(len(a))
        cuts = np.asarray(cuts, dtype=np.int64)

        offsets = np.empty(len(a) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])

        batch_rows = np.diff(offsets[cuts])
        assert np.all((batch_rows > 0) & (batch_rows <= BS))
        assert batch_rows.sum() == self.size[chats].sum()

        pos = self.positions(a)
        rows = self.order[pos]

        # Encode each (batch-local chat, local literal) as one flat index.
        local_chat = (
            np.arange(len(a), dtype=np.int64)
            - np.repeat(cuts[:-1], np.diff(cuts))
        )
        slots = np.repeat(local_chat, sizes) * STRIDE + self.slot[pos]

        assert np.all(slots % STRIDE != 0)
        assert np.all(slots >= 0)

        rows_t = torch.from_numpy(rows).to(device)
        slots_t = torch.from_numpy(slots).to(device)
        target_t = torch.from_numpy(self.target[a]).to(device)
        weights_t = torch.from_numpy(self.weights[a]).to(device)

        out = []
        for i, j in zip(cuts[:-1], cuts[1:]):
            lo, hi = int(offsets[i]), int(offsets[j])
            # Chat lengths are sorted, so the final chat determines width.
            width = roundup8(self.maxlen[a[j - 1]])
            out.append(Batch(
                rows_t[lo:hi],
                slots_t[lo:hi],
                target_t[i:j],
                width,
                weights_t[i:j],
            ))

        if rng is not None:
            rng.shuffle(out)
        return out

    def check_predictions(self, values, chats):
        if not len(chats):
            return

        pos = self.positions(chats)
        q = values[self.order[pos]]

        assert np.isfinite(q).all()
        assert np.all((q >= 0.0) & (q <= 1.0))

        new_literal = self.new_literal[pos]
        dup = ~new_literal
        assert not dup[0]
        assert np.array_equal(q[1:][dup[1:]], q[:-1][dup[1:]]), (
            "Duplicate literal posterior mismatch"
        )

        starts = np.cumsum(self.size[chats]) - self.size[chats]
        mass = np.add.reduceat(
            np.where(new_literal, q, 0.0).astype(np.float64), starts
        )
        assert np.all(mass <= 1.00001), "Invalid chat posterior mass"


def joint_logits(scores, slots, nchats):
    """
    Return FP32 logits of shape (nchats, STRIDE).

    Column 0 is fixed at zero. Each present literal receives its
    strongest occurrence score. Absent literals remain at -infinity.
    """
    scores = scores.float()
    out = scores.new_full((nchats * STRIDE,), -torch.inf)
    out[::STRIDE] = 0.0
    out.scatter_reduce_(0, slots, scores, reduce="amax", include_self=True)
    return out.view(nchats, STRIDE)


def hard23_weights(target, service, gold_count, reply):
    n = len(target)
    assert all(x.shape == (n,) for x in (
        service, gold_count, reply
    ))

    w = np.zeros((n, 2), dtype=np.float32)
    w[:, 0] = np.where(service, SERVICE_WEIGHT, 1.0)

    # Covered NONE is a valid negative.
    # A unique gold occurrence is a high-confidence positive.
    # Unknown targets and ambiguous positive occurrences receive no BCE.
    positive = (target > 0) & (gold_count == 1)
    negative = target == 0
    eligible = service & (positive | negative)

    w[eligible, 1] = INTENT_WEIGHT
    w[eligible & reply, 1] *= REACTION_MULT

    assert np.isfinite(w).all()
    assert np.all(w[:, 0] >= 1.0)
    assert np.all(w[:, 1] >= 0.0)
    return w


def intent_terms(logits, target):
    # This function is called only on known training targets.
    positive = target > 0

    gold = logits.gather(1, target[:, None]).squeeze(1)

    # Do not include slot zero in hardest-negative selection.
    # Negative candidate scores must remain negative when appropriate.
    hardest = logits[:, 1:].amax(dim=1)

    # For positive chats, only the gold literal participates.
    # For NONE chats, train on the current strongest false candidate.
    margin = torch.where(positive, -gold, hardest)

    # softplus(-gold) == BCEWithLogits(gold, 1)
    # softplus(hardest) == BCEWithLogits(hardest, 0)
    return F.softplus(margin)


def joint_loss(scores, batch):
    logits = joint_logits(scores, batch.slots, batch.target.numel())
    ce = F.cross_entropy(logits, batch.target, reduction="none")
    intent = intent_terms(logits, batch.target)

    chat_weight = batch.weights[:, 0]
    intent_weight = batch.weights[:, 1]

    per_chat = ce + intent_weight * intent
    return (chat_weight * per_chat).sum() / chat_weight.sum()


def joint_posterior(scores, batch):
    logits = joint_logits(scores, batch.slots, batch.target.numel())
    probs = logits.softmax(dim=1)
    return probs.reshape(-1).index_select(0, batch.slots)


def self_test():
    # Deliberately interleaved rows, repeated IDs across chats,
    # non-dense literal IDs, positive duplicates, NONE and unknown labels.
    bag = np.array([1, 0, 2, 0, 1, 0, 3], dtype=np.int32)
    literal = np.array([7, 7, 7, 2, 7, 7, 2], dtype=np.int32)
    covered = np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool)
    folds = np.array([1, 0, 5, 0, 1, 0, 2], dtype=np.int64)
    y = np.array([0, 1, -1, 0, 0, 1, 0], dtype=np.int64)
    lens = np.array([8, 9, 8, 6, 8, 8, 7], dtype=np.int64)

    index = ChatIndex(bag, literal, covered, folds, y, lens)
    assert index.target.tolist() == [2, 0, -1, -1]
    assert index.nlit.tolist() == [2, 1, 1, 1]

    tr, qu = index.split(5)
    assert tr.tolist() == [0, 1]
    assert qu.tolist() == [2]
    assert index.split(0)[0].tolist() == [1]
    assert index.split(2)[1].tolist() == [3]

    batches = index.batches(tr, device="cpu")
    assert len(batches) == 1
    b = batches[0]
    assert b.width == 16

    raw = torch.tensor([
        math.log(2.0), math.log(3.0), 0.0,
        math.log(2.0), 0.0, 0.0, 0.0,
    ], requires_grad=True)

    scores = raw[b.rows]
    loss = joint_loss(scores, b)
    expected_loss = (math.log(2.0) + math.log(3.0)) / 2.0
    torch.testing.assert_close(loss, torch.tensor(expected_loss))

    probs = joint_posterior(scores, b)
    restored = torch.full((len(raw),), torch.nan)
    restored[b.rows] = probs.detach()

    torch.testing.assert_close(
        restored[[0, 1, 3, 4, 5]],
        torch.tensor([2 / 3, 1 / 2, 1 / 3, 2 / 3, 1 / 2]),
    )
    index.check_predictions(restored.numpy(), tr)

    loss.backward()
    torch.testing.assert_close(
        raw.grad,
        torch.tensor([1 / 3, -1 / 4, 0.0, 1 / 6, 0.0, 0.0, 0.0]),
        atol=1e-6,
        rtol=1e-6,
    )

    # Verify auxiliary eligibility independently of metadata loading.
    w = hard23_weights(
        np.array([2, 0, 1, -1, 0, 1], dtype=np.int64),
        np.array([1, 1, 1, 1, 0, 1], dtype=bool),
        np.array([1, 0, 2, 0, 0, 1], dtype=np.int64),
        np.array([0, 1, 1, 1, 0, 1], dtype=bool),
    )

    np.testing.assert_allclose(
        w[:, 0],
        [SERVICE_WEIGHT] * 4 + [1.0, SERVICE_WEIGHT],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        w[:, 1],
        [
            INTENT_WEIGHT,
            INTENT_WEIGHT * REACTION_MULT,
            0.0, 0.0, 0.0,
            INTENT_WEIGHT * REACTION_MULT,
        ],
        rtol=1e-6,
    )

    # Positive chat has a stronger competing price.
    # Its auxiliary gradient must still be exactly zero.
    # NONE chat has two negative logits. Select only the stronger one.
    z = torch.tensor(
        [[0.0, 3.0, -0.5], [0.0, -2.0, -1.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    t = torch.tensor([2, 0], dtype=torch.long)
    terms = intent_terms(z, t)
    torch.testing.assert_close(
        terms,
        F.softplus(torch.tensor([0.5, -1.0])),
    )
    terms.sum().backward()

    expected_grad = torch.zeros_like(z)
    expected_grad[0, 2] = -torch.sigmoid(torch.tensor(0.5))
    expected_grad[1, 2] = torch.sigmoid(torch.tensor(-1.0))
    torch.testing.assert_close(z.grad, expected_grad)

    # Verify weighted CE + auxiliary loss through actual chat packing.
    index.weights[0] = [SERVICE_WEIGHT, INTENT_WEIGHT]
    index.weights[1] = [
        SERVICE_WEIGHT, INTENT_WEIGHT * REACTION_MULT
    ]
    b2 = index.batches(tr, device="cpu")[0]
    s2 = raw.detach()[b2.rows].requires_grad_(True)
    loss2 = joint_loss(s2, b2)
    assert torch.isfinite(loss2)
    assert loss2.item() > expected_loss
    loss2.backward()
    assert torch.isfinite(s2.grad).all()

    # Negative logits must never be clipped by an implicit zero.
    negative = joint_logits(
        torch.tensor([-5.0, -2.0]),
        torch.tensor([1, 1]),
        1,
    )
    assert negative[0, 0].item() == 0.0
    assert negative[0, 1].item() == -2.0
    assert torch.isneginf(negative[0, 2:]).all()

    # Packing must preserve whole chats and respect the occurrence cap.
    sizes = np.array([79, 1, 42, 38, 41, 40, 2], dtype=np.int64)
    test_bag = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    n = len(test_bag)
    perm = np.random.default_rng(SEED).permutation(n)
    test_bag = test_bag[perm]
    test_index = ChatIndex(
        test_bag,
        np.zeros(n, dtype=np.int32),
        np.ones(n, dtype=bool),
        np.zeros(n, dtype=np.int64),
        np.zeros(n, dtype=np.int64),
        np.full(n, 12, dtype=np.int64),
    )
    packed = test_index.batches(
        np.arange(len(sizes)),
        np.random.default_rng(SEED),
        device="cpu",
    )
    seen = []
    for batch in packed:
        assert 1 <= len(batch.rows) <= BS
        ids = test_bag[batch.rows.numpy()]
        unique, counts = np.unique(ids, return_counts=True)
        assert np.array_equal(counts, sizes[unique])
        seen.extend(unique.tolist())
    assert sorted(seen) == list(range(len(sizes)))

    # Both inconsistent duplicate labels and multiple positives must fail.
    for bad_row in (5, 3):
        bad_y = y.copy()
        bad_y[bad_row] = 1 - bad_y[bad_row]
        try:
            ChatIndex(bag, literal, covered, folds, bad_y, lens)
        except AssertionError:
            pass
        else:
            raise AssertionError("Invalid training labels accepted")


class FrozenEncoder:
    """
    Frozen E5 embeddings and first eight layers.

    Store BF16 hidden states in length-sorted blocks rather than allocating
    N times the global maximum width. Recompute the frozen layers when the
    cache would leave insufficient GPU memory for training.
    """

    def __init__(self, emb, bottom, tokens, lens, anchors, feats, rows, dim):
        self.emb = emb.requires_grad_(False).eval().to(DEV, dtype=BF)
        self.bottom = bottom.requires_grad_(False).eval().to(DEV, dtype=BF)
        self.dim = dim

        self.lens = torch.as_tensor(lens, dtype=torch.long, device=DEV)
        self.anchors = torch.as_tensor(anchors, dtype=torch.long, device=DEV)
        self.feats = torch.as_tensor(feats, dtype=torch.float32, device=DEV)
        self.col = torch.arange(roundup8(lens.max()), device=DEV)

        token_offsets = np.cumsum(lens, dtype=np.int64) - lens
        self.token_offsets = torch.as_tensor(
            token_offsets, dtype=torch.long, device=DEV
        )
        self.tokens = torch.as_tensor(
            tokens.astype(np.int32, copy=False), device=DEV
        )

        self.cache = None
        self.cache_offsets = None

        rows = np.asarray(rows, dtype=np.int64)
        rows = rows[np.argsort(lens[rows], kind="stable")]
        assert len(rows) > 0

        starts = np.arange(0, len(rows), BS, dtype=np.int64)
        widths = np.maximum.reduceat(lens[rows].astype(np.int64), starts)
        widths = (widths + 7) // 8 * 8

        row_widths = np.repeat(widths, BS)[:len(rows)]
        ends = np.cumsum(row_widths, dtype=np.int64)
        offsets = ends - row_widths
        total_tokens = int(ends[-1])
        cache_bytes = total_tokens * dim * 2

        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()

        if cache_bytes + 8 * GIB > free:
            log(
                f"Frozen cache would require {cache_bytes / GIB:.2f} GiB, "
                f"free={free / GIB:.2f} GiB. "
                "Using on-demand frozen encoding"
            )
            return

        log(
            f"Caching frozen layers, rows={len(rows)} "
            f"cache={cache_bytes / GIB:.2f} GiB"
        )

        cache = torch.empty((total_tokens, dim), dtype=BF, device=DEV)
        cache_offsets = np.full(len(lens), -1, dtype=np.int64)
        cache_offsets[rows] = offsets

        gpu_rows = torch.from_numpy(rows).to(DEV)

        with torch.no_grad():
            for i, width in zip(starts.tolist(), widths.tolist()):
                j = min(i + BS, len(rows))
                idx = gpu_rows[i:j]
                valid, mask = self.attention(idx, width)
                h = self.encode(idx, width, valid, mask)
                lo = int(offsets[i])
                hi = lo + (j - i) * width
                cache[lo:hi].view(j - i, width, dim).copy_(h)

        self.cache = cache
        self.cache_offsets = torch.from_numpy(cache_offsets).to(DEV)

        del self.emb, self.bottom, self.tokens, self.token_offsets
        del h, valid, mask, gpu_rows
        torch.cuda.empty_cache()

        log(f"Cache ready, {self.cache.nbytes / GIB:.2f} GiB")

    def attention(self, idx, width):
        valid = self.col[:width].unsqueeze(0) < self.lens[idx, None]
        mask = torch.zeros(
            (idx.numel(), 1, 1, width), device=DEV, dtype=BF
        )
        mask.masked_fill_(~valid[:, None, None, :], -torch.inf)
        return valid, mask

    @torch.no_grad()
    def encode(self, idx, width, valid, mask):
        col = self.col[:width].unsqueeze(0)
        source = self.token_offsets[idx, None] + col
        source.masked_fill_(~valid, 0)

        input_ids = self.tokens[source]
        input_ids.masked_fill_(~valid, 1)

        # XLM-R/E5 padding index is 1. Real position IDs begin at 2.
        position_ids = (col + 2).expand_as(valid).masked_fill(~valid, 1)

        h = self.emb(input_ids=input_ids, position_ids=position_ids)
        for layer in self.bottom:
            h = layer(h, attention_mask=mask)[0]
        return h

    @torch.no_grad()
    def inputs(self, batch):
        idx = batch.rows
        width = batch.width
        valid, mask = self.attention(idx, width)

        if self.cache is None:
            h = self.encode(idx, width, valid, mask)
        else:
            source = self.cache_offsets[idx, None] + self.col[:width]
            # A row's cache block may be narrower than this chat batch.
            # Redirect padding before gathering to avoid out-of-range reads.
            source.masked_fill_(~valid, 0)
            h = self.cache.index_select(0, source.reshape(-1))
            h = h.view(idx.numel(), width, self.dim)

        return h, valid, mask


class Classifier(nn.Module):
    def __init__(self, template, dim, use_checkpoint):
        super().__init__()
        self.layers = copy.deepcopy(template)
        self.use_checkpoint = use_checkpoint
        self.head = nn.Sequential(
            nn.Dropout(0.10),
            nn.Linear(dim + NFEATS, 256),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(256, 1),
        )

    def forward(self, batch, frozen):
        idx = batch.rows
        x, valid, mask = frozen.inputs(batch)

        if self.training and self.use_checkpoint:
            for layer in self.layers:
                x = checkpoint(
                    layer,
                    x,
                    attention_mask=mask,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )[0]
        else:
            for layer in self.layers:
                x = layer(x, attention_mask=mask)[0]

        focused = x[
            torch.arange(idx.numel(), device=x.device),
            frozen.anchors[idx],
        ].float()

        mean = (
            (x * valid.unsqueeze(-1)).sum(dim=1, dtype=torch.float32)
            / valid.sum(dim=1, keepdim=True)
        )

        pooled = 0.75 * focused + 0.25 * mean
        combined = torch.cat((pooled, frozen.feats[idx]), dim=1)
        return self.head(combined).squeeze(-1).float()


def make_optimizer(net):
    groups = []
    for module, lr in ((net.layers, 1.65e-5), (net.head, 2e-4)):
        for decay in (True, False):
            params = [
                p for p in module.parameters()
                if p.requires_grad and (p.ndim > 1) == decay
            ]
            if params:
                groups.append(dict(
                    params=params,
                    lr=lr,
                    weight_decay=0.01 if decay else 0.0,
                ))
    return torch.optim.AdamW(groups, fused=True)


def fit(k, index, frozen, template, dim, p, smoke, use_checkpoint):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    tr, qu = index.split(k, smoke)
    assert len(tr) > 0, f"Fold {k} has no eligible training chats"
    assert len(qu) > 0, f"Fold {k} has no query chats"

    train_plans = [index.batches(tr, rng) for _ in range(EPOCHS)]
    query_plan = index.batches(qu)
    query_rows = index.rows(qu)

    steps = sum(len(plan) for plan in train_plans)
    warm = max(1, int(steps * 0.08))

    assert steps >= EPOCHS
    assert all(
        sum(b.target.numel() for b in plan) == len(tr)
        for plan in train_plans
    )
    assert sum(b.target.numel() for b in query_plan) == len(qu)

    net = Classifier(template, dim, use_checkpoint).to(DEV)
    opt = make_optimizer(net)

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: max(
            0.0,
            min(
                (s + 1) / warm,
                (steps - s) / max(1, steps - warm),
            ),
        ),
    )

    torch.cuda.reset_peak_memory_stats()

    log(
        f"Fold {k} train={len(tr)} chats/{index.size[tr].sum()} rows "
        f"query={len(qu)} chats/{len(query_rows)} rows "
        f"steps={steps} checkpoint_layers={use_checkpoint}"
    )

    for epoch, train_plan in enumerate(train_plans):
        net.train()
        losses = torch.zeros((), dtype=torch.float32, device=DEV)
        seen = 0

        for batch in train_plan:
            opt.zero_grad(set_to_none=True)

            with torch.autocast(DEV, dtype=BF):
                scores = net(batch, frozen)

            # Scatter, softmax normalization and cross entropy stay FP32.
            loss = joint_loss(scores, batch)
            loss.backward()

            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()

            nchats = batch.target.numel()
            losses.add_(loss.detach(), alpha=nchats)
            seen += nchats

        assert seen == len(tr)
        train_loss = losses.item() / seen
        if not math.isfinite(train_loss):
            raise FloatingPointError(
                f"Nonfinite loss in fold {k}, epoch {epoch + 1}"
            )

        net.eval()
        pred = torch.full(
            (index.n,), torch.nan, dtype=torch.float32, device=DEV
        )

        with torch.no_grad(), torch.autocast(DEV, dtype=BF):
            for batch in query_plan:
                scores = net(batch, frozen)
                probs = joint_posterior(scores, batch)
                pred.index_copy_(0, batch.rows, probs)

        p[epoch, query_rows] = pred.cpu().numpy()[query_rows]
        index.check_predictions(p[epoch], qu)

        log(
            f"Fold {k} epoch={epoch + 1} "
            f"loss={train_loss:.5f} "
            f"mean_p={p[epoch, query_rows].mean():.5f} "
            f"peak={torch.cuda.max_memory_allocated() / GIB:.2f} GiB"
        )

        del pred

    assert sched.last_epoch == steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--make-reactions", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke

    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.make_reactions:
        if smoke:
            parser.error("--make-reactions cannot be combined with --smoke")
        make_reactions()
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 support is required")

    self_test()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")

    digest = input_digest()

    with np.load(SRC, allow_pickle=False) as z:
        tokens = z["tokens"]
        lens = z["lens"]
        folds = z["folds"]
        y = z["y"]
        anchors = z["pos"]
        cats = z["cats"] if "cats" in z.files else None

    with np.load(BAGS, allow_pickle=False) as z:
        bag = z["bag"]
        literal = z["literal"]
        covered = z["covered"]
        feats = z["feats"]

    n = len(lens)
    assert n > 0
    assert tokens.ndim == 1
    assert lens.shape == (n,)
    assert anchors.shape == (n,)
    assert folds.shape == (n,)
    assert y.shape == (n,)
    assert np.issubdtype(tokens.dtype, np.integer)
    assert np.issubdtype(lens.dtype, np.integer)
    assert np.issubdtype(anchors.dtype, np.integer)
    assert np.issubdtype(folds.dtype, np.integer)
    assert lens.sum(dtype=np.int64) == len(tokens)
    assert 4 <= lens.min() <= lens.max() <= 192
    assert np.all((anchors >= 0) & (anchors < lens))
    assert tokens.min() >= 0
    assert tokens.max() <= np.iinfo(np.int32).max
    assert not (tokens == 1).any()
    assert feats.shape == (n, NFEATS)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    lens = lens.astype(np.int64, copy=False)
    anchors = anchors.astype(np.int64, copy=False)

    index = ChatIndex(bag, literal, covered, folds, y, lens)
    aux_digest = configure_hard23(index, cats, bag, digest)

    p = np.full((EPOCHS, n), np.nan, dtype=np.float32)

    if not smoke and os.path.exists(DST):
        with np.load(DST, allow_pickle=False) as z:
            if z["digest"].item() != digest:
                raise RuntimeError(
                    "Input digest mismatch. Existing results preserved."
                )
            if (
                "aux_digest" not in z.files
                or z["aux_digest"].item() != aux_digest
            ):
                raise RuntimeError(
                    "Hard23 configuration or reaction mismatch. "
                    "Existing results preserved."
                )
            p = z["p"]
            assert p.shape == (EPOCHS, n)
            assert p.dtype == np.float32

    order = [5] if smoke else [5, 0, 1, 2, 3, 4]
    todo = []

    for k in order:
        chats = np.flatnonzero(index.fold == k)
        if not len(chats):
            if smoke:
                raise RuntimeError("Smoke requires fold 5 query chats")
            continue

        rows = index.rows(chats)
        if np.isfinite(p[:, rows]).all():
            for epoch in range(EPOCHS):
                index.check_predictions(p[epoch], chats)
        else:
            todo.append(k)

    log(
        f"{torch.cuda.get_device_name()} N={n} chats={index.nc} "
        f"literals={index.nlit.sum()} "
        f"covered_train={np.sum(index.covered & (index.fold != 5))} "
        f"pending={todo} smoke={smoke} tests=passed"
    )

    if not todo:
        assert np.isfinite(p).all()
        return

    if smoke:
        tr, qu = index.split(5, smoke=True)
        cache_rows = index.rows(np.concatenate((tr, qu)))
    else:
        cache_rows = np.arange(n, dtype=np.int64)

    log("Loading local E5")

    base = AutoModel.from_pretrained(
        "./ru19",
        local_files_only=True,
        use_safetensors=True,
        add_pooling_layer=False,
        attn_implementation="sdpa",
    )

    assert len(base.encoder.layer) == 24
    assert base.config.pad_token_id == 1
    assert int(tokens.max()) < base.config.vocab_size

    dim = base.config.hidden_size
    template = base.encoder.layer[8:].float()
    emb = base.embeddings
    bottom = base.encoder.layer[:8]

    assert len(template) == 16
    assert len(bottom) == 8

    del base

    frozen = FrozenEncoder(
        emb, bottom, tokens, lens, anchors, feats, cache_rows, dim
    )

    del emb, bottom, tokens, anchors, feats, cache_rows
    del bag, literal, covered, y, folds, cats

    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()

    # Keep full-speed training when memory permits. Non-reentrant
    # checkpointing also works with frozen inputs lacking gradients.
    use_checkpoint = free < 20 * GIB

    log(
        f"GPU free={free / GIB:.2f}/{total / GIB:.2f} GiB "
        f"activation_checkpointing={use_checkpoint}"
    )

    for k in todo:
        fit(k, index, frozen, template, dim, p, smoke, use_checkpoint)

        if not smoke:
            save_atomic(p, digest, aux_digest)
            log(f"Fold {k} checkpoint saved")

        torch.cuda.empty_cache()

    if smoke:
        _, qu = index.split(5, smoke=True)
        for epoch in range(EPOCHS):
            index.check_predictions(p[epoch], qu)
        log("Smoke complete")
    else:
        assert np.isfinite(p).all()
        assert p.shape == (2, n)
        assert p.dtype == np.float32
        log("Training complete")


if __name__ == "__main__":
    main()
