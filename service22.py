"""
services22.py

Services-only policies for exact-substring maximum buyer offer extraction.

Diagnosis of rank20
-------------------
The guarded policy corrected 95 chats and lost 45 on development, but
corrected one and lost six on validation. Of its 152 development edits,
141 involved entering or leaving NONE. Its 14 hidden edits all involved
NONE. The main observed instability concerns offer detection.

The development baseline uses a smaller ensemble. A stack can learn to
correct weaknesses that become less frequent with the inference ensemble.
The many correlated CatBoost features, independently maximized occurrence
features and fixed rejection thresholds create additional opportunities
for calibration drift. The small validation edit counts cannot establish
which mechanism dominated.

This module uses five probability families, one coherent occurrence per
exact literal, a regularized conditional choice model with explicit NONE,
leave-fold-out stability checks, and an optional nested edit audit.

Strategies
----------
svc22_vote     Conservative, label-independent family agreement.
svc22_stable   Regularized choice probabilities with fold agreement.
svc22_audit    Broader edits screened by nested out-of-fold F1 utility.
svc22_max      Corroborated buyer offers with a maximum-amount preference.

The supplied sense16._KEYS contains 30 names although flags is described
as having 31 columns. The implementation uses the 30 documented positions
and ignores any trailing column.

With the supplied rounded Goods, Realty and Transport scores, reaching
0.900 macro F1 requires approximately 0.828 Services F1. These policies
are candidates for evaluation, with no claimed hidden-score improvement.

Only NumPy and the Python standard library are required.
Run this module directly to execute its synthetic tests.

Prepared from the supplied excerpts. Tests have not been executed.
"""

from dataclasses import dataclass
import unittest

import numpy as np


_NONE = "NONE"

_NAMES = (
    "svc22_vote",
    "svc22_stable",
    "svc22_audit",
    "svc22_max",
)

_KEYS = (
    "client_payment client_order worker_offer wage_request own_item "
    "seller_repeat quote_clarification lower_than_quote explicit_counter "
    "unit_rate subtotal advice seller_accept seller_refuse "
    "confirmed_ellipsis rejected_ellipsis budget materials_included "
    "travel_included materials_extra travel_extra clock_time deadline "
    "dimension duration already_paid previous_deal live_bid "
    "third_party_price negated_bid"
).split()

# Prior precision for the small residual conditional logistic model.
# All features have bounded, approximately comparable scales.
_RIDGE = np.array([
    32.0,  # intercept
    40.0,  # probability slope correction
    48.0,  # joint versus independent encoders
    48.0,  # original versus new models
    48.0,  # disagreement
    24.0,  # direct buyer intent
    30.0,  # grounded seller response
    20.0,  # incompatible role or nonprice
    24.0,  # quote repetition
    36.0,  # total versus unit rate
    32.0,  # credible lower rival
    32.0,  # credible higher rival
], dtype=np.float64)


@dataclass
class _Chat:
    key: str
    fold: int
    words: tuple
    amount: np.ndarray
    votes: np.ndarray
    pooled: np.ndarray
    live: np.ndarray
    reply: np.ndarray
    bad: np.ndarray
    echo: np.ndarray
    offset: np.ndarray
    x: np.ndarray
    old: int
    target: object

    @property
    def original(self):
        return _NONE if self.old < 0 else self.words[self.old]


def _sigmoid(z):
    z = np.clip(np.asarray(z, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _families(p, e):
    """Treat the three related joint models as one voting family."""
    return np.column_stack((
        p.mean(axis=1),
        np.median(e[:, [0, 4, 5]], axis=1),
        e[:, 1],
        e[:, 2],
        e[:, 3],
    ))


def _signals(flags):
    f = {
        name: flags[:, i] > 0.5
        for i, name in enumerate(_KEYS)
    }

    def any_of(*names):
        return np.logical_or.reduce([f[name] for name in names])

    bad = any_of(
        "worker_offer", "wage_request", "own_item", "advice",
        "clock_time", "deadline", "dimension", "duration",
        "already_paid", "previous_deal", "third_party_price",
        "negated_bid",
    )

    direct = any_of(
        "client_payment", "client_order", "explicit_counter",
        "budget", "live_bid",
    )

    echo = (
        f["quote_clarification"]
        | (f["seller_repeat"] & ~direct)
    )

    live = direct & ~bad & ~echo

    reply = any_of(
        "seller_accept", "seller_refuse",
        "confirmed_ellipsis", "rejected_ellipsis",
    ) & ~bad & ~echo

    total = (
        f["subtotal"].astype(float)
        - f["unit_rate"].astype(float)
    )

    return live, reply, bad, echo, total


def _build(base, full, idx, cats, fold, y, enc, flags):
    keys, raw, values, probs = map(np.asarray, full)
    idx = np.asarray(idx, dtype=np.int64)
    cats, fold, y = map(np.asarray, (cats, fold, y))
    enc = np.asarray(enc, dtype=np.float64)
    flags = np.asarray(flags, dtype=np.float64)
    n = len(idx)

    if idx.shape != (n,):
        raise ValueError("idx must be one-dimensional")
    if any(a.shape != (n,) for a in (cats, fold, y)):
        raise ValueError("cats, fold and y must align with idx")
    if enc.shape != (n, 6):
        raise ValueError("Expected enc with shape (N, 6)")
    if flags.shape not in ((n, 30), (n, 31)):
        raise ValueError("Expected 30 documented flags or 31 supplied flags")
    if probs.ndim != 2 or probs.shape[1] < 1:
        raise ValueError("full[3] must be a probability matrix")
    if not (len(keys) == len(raw) == len(values) == len(probs)):
        raise ValueError("Misaligned full arrays")
    if np.any((idx < 0) | (idx >= len(keys))):
        raise ValueError("idx outside full arrays")

    a = np.flatnonzero([
        str(category).strip().casefold() in ("services", "услуги")
        for category in cats
    ])
    if not len(a):
        return []

    a = a[np.argsort(idx[a], kind="stable")]
    ii = idx[a]

    p = np.asarray(probs[ii], dtype=np.float64)
    e = enc[a]
    s = flags[a, :len(_KEYS)]
    amount = np.asarray(values[ii], dtype=np.float64)

    if not all(np.isfinite(z).all() for z in (p, e, s)):
        raise ValueError("Nonfinite Services probabilities or flags")
    if any(np.any((z < -1e-6) | (z > 1.000001)) for z in (p, e)):
        raise ValueError("Expected probabilities in [0, 1]")

    amount = np.where(np.isfinite(amount), np.maximum(amount, 0), 0)
    family = _families(np.clip(p, 0, 1), np.clip(e, 0, 1))

    # Equal family weights with mild median shrinkage.
    pooled = (
        0.75 * family.mean(axis=1)
        + 0.25 * np.median(family, axis=1)
    )
    clipped = np.clip(pooled, 0.005, 0.995)
    logit = np.log(clipped) - np.log1p(-clipped)

    live, reply, bad, echo, total = _signals(s)

    # These are deliberately modest priors. A role regex is fallible.
    witness = (
        logit
        + 0.20 * live
        + 0.10 * reply
        - 0.55 * bad
        - 0.35 * echo
        + 0.08 * total
    )

    groups = {}
    for j, k in enumerate(keys[ii]):
        groups.setdefault(str(k), []).append(j)

    records = []

    for key, rows in groups.items():
        rows = np.asarray(rows, dtype=int)
        source = a[rows]
        f = int(fold[source[0]])

        if f not in range(6) or np.any(fold[source] != f):
            raise ValueError("Each Services chat needs exactly one fold in 0..5")

        # Select one complete occurrence per literal. No separate maxima
        # of different encoders, flags, or repeated-occurrence counts.
        literals = {}
        for j in rows:
            word = str(raw[ii[j]])
            if not word or word == _NONE:
                continue
            literals.setdefault(word, []).append(int(j))

        if not literals:
            continue

        words = tuple(literals)
        original = str(base.get(key, _NONE))

        # An unmatched base literal may contain a boundary refinement.
        # Leave the entire prediction untouched in this case.
        if original != _NONE and original not in literals:
            continue

        old = -1 if original == _NONE else words.index(original)

        best = np.asarray([
            max(
                occurrences,
                key=lambda j: (
                    witness[j],
                    pooled[j],
                    int(live[j]),
                    -int(bad[j]),
                    -int(ii[j]),
                ),
            )
            for occurrences in literals.values()
        ], dtype=int)

        v = family[best]
        b = pooled[best]
        money = amount[best]
        good = live[best]
        answer = reply[best]
        blocked = bad[best]
        repeated = echo[best]

        # A rival contributes once per literal. Its amount matters only
        # when independent evidence makes it a plausible current bid.
        credible = (
            np.clip((b - 0.35) / 0.65, 0.0, 1.0)
            * (~blocked & ~repeated & (money > 0))
        )

        lower = np.zeros(len(best))
        higher = np.zeros(len(best))

        for j, value in enumerate(money):
            if value <= 0:
                continue
            lower[j] = np.max(
                credible[(money > 0) & (money < value)], initial=0.0
            )
            higher[j] = np.max(
                credible[money > value], initial=0.0
            )

        offset = witness[best] + 0.25 * (lower - higher)

        x = np.column_stack((
            np.ones(len(best)),
            np.clip(logit[best] / 3.0, -1.5, 1.5),
            v[:, 1] - v[:, 2:].mean(axis=1),
            v[:, 0] - v[:, 1:].mean(axis=1),
            np.ptp(v, axis=1),
            good,
            answer,
            blocked,
            repeated,
            total[best],
            lower,
            higher,
        )).astype(np.float64)

        # Censored chats never become synthetic NONE examples.
        # Repeated occurrences of the same exact label contribute once.
        target = None
        if f < 5:
            observed = y[source]
            if not np.isin(observed, (-1, 0, 1)).all():
                raise ValueError("Training labels must be -1, 0 or 1")

            if np.all(observed >= 0):
                t = np.asarray([
                    int(np.any(y[a[occurrences]] == 1))
                    for occurrences in literals.values()
                ], dtype=float)

                # Ambiguous labels are excluded from model fitting.
                if t.sum() <= 1 and bool(t.sum()) == bool(observed.sum()):
                    target = t

        records.append(_Chat(
            key=key,
            fold=f,
            words=words,
            amount=money,
            votes=v,
            pooled=b,
            live=good,
            reply=answer,
            bad=blocked,
            echo=repeated,
            offset=offset,
            x=x,
            old=old,
            target=target,
        ))

    return records


def _fit(records):
    """
    Ridge-regularized conditional logit residual around the fixed prior.

    Each chat has exactly one choice among its distinct literals and NONE.
    NONE has zero logit. Each chat contributes one likelihood term.
    """
    beta = np.zeros(len(_RIDGE), dtype=np.float64)
    if not records:
        return beta

    lengths = np.asarray([len(c.words) for c in records], dtype=int)
    starts = np.cumsum(lengths) - lengths
    owner = np.repeat(np.arange(len(records)), lengths)

    x = np.vstack([c.x for c in records])
    offset = np.concatenate([c.offset for c in records])
    target = np.concatenate([c.target for c in records])

    # The fixed prior is safer when either outcome is absent.
    if target.sum() == 0 or target.sum() == len(records):
        return beta

    def objective(w):
        logits = offset + x @ w
        denom = np.logaddexp(
            0.0, np.logaddexp.reduceat(logits, starts)
        )
        return (
            denom.sum()
            - target @ logits
            + 0.5 * np.dot(_RIDGE * w, w)
        )

    for _ in range(20):
        logits = offset + x @ beta
        denom = np.logaddexp(
            0.0, np.logaddexp.reduceat(logits, starts)
        )
        prob = np.exp(logits - denom[owner])

        weighted = prob[:, None] * x
        means = np.add.reduceat(weighted, starts, axis=0)

        gradient = x.T @ (prob - target) + _RIDGE * beta
        hessian = (
            x.T @ weighted
            - means.T @ means
            + np.diag(_RIDGE)
        )

        step = np.linalg.solve(hessian, gradient)
        if np.max(np.abs(step)) < 1e-7:
            break

        before = objective(beta)
        scale = 1.0

        for _ in range(14):
            candidate = beta - scale * step
            if objective(candidate) <= before + 1e-10:
                beta = candidate
                break
            scale *= 0.5
        else:
            break

    if not np.isfinite(beta).all():
        raise FloatingPointError("Conditional choice calibration failed")

    return beta


def _predict(c, models):
    """Return one normalized literal distribution per fitted model."""
    models = np.atleast_2d(np.asarray(models, dtype=float))
    logits = c.offset[None, :] + models @ c.x.T
    normalizer = np.logaddexp(
        0.0, np.logaddexp.reduce(logits, axis=1)
    )
    return np.exp(logits - normalizer[:, None])


def _same_boundary(c, j):
    if c.old < 0 or j == c.old:
        return False

    original = c.words[c.old]
    candidate = c.words[j]

    if c.amount[c.old] > 0 and c.amount[c.old] == c.amount[j]:
        return True

    a = "".join(ch for ch in original if ch.isdigit())
    b = "".join(ch for ch in candidate if ch.isdigit())

    return bool(a) and a == b


def _winner(c, q):
    middle = np.median(q, axis=0)
    return max(
        range(len(c.words)),
        key=lambda j: (
            middle[j],
            c.pooled[j],
            int(j == c.old),
            c.amount[j],
            -j,
        ),
    )


def _edit(c, q, mode):
    """
    Require every fitted fold model to support a proposed edit.

    Thresholds are fixed in advance. No validation labels are consulted.
    """
    # add, drop, replace, replacement margin, rival margin, family count
    settings = {
        "vote":   (0.56, 0.22, 0.52, 0.16, 0.10, 4),
        "stable": (0.49, 0.28, 0.45, 0.11, 0.065, 3),
        "audit":  (0.415, 0.345, 0.40, 0.065, 0.035, 3),
    }
    add, drop, swap, gap, separation, required = settings[mode]

    old = c.old
    j = _winner(c, q)
    original = c.original

    if old >= 0 and np.max(q) < drop:
        # Require corroboration that the baseline offer is weak.
        # This protects a plausible bid in a crowded candidate set.
        if c.live[old] or c.reply[old]:
            return original
        if np.max(c.pooled) >= drop + 0.10:
            return original
        if c.votes[old, 0] >= 0.50:
            return original
        if np.count_nonzero(c.votes[old] < 0.35) < 4:
            return original
        return _NONE

    if j == old or _same_boundary(c, j):
        return original

    if c.bad[j] or c.echo[j]:
        return original

    support = np.count_nonzero(c.votes[j] >= 0.45)
    if support < required:
        return original

    # A collection of related joint models cannot authorize an edit alone.
    if np.count_nonzero(c.votes[j, 2:] >= 0.40) < 2:
        return original

    if len(c.words) > 1:
        rivals = np.arange(len(c.words)) != j
        lead = q[:, j] - np.max(q[:, rivals], axis=1)
        if np.min(lead) < separation:
            return original

    if old < 0:
        if np.min(q[:, j]) >= add:
            return c.words[j]
        return original

    if np.min(q[:, j]) < swap:
        return original
    if np.min(q[:, j] - q[:, old]) < gap:
        return original

    # Protect a strongly supported original choice unless the replacement
    # has comparably strong independent evidence.
    if c.votes[old, 0] >= 0.75 and c.votes[j, 0] < 0.35:
        if not (
            c.live[j]
            and np.count_nonzero(c.votes[j, 1:] >= 0.65) >= 3
        ):
            return original

    return c.words[j]


def _maximum(c, q):
    """
    Recall-oriented alternative.

    Consider the maximum among corroborated current buyer bids. Raw
    numerical magnitude alone can never qualify a candidate.
    """
    clean = ~c.bad & ~c.echo & (c.amount > 0)

    supported = (
        (np.sum(c.votes >= 0.50, axis=1) >= 4)
        & (np.sum(c.votes[:, 2:] >= 0.45, axis=1) >= 2)
        & (c.pooled >= 0.55)
    )

    grounded = (
        c.live
        | c.reply
        | (
            (c.pooled >= 0.72)
            & (np.min(c.votes, axis=1) >= 0.50)
        )
    )

    eligible = np.flatnonzero(clean & supported & grounded)
    if not len(eligible):
        return c.original

    j = max(
        eligible,
        key=lambda k: (
            c.amount[k],
            int(k == c.old),
            np.median(q[:, k]),
            c.pooled[k],
            -k,
        ),
    )

    if j == c.old or _same_boundary(c, j):
        return c.original

    if c.old >= 0:
        if c.amount[c.old] <= 0 or c.amount[j] <= c.amount[c.old]:
            return c.original

    # Two credible bids can split the conditional choice probability.
    # A substantial disagreement still prevents a maximum-based override.
    floor = 0.24 if len(eligible) >= 2 else 0.43
    if np.min(q[:, j]) < floor:
        return c.original

    if np.max(np.max(q, axis=1) - q[:, j]) > 0.27:
        return c.original

    return c.words[j]


def _kind(old, new):
    if old == new:
        return None
    if old == _NONE:
        return "add"
    if new == _NONE:
        return "drop"
    return "swap"


def _utility(c, new):
    """
    Conservative incremental F1 utility on a fully observed chat.

    For reference F1 F, an edit improves F1 when its aggregate
    delta_TP - (F / 2) * delta_predicted_positive is positive.

    Use the less favorable endpoint for each direction over a broad
    reference F1 interval of 0.68 through 0.86.
    """
    if c.target is None:
        raise ValueError("Cannot audit a censored chat")

    old = c.original
    direction = _kind(old, new)
    if direction is None:
        return 0.0

    def hit(word):
        if word == _NONE:
            return 0.0
        return float(c.target[c.words.index(word)])

    change = hit(new) - hit(old)
    if direction == "add":
        return change - 0.43
    if direction == "drop":
        return change + 0.34
    return change


def _approved(by_fold):
    """
    Require positive utility across folds and sufficient aggregate support.
    This is a conservative screening heuristic, not a significance test.
    """
    if len(by_fold) < 3:
        return False

    sums = np.asarray([sum(values) for values in by_fold], dtype=float)
    all_values = np.asarray(
        [u for values in by_fold for u in values], dtype=float
    )

    if len(all_values) < 8:
        return False
    if np.count_nonzero(sums > 0) < (len(sums) // 2 + 1):
        return False

    total = sums.sum()
    if total <= 0.80 * np.sqrt(np.dot(all_values, all_values)):
        return False

    # Removing any one fold must leave positive total utility.
    return bool(total - np.max(sums) > 0)


def policies(base, full, idx, cats, fold, y, enc, flags):
    """
    Return four independent chat-to-string mappings.

    Inputs follow the supplied rank20 and score19 conventions.
    enc columns are joint17, focus15, ru19, xlm19, joint20, joint21.

    Training-fold predictions exclude the entire destination fold from
    fitting and audit selection. Fold 5 never supplies labels.

    Upstream training probabilities and base predictions must themselves
    be out-of-fold for development evaluation.
    """
    result = {name: dict(base) for name in _NAMES}
    records = _build(base, full, idx, cats, fold, y, enc, flags)

    if not records:
        return result

    destinations = {
        f: [c for c in records if c.fold == f]
        for f in range(6)
    }
    labeled = {
        f: [c for c in destinations[f] if c.target is not None]
        for f in range(5)
    }

    cache = {}

    def model(training_folds):
        key = tuple(sorted(training_folds))
        if key not in cache:
            training = [
                c for f in key
                for c in labeled[f]
            ]
            cache[key] = _fit(training)
        return cache[key]

    for destination in range(6):
        current = destinations[destination]
        if not current:
            continue

        allowed = tuple(
            f for f in range(5)
            if f != destination and labeled[f]
        )

        # A development prediction excludes its own fold plus one
        # additional fold. Held-out inference uses ordinary leave-one-out
        # training on the five available training folds.
        jackknife = {
            f: model(g for g in allowed if g != f)
            for f in allowed
        }

        if len(allowed) >= 2:
            models = np.vstack([jackknife[f] for f in allowed])
        else:
            models = np.zeros((1, len(_RIDGE)), dtype=float)

        # Nested audit. Neither the destination fold nor the inner
        # evaluation fold supplies labels to its fitted model.
        audit = {
            direction: []
            for direction in ("add", "drop", "swap")
        }

        if len(allowed) >= 3:
            for inner in allowed:
                utilities = {direction: [] for direction in audit}

                for c in labeled[inner]:
                    q = _predict(c, jackknife[inner])
                    new = _edit(c, q, "audit")
                    direction = _kind(c.original, new)

                    if direction is not None:
                        utilities[direction].append(_utility(c, new))

                for direction in audit:
                    audit[direction].append(utilities[direction])

        approved = {
            direction: _approved(values)
            for direction, values in audit.items()
        }

        for c in current:
            q = _predict(c, models)

            # The fixed policy deliberately uses per-literal evidence.
            # Its votes are independent of all supplied labels.
            fixed = _sigmoid(c.offset)[None, :]
            result["svc22_vote"][c.key] = _edit(c, fixed, "vote")

            result["svc22_stable"][c.key] = _edit(c, q, "stable")

            proposal = _edit(c, q, "audit")
            direction = _kind(c.original, proposal)
            result["svc22_audit"][c.key] = (
                proposal if approved.get(direction, False)
                else c.original
            )

            result["svc22_max"][c.key] = _maximum(c, q)

    return result


if __name__ == "__main__":

    class TestServices22(unittest.TestCase):

        @staticmethod
        def data():
            keys = np.repeat(np.arange(12).astype(str), 3)
            raw = np.tile(["800", "800", "1 200"], 12)
            amount = np.tile([800.0, 800.0, 1200.0], 12)
            confidence = np.tile([0.06, 0.12, 0.94], 12)

            p = np.repeat(confidence[:, None], 4, axis=1)
            enc = np.repeat(confidence[:, None], 6, axis=1)
            flags = np.zeros((len(keys), 31))
            flags[2::3, _KEYS.index("live_bid")] = 1

            fold = np.repeat(
                [0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 5], 3
            )
            y = (amount == 1200).astype(int)

            # Five fully observed negative chats.
            for k in range(5, 10):
                selected = keys == str(k)
                y[selected] = 0
                p[selected] = 0.08
                enc[selected] = 0.08
                flags[selected] = 0

            y[fold == 5] = -1
            base = {str(k): _NONE for k in range(12)}
            cats = np.full(len(keys), "Services", dtype=object)

            return (
                base, (keys, raw, amount, p), np.arange(len(keys)),
                cats, fold, y, enc, flags,
            )

        def test_api_and_exact_literals(self):
            args = self.data()
            result = policies(*args)
            self.assertEqual(set(result), set(_NAMES))

            for mapping in result.values():
                self.assertEqual(set(mapping), set(args[0]))
                self.assertTrue(
                    all(v in (_NONE, "800", "1 200")
                        for v in mapping.values())
                )

            self.assertEqual(result["svc22_vote"]["10"], "1 200")
            self.assertEqual(result["svc22_stable"]["10"], "1 200")
            self.assertEqual(result["svc22_max"]["10"], "1 200")
            self.assertEqual(args[0]["10"], _NONE)

        def test_boundary_and_nonservices(self):
            args = self.data()
            base, full, _, cats, *_ = args

            base["10"] = "1 200 руб."
            base["11"] = "800"
            cats[full[0] == "11"] = "Goods"
            cats[full[0] == "0"] = "Услуги"

            result = policies(*args)
            for mapping in result.values():
                self.assertEqual(mapping["10"], "1 200 руб.")
                self.assertEqual(mapping["11"], "800")

            self.assertEqual(result["svc22_vote"]["0"], "1 200")

        def test_fold_five_labels_never_used(self):
            args = list(self.data())
            before = policies(*args)

            args[5] = args[5].copy()
            args[5][args[4] == 5] = 1

            self.assertEqual(before, policies(*args))

        def test_destination_fold_exclusion(self):
            args = list(self.data())
            before = policies(*args)

            args[5] = args[5].copy()
            mask = args[4] == 2
            args[5][mask] = 1 - args[5][mask]
            after = policies(*args)

            destination_keys = set(args[1][0][args[2][mask]])

            for name in _NAMES:
                for key in destination_keys:
                    self.assertEqual(before[name][key], after[name][key])

        def test_duplicate_occurrences_do_not_add_weight(self):
            args = list(self.data())
            before = policies(*args)

            # Duplicate a complete occurrence several times in idx.
            take = np.r_[np.arange(len(args[2])), [2, 2, 2, 2, 2]]

            for position in (2, 3, 4, 5, 6, 7):
                args[position] = args[position][take]

            after = policies(*args)
            self.assertEqual(before, after)

            chats = _build(*args)
            c = next(c for c in chats if c.key == "0")
            self.assertEqual(c.words, ("800", "1 200"))
            np.testing.assert_array_equal(c.target, [0, 1])

        def test_permutation_of_aligned_rows(self):
            args = list(self.data())
            before = policies(*args)

            permutation = np.random.default_rng(22).permutation(
                len(args[2])
            )
            for position in (2, 3, 4, 5, 6, 7):
                args[position] = args[position][permutation]

            self.assertEqual(before, policies(*args))

        def test_coherent_witness_context(self):
            args = self.data()
            flags = args[7]

            # A weak historical mention must not contaminate the stronger
            # occurrence of the same literal.
            flags[0, _KEYS.index("already_paid")] = 1
            flags[1, _KEYS.index("client_payment")] = 1

            c = next(c for c in _build(*args) if c.key == "0")
            self.assertFalse(c.bad[0])
            self.assertTrue(c.live[0])

        def test_joint_models_are_one_family(self):
            p = np.full((1, 4), 0.10)
            enc = np.array([[0.99, 0.10, 0.10, 0.10, 0.99, 0.99]])
            votes = _families(p, enc)

            self.assertEqual(votes.shape, (1, 5))
            self.assertEqual(np.count_nonzero(votes >= 0.50), 1)

        def test_censored_chat_not_negative(self):
            args = self.data()
            args[5][0] = -1

            c = next(c for c in _build(*args) if c.key == "0")
            self.assertIsNone(c.target)

            with self.assertRaises(ValueError):
                _utility(c, "1 200")

        def test_choice_normalization(self):
            c = _build(*self.data())[0]
            q = _predict(c, np.zeros((4, len(_RIDGE))))

            self.assertEqual(q.shape, (4, 2))
            self.assertTrue(np.all(q.sum(axis=1) < 1))
            self.assertTrue(np.all(q > 0))
            np.testing.assert_allclose(q[0], q[3])

        def test_fold_disagreement_blocks_edit(self):
            c = _build(*self.data())[0]
            q = np.array([
                [0.02, 0.90],
                [0.03, 0.88],
                [0.04, 0.42],
            ])
            self.assertEqual(_edit(c, q, "stable"), _NONE)

            q[-1, 1] = 0.85
            self.assertEqual(_edit(c, q, "stable"), "1 200")

        def test_same_amount_boundary_protection(self):
            args = self.data()
            args[0]["0"] = "800"
            args[1][2][2] = 800.0

            c = next(c for c in _build(*args) if c.key == "0")
            q = np.array([[0.02, 0.94]])

            self.assertTrue(_same_boundary(c, 1))
            self.assertEqual(_edit(c, q, "stable"), "800")
            self.assertEqual(_maximum(c, q), "800")

        def test_maximum_requires_buyer_evidence(self):
            args = self.data()
            args[0]["0"] = "800"
            args[1][3][:3] = 0.90
            args[6][:3] = 0.90
            args[7][:3, _KEYS.index("live_bid")] = 1

            c = next(c for c in _build(*args) if c.key == "0")
            q = np.array([[0.48, 0.46], [0.46, 0.49]])

            self.assertEqual(_maximum(c, q), "1 200")

            args[7][2, _KEYS.index("worker_offer")] = 1
            c = next(c for c in _build(*args) if c.key == "0")
            self.assertEqual(_maximum(c, q), "800")

        def test_none_rejection_protects_live_bid(self):
            args = self.data()
            args[0]["5"] = "800"

            c = next(c for c in _build(*args) if c.key == "5")
            q = np.array([[0.08, 0.08], [0.09, 0.07]])

            self.assertEqual(_edit(c, q, "stable"), _NONE)

            c.live[c.old] = True
            self.assertEqual(_edit(c, q, "stable"), "800")

        def test_audit_utility(self):
            args = self.data()
            records = _build(*args)

            positive = next(c for c in records if c.key == "0")
            negative = next(c for c in records if c.key == "5")

            self.assertAlmostEqual(_utility(positive, "1 200"), 0.57)
            self.assertAlmostEqual(_utility(negative, "1 200"), -0.43)

            positive.old = 1
            negative.old = 1
            self.assertAlmostEqual(_utility(positive, _NONE), -0.66)
            self.assertAlmostEqual(_utility(negative, _NONE), 0.34)

        def test_audit_fold_stability(self):
            self.assertTrue(_approved([[0.57] * 4 for _ in range(4)]))
            self.assertFalse(_approved([
                [0.57] * 20,
                [-0.43] * 2,
                [-0.43] * 2,
                [-0.43] * 2,
            ]))
            self.assertFalse(_approved([[0.57], [0.57], [0.57]]))

        def test_extra_flag_is_ignored(self):
            args = list(self.data())
            before = policies(*args)

            args[7][:, 30] = 1
            self.assertEqual(before, policies(*args))

            args[7] = args[7][:, :30]
            self.assertEqual(before, policies(*args))

        def test_mixed_chat_fold_rejected(self):
            args = self.data()
            args[4][0] = 3

            with self.assertRaises(ValueError):
                policies(*args)

        def test_no_services(self):
            args = self.data()
            args[3][:] = "Transport"

            result = policies(*args)
            for mapping in result.values():
                self.assertEqual(mapping, args[0])
                self.assertIsNot(mapping, args[0])

        def test_all_censored_fallback(self):
            args = self.data()
            args[5][:] = -1

            result = policies(*args)
            self.assertEqual(result["svc22_audit"], args[0])
            self.assertEqual(result["svc22_vote"]["10"], "1 200")
            self.assertEqual(result["svc22_stable"]["10"], "1 200")

    unittest.main()
