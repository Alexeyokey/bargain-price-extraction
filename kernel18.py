import numpy as np
import service22 as svc
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
NONE="NONE"
def require(ok,message):
    if not ok: raise ValueError(message)
SEED = 290017
BOOTSTRAP_N = 20000

MIN_DELTA = 0.002
MIN_FOLDS = 4
TARGET = 0.900

ADD_P = 0.50
DROP_P = 0.30
FAMILY_P = 0.45
MIN_FAMILIES = 3

FEATURES = (
    "presence28_logit",
    "pooled",
    "pooled_margin",
    "hard23_clean23_median",
    "family_range",
    "live",
    "reply",
    "bad",
    "echo",
    "distinct_prices",
)


def coherent_witnesses(full, idx, cats, enc, flags):
    """
    Восстановить индекс именно того упоминания, которое выбрал _build.

    Индекс нужен только для присоединения hard23 и clean23.
    Основные признаки и решение о кандидате берутся из _build.

    Индивидуальные максимумы разных моделей не используются.
    """
    keys, raw, _, probs = map(np.asarray, full)
    idx = np.asarray(idx, dtype=np.int64)
    enc = np.asarray(enc, dtype=np.float64)
    flags = np.asarray(flags, dtype=np.float64)

    a = np.flatnonzero([
        str(category).strip().casefold() in ("services", "услуги")
        for category in cats
    ])

    require(len(a) > 0, "No Services candidate rows")

    a = a[np.argsort(idx[a], kind="stable")]
    ii = idx[a]

    p = np.asarray(probs[ii], dtype=np.float64)
    e = enc[a]
    s = flags[a, :len(svc._KEYS)]

    require(
        all(np.isfinite(z).all() for z in (p, e, s)),
        "Nonfinite witness inputs",
    )

    family = svc._families(
        np.clip(p, 0, 1),
        np.clip(e, 0, 1),
    )

    require(family.shape == (len(a), 5), "Unexpected family count")

    pooled = (
        0.75 * family.mean(axis=1)
        + 0.25 * np.median(family, axis=1)
    )

    clipped = np.clip(pooled, 0.005, 0.995)
    logit = np.log(clipped) - np.log1p(-clipped)

    live, reply, bad, echo, total = svc._signals(s)

    witness = (
        logit
        + 0.20 * live
        + 0.10 * reply
        - 0.55 * bad
        - 0.35 * echo
        + 0.08 * total
    )

    best = {}

    for j, source in enumerate(a):
        word = str(raw[ii[j]])

        if not word or word == NONE:
            continue

        pair = (str(keys[ii[j]]), word)

        rank = (
            float(witness[j]),
            float(pooled[j]),
            int(live[j]),
            -int(bad[j]),
            -int(ii[j]),
        )

        previous = best.get(pair)

        if previous is None or rank > previous[0]:
            best[pair] = (
                rank,
                int(source),
                family[j].copy(),
                float(pooled[j]),
                (
                    bool(live[j]),
                    bool(reply[j]),
                    bool(bad[j]),
                    bool(echo[j]),
                ),
            )

    return best


def chosen_index(chat):
    """
    Положительный v17 сохраняет свою строку для оценки.

    Для NONE используется тот же фиксированный prior и порядок
    разрешения равенств, что в svc22_vote.
    """
    if chat.old >= 0:
        return int(chat.old)

    q = svc._sigmoid(chat.offset)[None, :]
    return int(svc._winner(chat, q))


def make_features(chat, j, presence, witnesses, hard, clean):
    """Один согласованный контекст и один вектор на диалог."""
    pair = (chat.key, chat.words[j])
    require(pair in witnesses, "Missing coherent witness")

    _, source, family, pooled, signals = witnesses[pair]

    require(
        np.allclose(family, chat.votes[j], atol=1e-12, rtol=0),
        "Witness family mismatch",
    )
    require(
        abs(pooled - float(chat.pooled[j])) <= 1e-12,
        "Witness pooled mismatch",
    )

    expected = (
        bool(chat.live[j]),
        bool(chat.reply[j]),
        bool(chat.bad[j]),
        bool(chat.echo[j]),
    )

    require(signals == expected, "Witness flag mismatch")

    p = float(np.clip(presence, 1e-5, 1 - 1e-5))
    presence_logit = np.log(p) - np.log1p(-p)

    rivals = np.arange(len(chat.words)) != j
    rival = float(np.max(chat.pooled[rivals], initial=0.0))

    auxiliary = float(np.median([hard[source], clean[source]]))

    amounts = chat.amount[chat.amount > 0]
    distinct_prices = len(np.unique(amounts))

    x = np.asarray([
        presence_logit,
        chat.pooled[j],
        chat.pooled[j] - rival,
        auxiliary,
        np.ptp(chat.votes[j]),
        chat.live[j],
        chat.reply[j],
        chat.bad[j],
        chat.echo[j],
        distinct_prices,
    ], dtype=np.float64)

    require(x.shape == (len(FEATURES),), "Feature count mismatch")
    require(np.isfinite(x).all(), "Nonfinite calibration features")

    return x


def build_examples(
    tr, vote, full, idx, cats, fold, mask, enc, flags,
    keys, presence_folds, raw_presence, hard, clean,
):
    """
    Сформировать по одному примеру на покрытый кандидатами диалог.

    target = -1 исключает строку из обучения.
    Предсказания для таких строк всё равно вычисляются, чтобы
    OOF-оценка и применение политики не зависели от покрытия gold.
    """
    key_map = {str(k): k for k in keys}
    require(len(key_map) == len(keys), "String key collision")

    presence = {
        str(k): (int(f), float(p))
        for k, f, p in zip(keys, presence_folds, raw_presence)
    }

    base_for_build = {str(k): vote[k] for k in keys}

    records = svc._build(
        base_for_build,
        full,
        idx,
        cats,
        fold,
        mask,
        enc,
        flags,
    )

    witnesses = coherent_witnesses(full, idx, cats, enc, flags)

    records = sorted(records, key=lambda c: c.key)

    require(len(records) > 0, "No calibration records")
    require(
        len({c.key for c in records}) == len(records),
        "Duplicate calibration dialogue",
    )

    examples = []
    features = []
    targets = []
    folds = []

    for c in records:
        require(c.key in key_map, "Unknown Services dialogue")

        k = key_map[c.key]
        f, presence_probability = presence[c.key]

        require(c.fold == f, "Presence/candidate fold mismatch")
        require(c.original == vote[k], "Incorrect v17 literal alignment")
        require((k in tr) == (f < 5), "Training split mismatch")

        j = chosen_index(c)
        word = c.words[j]

        require(word and word != NONE, "Invalid selected literal")

        if vote[k] != NONE:
            require(word == vote[k], "Positive v17 candidate changed")

        x = make_features(
            c, j, presence_probability, witnesses, hard, clean
        )

        target = -1

        # Only actual training labels may enter the calibrator.
        if f < 5 and c.target is not None:
            gold = tr[k]["target"]

            # Positive answers missing from the literal set must never
            # become artificial negative training examples.
            if gold == NONE or gold in c.words:
                target = int(word == gold)

        examples.append((k, c, j))
        features.append(x)
        targets.append(target)
        folds.append(f)

    x = np.vstack(features)
    y = np.asarray(targets, dtype=np.int8)
    f = np.asarray(folds, dtype=np.int8)

    require(np.isin(y, (-1, 0, 1)).all(), "Invalid exact labels")
    require(np.all(y[f == 5] == -1), "Held-out labels exposed")
    require(set(f.tolist()) == set(range(6)), "Missing example fold")

    coverage = dict(
        services_dialogues=len(keys),
        scored_dialogues=len(examples),
        untouched_without_record=len(keys) - len(examples),
        eligible_training=int(np.sum(y >= 0)),
        excluded_training=int(np.sum((f < 5) & (y < 0))),
        training_exact_hits=int(np.sum(y == 1)),
        application_rows=int(np.sum(f == 5)),
    )

    print("Calibration coverage", coverage, flush=True)

    return examples, x, y, f, coverage


def crossfit_exact(x, y, folds):
    """
    Пять честных OOF-применений и одно применение ко всему fold 5.

    Для validation/test обучаемся на всех доступных OOF-примерах.
    Параметры, масштабы признаков и пороги фиксированы заранее.
    """
    require(x.shape == (len(y), len(FEATURES)), "Invalid design matrix")
    require(len(folds) == len(y), "Calibration fold length mismatch")

    out = np.full(len(y), np.nan, dtype=np.float64)
    assigned = np.zeros(len(y), dtype=np.int8)
    fits = {}

    for destination in range(6):
        train = (
            (folds < 5)
            & (folds != destination)
            & (y >= 0)
        )
        apply = folds == destination

        require(not np.any(train & apply), "Calibration fold overlap")
        require(np.all(folds[train] < 5), "Held-out training leakage")
        require(set(y[train].tolist()) == {0, 1}, "Missing training class")
        require(apply.any(), "Empty application fold")

        expected_folds = set(range(5)) - {destination}

        require(
            set(folds[train].tolist()) == expected_folds,
            "Incomplete calibration training folds",
        )

        model = LogisticRegression(
            C=0.1,
            class_weight=None,
            solver="lbfgs",
            fit_intercept=True,
            max_iter=1000,
            tol=1e-9,
            random_state=SEED,
        )

        model.fit(x[train], y[train])

        require(
            np.array_equal(model.classes_, [0, 1]),
            "Unexpected calibration classes",
        )
        require(
            int(model.n_iter_[0]) < model.max_iter,
            "Calibration failed to converge",
        )
        require(
            np.isfinite(model.coef_).all()
            and np.isfinite(model.intercept_).all(),
            "Invalid calibration coefficients",
        )

        out[apply] = model.predict_proba(x[apply])[:, 1]
        assigned[apply] += 1

        fits[str(destination)] = dict(
            training_folds=sorted(expected_folds),
            training_rows=int(train.sum()),
            training_hits=int(y[train].sum()),
            application_rows=int(apply.sum()),
            intercept=float(model.intercept_[0]),
            coefficients={
                name: float(value)
                for name, value in zip(FEATURES, model.coef_[0])
            },
            iterations=int(model.n_iter_[0]),
        )

    require(np.all(assigned == 1), "Incomplete cross-fitting")
    require(np.isfinite(out).all(), "Nonfinite calibrated probabilities")
    require(((out >= 0) & (out <= 1)).all(), "Invalid probabilities")

    return out, fits


def apply_policy(rows, base, vote, examples, probabilities):
    """Применить единственную заранее определённую политику."""
    require(len(examples) == len(probabilities), "Prediction misalignment")

    pred = vote.copy()

    stats = {
        str(f): dict(
            scored=0,
            add=0,
            drop=0,
            blocked_support=0,
            blocked_context=0,
            protected_live_reply=0,
            blocked_v16_swap=0,
        )
        for f in range(6)
    }

    for (k, c, j), probability in zip(examples, probabilities):
        old = vote[k]
        word = c.words[j]
        counter = stats[str(c.fold)]
        counter["scored"] += 1

        if old == NONE:
            if probability < ADD_P:
                continue

            support = int(np.count_nonzero(c.votes[j] >= FAMILY_P))

            if support < MIN_FAMILIES:
                counter["blocked_support"] += 1
                continue

            if c.bad[j] or c.echo[j]:
                counter["blocked_context"] += 1
                continue

            # Preserve the fuse26 safeguard against an indirect swap
            # through a v17 deletion of a positive v16 answer.
            if base[k] != NONE and base[k] != word:
                counter["blocked_v16_swap"] += 1
                continue

            pred[k] = word
            counter["add"] += 1

        else:
            require(word == old, "Attempted positive candidate substitution")

            if probability > DROP_P:
                continue

            if c.live[j] or c.reply[j]:
                counter["protected_live_reply"] += 1
                continue

            pred[k] = NONE
            counter["drop"] += 1

    require(set(pred) == set(vote) == set(rows), "Prediction key mismatch")

    supported = {
        k: c.words[j]
        for k, c, j in examples
    }

    for k, new in pred.items():
        old = vote[k]

        if rows[k]["vertical"] != "Services":
            require(new == old == base[k], "Changed another category")
            continue

        if new == old:
            continue

        require(k in supported, "Edited a dialogue without evidence")
        require(old == NONE or new == NONE, "Price-to-price swap")
        require(isinstance(new, str), "Non-string prediction")

        if new != NONE:
            require(new == supported[k], "Unsupported exact literal")
            require(
                base[k] == NONE or base[k] == new,
                "Indirect price-to-price swap",
            )

    return pred, stats


