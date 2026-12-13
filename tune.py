import numpy as np


def tune(gold, keys, raw, values, probs):
    keys, raw = np.asarray(keys), np.asarray(raw)
    probs = np.asarray(probs, dtype=float)
    n, m = probs.shape
    thresholds = np.arange(150, 751, 25) / 1000

    verticals = list(dict.fromkeys(g["vertical"] for g in gold.values()))
    vid = {v: i for i, v in enumerate(verticals)}
    positives = np.zeros(len(verticals), dtype=np.int64)
    for g in gold.values():
        if g.get("target") not in (None, "NONE"):
            positives[vid[g["vertical"]]] += 1

    if not n:
        return [1.0] + [0.0] * (m - 1), dict.fromkeys(verticals, 0.15)

    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    lengths = np.diff(np.r_[starts, n])
    chats = [gold[k] for k in keys[starts]]
    groups = np.array([vid[g["vertical"]] for g in chats])
    targets = np.array([g.get("target") for g in chats], dtype=object)
    positive = targets != "NONE"
    correct = (raw == np.repeat(targets, lengths)) & np.repeat(positive, lengths)
    indices = np.arange(n)
    subsets = [np.flatnonzero(groups == i) for i in range(len(verticals))]

    grid = np.indices((11,) * (m - 1)).reshape(m - 1, -1).T if m > 1 else np.empty((1, 0), int)
    grid = grid[grid.sum(axis=1) <= 10]
    grid = np.c_[grid, 10 - grid.sum(axis=1)] / 10

    best_score = -1.0
    for weights in grid:
        scores = probs @ weights
        maxima = np.maximum.reduceat(scores, starts)
        winners = np.minimum.reduceat(
            np.where(scores == np.repeat(maxima, lengths), indices, n), starts
        )
        hits = correct[winners]
        score = 0.0
        chosen = {}

        for i, subset in enumerate(subsets):
            s = maxima[subset]
            h = s[hits[subset]]
            predicted = s.size - np.searchsorted(np.sort(s), thresholds)
            tp = h.size - np.searchsorted(np.sort(h), thresholds)
            f1 = 2.0 * tp / np.maximum(predicted + positives[i], 1)
            j = f1.argmax()
            score += f1[j]
            chosen[verticals[i]] = float(thresholds[j])

        if score > best_score:
            best_score = score
            best_weights = weights.tolist()
            best_thresholds = chosen

    return best_weights, best_thresholds
