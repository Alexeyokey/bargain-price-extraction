import numpy as np


def _outcome(target, prediction):
    if target == prediction:
        return 0 if target == "NONE" else 1
    if target == "NONE":
        return 2
    if prediction == "NONE":
        return 3
    return 4


def _metrics(counts):
    tp = counts[..., 1]
    fp = counts[..., 2] + counts[..., 4]
    fn = counts[..., 3] + counts[..., 4]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / np.maximum(tp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return f1, precision, recall


def report(gold, pred):
    groups = {}
    for chat_id, row in gold.items():
        vertical = row["vertical"]
        if vertical not in groups:
            groups[vertical] = np.zeros(5, dtype=np.int64)
        groups[vertical][_outcome(row["target"], pred[chat_id])] += 1

    scores = []
    print("Vertical\tN\tTP\tFP\tFN\tF1\tPrecision\tRecall")
    for vertical in sorted(groups):
        counts = groups[vertical]
        f1, precision, recall = _metrics(counts)
        scores.append(f1)
        print(
            f"{vertical}\t{counts.sum()}\t{counts[1]}\t"
            f"{counts[2] + counts[4]}\t{counts[3] + counts[4]}\t"
            f"{f1:.6f}\t{precision:.6f}\t{recall:.6f}"
        )

    macro = float(np.mean(scores))
    print(f"Macro exact non-NONE F1: {macro:.6f}")
    return macro


def paired(gold, base, trial):
    groups = {}
    for chat_id, row in gold.items():
        vertical = row["vertical"]
        if vertical not in groups:
            groups[vertical] = np.zeros(25, dtype=np.int64)
        target = row["target"]
        i = _outcome(target, base[chat_id])
        j = _outcome(target, trial[chat_id])
        groups[vertical][5 * i + j] += 1

    rng = np.random.default_rng(42)
    deltas = np.zeros(5000)
    for vertical in sorted(groups):
        counts = groups[vertical]
        n = int(counts.sum())
        draws = rng.multinomial(n, counts / n, size=5000).reshape(-1, 5, 5)
        base_f1 = _metrics(draws.sum(axis=2))[0]
        trial_f1 = _metrics(draws.sum(axis=1))[0]
        deltas += trial_f1 - base_f1

    deltas /= len(groups)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return (float(low), float(high)), float(np.mean(deltas > 0))