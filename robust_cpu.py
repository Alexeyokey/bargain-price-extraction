import numpy as np
from pipeline import datasets, splits
from selection import load

GRID = np.arange(150, 751, 25) / 1000
VERT = ["Goods", "Realty", "Services", "Transport"]
W = [0.5, 0.5]


def counts(rows, fold):
    keys, raw, _, probs = load([str(fold)], ["lr42", "cat42"])
    best = {}

    for k, s, p in zip(keys, raw, probs @ W):
        if k in rows and (k not in best or p > best[k][0]):
            best[k] = (p, str(s))

    result = []
    for v in VERT:
        records = [
            (*best.get(k, (-np.inf, "NONE")), r["target"])
            for k, r in rows.items() if r["vertical"] == v
        ]
        score = np.array([x[0] for x in records])
        pos = np.array([x[2] != "NONE" for x in records])
        hit = np.array([x[1] == x[2] for x in records]) & pos
        pred = score[:, None] >= GRID

        result.append(np.stack([
            pred[hit].sum(0),
            pred[pos].sum(0) + pos.sum(),
            pred[~pos].sum(0),
        ]))
    return np.array(result)


def f1(c, q):
    tp, positive_cost, negative_cost = np.moveaxis(c, 1, 0)
    return 2 * q * tp / np.maximum(
        q * positive_cost + negative_cost, 1
    )


def select(c):
    scores = np.stack([f1(c, q) for q in (1., 0.5)])
    regret = scores.max(axis=2, keepdims=True) - scores
    return scores[0].argmax(1), regret.max(0).argmin(1)


def evaluate(c, idx, q):
    return f1(c, q)[np.arange(len(VERT)), idx]


if __name__ == "__main__":
    train, val, _ = datasets()
    folds = np.stack([
        counts(rows, i) for i, (_, rows) in enumerate(splits(train))
    ])
    total = folds.sum(0)

    for q in (1., 0.5):
        results = []
        for held in folds:
            ordinary, robust = select(total - held)
            results.append([
                evaluate(held, idx, q).mean()
                for idx in (ordinary, robust)
            ])

        a, b = np.array(results).T
        print("OOF q =", q, "ordinary", a.mean(), "robust", b.mean(),
              "delta", (b - a).mean(), "folds", np.round(b - a, 5))

    ordinary, robust = select(total)
    validation = counts(val, "final")

    for name, idx in [("ordinary", ordinary), ("robust", robust)]:
        score = evaluate(validation, idx, 1.)
        print(name, dict(zip(VERT, GRID[idx])))
        print("Validation", np.round(score, 6), "Macro", score.mean())