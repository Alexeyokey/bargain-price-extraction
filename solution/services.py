import numpy as np

from pipeline import datasets, splits, examples, pattern, cat
from selection import load, choose, metric


def services(rows):
    return {k: v for k, v in rows.items() if v["vertical"] == "Services"}


def predict(rows, data):
    keys, raw, values, probs = data
    mask = np.isin(keys, list(rows)) & (probs[:, 0] >= 0.4)
    return choose(rows, (keys[mask], raw[mask], values[mask], probs[mask]), [1], {})


def main():
    train, _, _ = datasets()
    combined, shared, specialist = {}, {}, {}

    for i, (a, b) in enumerate(splits(train)):
        regex = pattern(a)
        a, b = services(a), services(b)
        tr = list(examples(a, regex, True))
        dev = list(examples(b, regex, True))
        labels = np.array([r[1] == a[r[0]]["target"] for r in tr], dtype=int)
        probs = np.asarray(cat(tr, dev, labels)).reshape(-1, 1)
        data = (
            np.array([r[0] for r in dev]),
            np.array([r[1] for r in dev]),
            np.array([r[2] for r in dev]),
            probs,
        )

        p_shared = predict(b, load([i], ["cat42"]))
        p_specialist = predict(b, data)
        print(f"Fold {i} shared     ", metric(b, p_shared))
        print(f"Fold {i} specialist ", metric(b, p_specialist))

        combined.update(b)
        shared.update(p_shared)
        specialist.update(p_specialist)

    print("Combined shared     ", metric(combined, shared))
    print("Combined specialist ", metric(combined, specialist))


if __name__ == "__main__":
    main()
