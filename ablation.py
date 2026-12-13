from pipeline import datasets, splits, examples, pattern
from selection import choose, metric
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder


def coverage(name, rows, records):
    gold = {k for k, v in rows.items() if v["target"] != "NONE"}
    hits = {r[0] for r in records if r[1] == rows[r[0]]["target"]} & gold
    print(name, "gold coverage", len(hits), "/", len(gold),
          f"{len(hits) / max(1, len(gold)):.4f}")


def main():
    train, val, test = datasets()
    a, b = next(splits(train))
    regex = pattern(a)
    A = list(examples(a, regex, True))
    B = list(examples(b, regex, True))
    coverage("train", a, A)
    coverage("dev", b, B)

    y = np.array([r[1] == a[r[0]]["target"] for r in A], dtype=int)
    keys, raw, values = (np.array([r[i] for r in B]) for i in range(3))

    for name, context in [
        ("local", lambda r: r[4]),
        ("neighbors", lambda r: " ".join((r[5], r[4], r[6]))),
        ("full", lambda r: r[8].split(". ",1)[1]),
        ("full+category", lambda r: r[8].split(". ",1)[1]),
    ]:
        vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=6)
        X = vec.fit_transform(context(r) for r in A)
        Z = vec.transform(context(r) for r in B)

        if name == "full+category":
            enc = OneHotEncoder(handle_unknown="ignore")
            X = hstack([X, enc.fit_transform([[a[r[0]]["vertical"]] for r in A])])
            Z = hstack([Z, enc.transform([[b[r[0]]["vertical"]] for r in B])])

        model = LogisticRegression(C=8, solver="liblinear", max_iter=200)
        model.fit(X, y)
        probs = model.predict_proba(Z)[:, 1:2]
        data = (keys, raw, values, probs)
        pred = choose(b, data, [1], {})
        print(name, metric(b, pred))


if __name__ == "__main__":
    main()
