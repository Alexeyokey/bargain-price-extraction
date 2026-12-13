import re

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression


_UNIT = re.compile(r"₽|руб|р\.?(?!\w)|тыс|[кk](?!\w)|млн|миллион|\$|€", re.I)


def _features(rows, data):
    keys, raw, values, probs = data
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)

    ids, picks, features = [], [], []
    for key, idx in groups.items():
        p = probs[idx]
        scores = p.mean(axis=1)
        j = int(scores.argmax())
        i = idx[j]
        peak = float(scores[j])
        gap = peak - (float(np.partition(scores, -2)[-2]) if len(idx) > 1 else 0.0)
        agreement = float((p.argmax(axis=0) == j).mean())
        unit = int(bool(_UNIT.search(str(raw[i]))))
        is_max = int(values[i] == np.max(values[idx]))
        category = str(rows[key]["vertical"])

        f = {
            "peak": peak,
            "gap": gap,
            "lr": float(p[j, 0]),
            "cat": float(p[j, 1]),
            "nn": float(p[j, 2]),
            "count": float(np.log1p(len(idx))),
            "single": int(len(idx) == 1),
            "agreement": agreement,
            "unit": unit,
            "max": is_max,
            "peak_agreement": peak * agreement,
            "peak_unit": peak * unit,
            "peak_max": peak * is_max,
            "vertical": category,
            "vertical_peak=" + category: peak,
            "vertical_gap=" + category: gap,
        }
        ids.append(key)
        picks.append(str(raw[i]))
        features.append(f)

    return ids, picks, features


def calibrated(train_rows, train_data, eval_rows, eval_data):
    result = {key: "NONE" for key in eval_rows}
    train_ids, train_picks, train_x = _features(train_rows, train_data)
    eval_ids, eval_picks, eval_x = _features(eval_rows, eval_data)
    if not train_x or not eval_x:
        return result

    y = np.array([
        int(pick == str(train_rows[key]["target"]))
        for key, pick in zip(train_ids, train_picks)
    ])

    if np.unique(y).size == 1:
        confidence = np.full(len(eval_x), y[0], dtype=float)
    else:
        vectorizer = DictVectorizer()
        model = LogisticRegression(C=1.0, max_iter=1000)
        model.fit(vectorizer.fit_transform(train_x), y)
        confidence = model.predict_proba(vectorizer.transform(eval_x))[:, 1]

    for key, pick, prob in zip(eval_ids, eval_picks, confidence):
        if prob >= 0.4:
            result[key] = pick
    return result