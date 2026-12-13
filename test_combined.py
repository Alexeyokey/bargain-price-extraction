import json
import unittest
from collections.abc import Mapping

import numpy as np
import combined


class Blind(Mapping):
    def __init__(self, row):
        self.row = dict(row, target="ловушка", target_price="ловушка")

    def __getitem__(self, key):
        if key not in ("payload", "vertical"):
            raise AssertionError(f"Утечка разметки: {key}")
        return self.row[key]

    def __iter__(self):
        return iter(self.row)

    def __len__(self):
        return len(self.row)


def chat(*texts):
    messages = [{"side": bool(i % 2), "text": t} for i, t in enumerate(texts)]
    return {"vertical": "Goods", "payload": json.dumps(messages, ensure_ascii=False)}


def cache(records):
    keys, raw, values, scores = zip(*records)
    return (np.array(keys), np.array(raw), np.array(values, float),
            np.repeat(np.array(scores, float)[:, None], 4, axis=1))


def candidates(k, n, p=.9):
    return [(k, "500 ₽", 500, .6), (k, "600 ₽", 600, .5), (k, str(n), n, p)]


class CombinedTest(unittest.TestCase):
    def test_pipeline(self):
        train, records, base = {}, [], {}
        for i in range(24):
            k, n = str(i), 700 + i
            train[k] = dict(chat("500 ₽ или 600 ₽", "Нет", f"Дам {n}"), target=str(n))
            records.extend(candidates(k, n))
            base[k] = "500 ₽"
            price = f"{n}\u202fжетонов"
            train["s" + k] = dict(chat(f"Дам {price}"), target=price)
            base["s" + k] = str(n)
        model = combined.fit(train, cache(records), base)
        price = "780\u202fжетонов"
        offer = chat("500 ₽ или 600 ₽", "Нет", f"Дам {price}")
        rows = {"я": offer, "none": offer, "weak": offer,
                "seller": chat("500 ₽", f"Дам {price}")}
        pred = {"extra": "999", "seller": "500 ₽", "weak": "500 ₽",
                "none": "NONE", "я": "500 ₽"}
        saved = pred.copy()
        # Both rivals must be unsupported. A third weak offer does not
        # disqualify an independently strong alternative.
        weak = [("weak","500 ₽",500,.6), ("weak","600 ₽",600,.2), ("weak","780",780,.01)]
        data = cache(weak + candidates("none", 780)
                     + candidates("я", 780) + [("seller", "500 ₽", 500, .6),
                                                ("seller", "780", 780, .99)])
        blind = {k: Blind(r) for k, r in rows.items()}
        ranked = combined.rank_safe.apply(model[0], blind, data, pred)
        self.assertEqual(ranked["я"], "780")
        result = combined.apply(model, blind, data, pred)
        self.assertEqual(result, {"я": price, "none": "NONE",
                                  "weak": "500 ₽", "seller": "500 ₽"})
        self.assertEqual(list(result), list(rows))
        self.assertEqual(pred, saved)
        self.assertEqual(combined.apply(model, rows, data, pred), result)
        for k, value in result.items():
            if value != "NONE":
                messages = json.loads(rows[k]["payload"])
                self.assertTrue(any(m["side"] is False and value in m["text"]
                                    for m in messages))


if __name__ == "__main__":
    unittest.main()
