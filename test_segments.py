"""Проверки границ, изоляции разметки и повторных сообщений."""
import json
import unittest
from collections.abc import Mapping
from copy import deepcopy
import segments as s


class Blind(Mapping):
    def __init__(self, row):
        self.data = dict(row, target="запрещено", target_price="запрещено")

    def __getitem__(self, key):
        if key not in ("payload", "vertical"):
            raise AssertionError(f"Чтение закрытого поля {key!r}")
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


def chat(*texts):
    return {"vertical": "Goods", "payload": [{"side": False, "text": t} for t in texts]}


def offer(value):
    return f"Предложу {value}?"


def samples(start, unit="юаней"):
    rows = {}
    for n in range(start, start + 16):
        for suffix in ("\u202f₽", " €", " " + unit):
            amount = str(n) + suffix
            rows[str(len(rows) + start)] = dict(chat(offer(amount)), target=amount)
    return rows


class SegmentsTest(unittest.TestCase):
    def setUp(self):
        train = samples(100)
        saved = deepcopy(train)
        self.model = s.fit(train)
        self.assertEqual(train, saved)
        self.assertTrue(self.model["coef"])
        self.n = str(800 + len(train))
        self.price = self.n + "\u202f₽"

    def check(self, model, rows, base, expected):
        saved = deepcopy((model, rows, base))
        blind = {k: Blind(r) for k, r in rows.items()}
        actual = s.apply(model, blind, base)
        self.assertIsNot(actual, base)
        self.assertEqual(list(actual), list(rows))
        self.assertEqual(actual, expected)
        self.assertEqual(s.apply(model, rows, base), actual)
        self.assertEqual(s.apply(model, blind, actual), actual)
        encoded = {k: dict(r, payload=json.dumps(r["payload"])) for k, r in rows.items()}
        self.assertEqual(s.apply(model, encoded, base), actual)
        self.assertEqual((model, rows, base), saved)

    def test_boundaries(self):
        n, p = self.n, self.price
        good = offer(p)
        seller = chat(good)
        seller["payload"][0]["side"] = True
        cases = [
            (chat(good), n, p), (chat(good, good), n, p),
            (chat(good), p, p), (chat(good), "NONE", "NONE"),
            (chat(good, offer(n)), n, n), (chat(good, offer(n + " €")), n, n),
            (chat(offer("1" + p)), n, n), (chat(offer("XR" + p)), n, n),
            (chat(f"Длина {n} мм"), n, n), (seller, n, n),
            (chat(f"{n}\n₽"), n, n), (chat(f"{n}<br>₽"), n, n),
            (chat(f"<price={p}>"), n, n), (chat(n, "₽"), n, n),
            (chat(*([good] * 13)), n, n),
        ]
        rows = {str(i): r for i, (r, _, _) in enumerate(cases)}
        base = {str(i): b for i, (_, b, _) in reversed(list(enumerate(cases)))}
        expected = {str(i): e for i, (_, _, e) in enumerate(cases)}
        rows["missing"], expected["missing"], base["extra"] = chat(good), "NONE", n
        self.check(self.model, rows, base, expected)

    def test_fold_isolation_and_equivalence(self):
        self.assertEqual(self.model, s.fit(samples(400)))
        other = s.fit(samples(600, "тенге"))
        amount = self.n + " тенге"
        rows, base = {"held": chat(offer(amount))}, {"held": self.n}
        self.check(other, rows, base, {"held": amount})
        self.assertNotIn("тенге", self.model["affixes"])
        self.check(self.model, rows, base, base)

    def test_repeated_chat_is_one_vote(self):
        row = dict(chat(*([offer(self.price)] * 8)), target=self.price)
        model = s.fit({"one": row})
        self.assertEqual(max(model["fine"].values()), 1)
        self.check(model, {"x": chat(offer(self.price))}, {"x": self.n}, {"x": self.n})

    def test_invalid_side_is_not_buyer(self):
        row = chat(offer(self.price))
        row["payload"][0]["side"] = None
        self.assertEqual(s.apply(self.model, {"x": row}, {"x": self.n})["x"], self.n)
