"""test_rank_safe.py — запуск рядом с rank_safe.py: python test_rank_safe.py

Проверяем порядок кандидатов, числовые границы, повторы и пропуски.
"""

import json
import unittest
from itertools import combinations

import numpy as np

import rank_safe as rs


def chat(*texts):
    return {
        "vertical": "Goods",
        "payload": [
            {"side": bool(i % 2), "text": text}
            for i, text in enumerate(texts)
        ],
    }


def cache(*records):
    # Каждая запись содержит ключ, исходную строку, сумму и 4 вероятности.
    keys, raw, values, scores = zip(*records)
    matrix = np.array([np.broadcast_to(p, (4,)) for p in scores], float)
    return np.array(keys), np.array(raw), np.array(values, float), matrix


def nums(*values, key="x", p=.6):
    return [(key, str(v), v, p) for v in values]


PAIR = nums(100, 200)


class TestRankSafe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train = {
            str(i): dict(chat("100 или 200"), target="200")
            for i in range(16)
        }
        data = cache(*(r for k in train for r in nums(100, 200, key=k)))
        cls.model = rs.fit(train, data, dict.fromkeys(train, "100"))
        if cls.model is None:
            raise AssertionError("fit не создал модель на корректных парах")

    def rule(self, late=1., near=0., echo=0.):
        # Управляемые коэффициенты позволяют проверять точные пороги.
        model = np.zeros_like(self.model)
        model[4] = late          # late
        model[6] = near          # late * near
        model[16] = echo         # late * new.echo
        return model

    def pick(self, row, records=PAIR, base="100", model=None):
        if isinstance(row, str):
            row = chat(row)
        if model is None:
            model = self.rule()
        return rs.apply(model, {"x": row}, cache(*records), {"x": base})["x"]

    def test_fit_orientation_and_apply(self):
        row = chat("100 или 200")
        self.assertTrue(np.isfinite(self.model).all())
        self.assertEqual(self.pick(row, model=self.model), "200")
        self.assertEqual(self.pick(row, model=-self.model), "100")

        train = {"x": dict(row, target="100")}
        reverse = rs.fit(train, cache(*PAIR), {"x": "100"})
        self.assertIsNotNone(reverse)
        self.assertEqual(self.pick(row, model=reverse), "100")

    def test_pair_antisymmetry(self):
        row = chat("100 или 150", "Нет, минимум 180", "Дам 200")
        records = [
            ("x", "100", 100, [.1, .9, .8, .7]),
            ("x", "150", 150, [.8, .5, .7, .6]),
            ("x", "200", 200, [.9, .4, .6, .8]),
        ]
        _, options = next(rs._chats({"x": row}, cache(*records), {"x": "100"}))
        self.assertEqual(len(options), 3)
        for a, b in combinations(options, 2):
            with self.subTest(a=a.s, b=b.s):
                self.assertNotEqual(a.pos, b.pos)
                ab, ba = rs._pair(a, b), rs._pair(b, a)
                np.testing.assert_allclose(ab, -ba, atol=1e-12, rtol=0)
                self.assertAlmostEqual(ab @ self.model, -(ba @ self.model))

    def test_no_training_pairs(self):
        for target in ("NONE", "999"):
            train = {"x": dict(chat("100 или 200"), target=target)}
            self.assertIsNone(rs.fit(train, cache(*PAIR), {"x": "100"}))
        train = {"x": dict(chat("100 и 100"), target="100")}
        self.assertIsNone(rs.fit(train, cache(*nums(100, 100)), {"x": "100"}))

    def test_no_self_label_in_apply(self):
        row = chat("100 или 200")
        for target in (None, "100", "200", "NONE", "999"):
            with self.subTest(target=target):
                sample = row if target is None else dict(row, target=target)
                self.assertEqual(self.pick(sample, model=self.model), "200")

    def test_fit_ignores_keys_outside_train(self):
        train = {"x": dict(chat("100 или 200"), target="200")}
        pred = {"x": "100", "held": "200"}
        clean = rs.fit(train, cache(*PAIR), pred)
        extra = nums(100, 200, key="held", p=.99)
        mixed = rs.fit(train, cache(extra[0], *PAIR, extra[1]), pred)
        np.testing.assert_allclose(clean, mixed, atol=1e-12, rtol=0)

    def test_shuffled_keys_order_and_no_mutation(self):
        rows = {"z": chat("100 или 200"), "a": chat("200 или 100")}
        rows["a"]["payload"] = json.dumps(rows["a"]["payload"])
        pred = {"extra": "200", "a": "100", "z": "100"}
        original = pred.copy()
        a, z = nums(100, 200, key="a"), nums(100, 200, key="z")
        data = cache(*nums(100, 200, key="extra"), a[1], z[0], a[0], z[1])
        result = rs.apply(self.rule(), rows, data, pred)
        self.assertEqual(list(result.items()), [("z", "200"), ("a", "100")])
        self.assertEqual(pred, original)
        self.assertEqual(rs.apply(None, rows, data, pred), {"z": "100", "a": "100"})

    def test_none_missing_base_and_single_candidate(self):
        self.assertEqual(self.pick("100 или 200", base="NONE"), "NONE")
        self.assertEqual(self.pick("100 или 200", base="999"), "999")
        self.assertEqual(self.pick("100", nums(100)), "100")

    def test_seller_only_and_multiple_mentions(self):
        self.assertEqual(self.pick(chat("100", "Отдам за 200")), "100")
        self.assertEqual(self.pick(chat("100", "200", "Дам 200")), "200")
        self.assertEqual(self.pick(chat("100", "200 или 300", "150"),
                                   nums(100, 200, 300, 150)), "150")

    def test_duplicate_amount_and_offset(self):
        text = "<PHONE-200> 200, затем 1200, 100 или 200"
        weak = ("x", "200", 200, .55)
        strong = ("x", "200", 200, .85)
        self.assertEqual(self.pick(text, [weak, PAIR[0], strong]), "200")
        self.assertEqual(self.pick(text, [strong, PAIR[0], weak]), "100")
        # Число найденных упоминаний не совпадает с кэшем.
        self.assertEqual(self.pick(text, PAIR), "100")

    def test_duplicate_maxima_never_combined(self):
        # Оба упоминания по отдельности ниже порога 0.45.
        records = [
            PAIR[0],
            ("x", "200", 200, [.8, .8, .02, .02]),
            ("x", "200", 200, [.02, .02, .76, .76]),
        ]
        self.assertEqual(self.pick("100 или 200, тогда 200", records), "100")

    def test_safe_threshold_both_candidates(self):
        for p, q, expected in [
            (.45, .45, "200"),
            (.44999, .9, "100"),
            (.9, .44999, "100"),
        ]:
            with self.subTest(base=p, rival=q):
                records = nums(100, p=p) + nums(200, p=q)
                self.assertEqual(self.pick("100 или 200", records), expected)

    def test_margin_and_fourth_column(self):
        for score, expected in [(.84999, "100"), (.85, "200")]:
            self.assertEqual(self.pick("100 или 200", model=self.rule(score)),
                             expected)

        for fourth, score, expected in [
            (.30, .85, "200"),       # Разница ровно 0.45.
            (.29, 1.29999, "100"),
            (.29, 1.30, "200"),
        ]:
            records = nums(100, p=.75) + [
                ("x", "200", 200, [.8, .8, .8, fourth])
            ]
            self.assertEqual(self.pick("100 или 200", records,
                                       model=self.rule(score)), expected)

    def test_nonprice_candidates(self):
        for text, value in [
            ("100, нужно 200 кг", 200),
            ("100, приеду в 18", 18),
            ("100, скидка 20%", 20),
            ("100, нужно 200 шт", 200),
        ]:
            with self.subTest(text=text):
                self.assertEqual(self.pick(text, nums(100, value)), "100")

    def test_weak_or_bad_rival_can_veto(self):
        self.assertEqual(self.pick("100 или 200"), "200")
        for suffix, p in [("300", .10), ("300 кг", .90)]:
            records = PAIR + nums(300, p=p)
            self.assertEqual(self.pick("100 или 200, " + suffix, records), "100")

    def test_capital_russian_units_and_seller_echo(self):
        for raw, value in [
            ("20 ТЫС. РУБ.", 20_000),
            ("25К", 25_000),
            ("1,5 МЛН", 1_500_000),
            ("2 ЛЯМА", 2_000_000),
            ("35\u202f000 РУБ", 35_000),
        ]:
            with self.subTest(raw=raw):
                row = chat("100", "Минимум " + raw, "Дам " + raw)
                records = [PAIR[0], ("x", raw, value, .7)]
                self.assertEqual(self.pick(row, records,
                                           model=self.rule(0, echo=1)), raw)

    def test_edited_boundaries(self):
        text = "100$ или 200$"
        # Изменённая граница отсутствует среди исходных кандидатов.
        self.assertEqual(self.pick(text, base="100$"), "100$")
        self.assertEqual(self.pick(text), "200$")

    def test_text_order_and_tie(self):
        self.assertEqual(self.pick("200 или 100"), "100")
        self.assertEqual(self.pick("100 или 200", PAIR[::-1]), "200")
        self.assertEqual(self.pick("100 или 200", model=self.rule(0)), "100")

        # Оба соперника близки к базе, но далеки друг от друга.
        records = nums(200, 100, 400)
        for late, expected in [(0., "200"), (.35, "200"), (.35001, "400")]:
            model = self.rule(late, near=1.)
            self.assertEqual(self.pick("200, 100, 400", records, "200", model),
                             expected)

    def test_top_five_tie_abstains(self):
        text = "100, 200, 300, 400, 500, 600, 700"
        records = nums(100, 200, 300, 400, 500, 600, 700)
        self.assertEqual(self.pick(text, records), "100")
        self.assertEqual(self.pick(text, records[::-1]), "100")

    def test_thousand_scale_ambiguity(self):
        self.assertEqual(rs._gap(1000, 1), 0)
        self.assertLess(rs._gap(500, 1), 0)
        self.assertAlmostEqual(rs._gap(500, 1), -rs._gap(1, 500))

    def test_nan_must_not_authorize_replacement(self):
        # При NaN сравнение score < margin ложно даже для нулевой модели.
        records = [("x", "100", 100, [.6, .6, .6, np.nan]), PAIR[1]]
        self.assertEqual(self.pick("100 или 200", records,
                                   model=self.rule(0)), "100")


if __name__ == "__main__":
    unittest.main(verbosity=2)
