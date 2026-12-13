import json
import unittest

import numpy as np

from blend import predict
from boundary import self_test
from intent import adjust


def row(*messages, vertical="Services"):
    return {
        "vertical": vertical,
        "payload": json.dumps(
            [{"side": side, "text": text} for side, text in messages],
            ensure_ascii=False,
        ),
    }


def data(*candidates):
    return tuple(np.asarray(column) for column in zip(*candidates))


def delta(*messages, raw="500", value=500, vertical="Services"):
    rows = {"x": row(*messages, vertical=vertical)}
    return adjust(rows, data(("x", raw, value, [0.5])))[0]


class V4Tests(unittest.TestCase):
    def test_boundary(self):
        self_test()

    def test_million_offer(self):
        rows = {"x": row((False, "За 2м отдадите?"), vertical="Transport")}
        self.assertEqual(predict(rows, data(("x","2",2,[.5])),[1.]), {"x":"2м"})

    def test_shipping(self):
        self.assertAlmostEqual(delta((False, "Это 500 за доставку?")), -0.65)
        self.assertEqual(delta((False, "Доставка 500?")), 0.0)

    def test_already_sold(self):
        self.assertAlmostEqual(delta((False, "Уже продано за 500")), -1.25)
        self.assertAlmostEqual(delta((False, "За 500 уже продали")), -1.25)

    def test_explicit_offer(self):
        self.assertAlmostEqual(delta((False, "Готов заплатить 500")), 1.3)
        self.assertAlmostEqual(delta((False, "Не готов заплатить 500")), -0.75)
        self.assertAlmostEqual(
            delta((False, "Предлагаю 500"), vertical="Goods"), 1.3 * 0.55
        )

    def test_budget(self):
        self.assertAlmostEqual(delta((False, "Мой бюджет 500")), 1.55)
        self.assertAlmostEqual(delta((False, "Бюджет"), (False, "500")), 1.55)
        self.assertAlmostEqual(delta((True, "Ваш бюджет?"), (False, "500")), 1.45)

    def test_roles(self):
        self.assertEqual(delta((True, "Предлагаю 500")), 0.0)
        self.assertAlmostEqual(
            delta((True, "Цена 500"), (False, "Предлагаю 500")), 1.3
        )

    def test_same_number_echoed(self):
        for previous, expected in [("Ваша цена 1 500?", -1.05),
                                   ("Ваша цена 15000?", 1.45)]:
            with self.subTest(previous=previous):
                self.assertAlmostEqual(
                    delta((True, previous), (False, "1500?"),
                          raw="1500", value=1500),
                    expected,
                )

    def test_blend_weights_thresholds_and_order(self):
        rows = {
            "03": row((False, "500"), vertical="Goods"),
            "01": row((False, "Нет")),
            "02": row((False, "700")),
        }
        candidates = data(
            ("02", "700", 700, [0.8, 0.2]),
            ("03", "500", 500, [0.8, 0.2]),
        )
        result = predict(rows, candidates, np.array([0.75, 0.25]),
                         {"Goods": 0.6, "Services": 0.7})
        self.assertEqual(list(result.items()),
                         [("03", "500"), ("01", "NONE"), ("02", "NONE")])

    def test_blend_intent_reranking(self):
        rows = {"x": row((False, "Уже продано за 900"),
                         (False, "Предлагаю 500"))}
        candidates = data(
            ("x", "900", 900, [0.7]),
            ("x", "500", 500, [0.3]),
        )
        self.assertEqual(
            predict(rows, candidates, np.array([1.0]), {"Services": 0.5}),
            {"x": "500"},
        )

    def test_blend_exact_unicode(self):
        for raw in ("1\u202f500", "1\u00a0500", "1’500"):
            with self.subTest(raw=raw):
                price = raw + "\u00a0₽"
                rows = {"x": row((True, "1500 руб."),
                                 (False, f"Предлагаю {price}?"))}
                candidates = data(("x", raw, 1500, [0.9]))
                result = predict(rows, candidates, np.array([1.0]), {})
                self.assertEqual(result["x"], price)


if __name__ == "__main__":
    unittest.main()
