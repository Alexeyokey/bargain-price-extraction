import json
import unittest
from unittest.mock import patch

import numpy as np

from blend import predict
from negotiation import revise


def rows(*messages):
    payload = [{"side": side, "text": text} for side, text in messages]
    return {"x": {"vertical": "Services", "payload": json.dumps(payload, ensure_ascii=False)}}


def candidates(*items):
    return tuple(np.asarray(col) for col in zip(*[("x", *item) for item in items]))


class NegotiationTests(unittest.TestCase):
    def check(self, text, expected, old="NONE", raw="500", value=500, p=.2):
        data = candidates((raw, value, p))
        self.assertEqual(revise(rows((False, text)), data, {"x": old}), {"x": expected})

    def test_seller(self):
        data = candidates(("500", 500, .9))
        r = rows((True, "Могу предложить 500"))
        self.assertEqual(revise(r, data, {"x": "NONE"}), {"x": "NONE"})

    def test_duplicate_tokens(self):
        data = candidates(("500", 500, .2), ("500", 500, .8))
        r = rows((True, "Скидка 500"), (False, "Могу предложить 500"))
        self.assertEqual(revise(r, data, {"x": "NONE"}), {"x": "500"})
        self.check("Скидка 500? Могу предложить 500", "500", "500")
        self.check("Скидка 500? Могу предложить 500", "NONE")

    def test_decimal(self):
        self.check("Могу предложить 500,75 ₽", "500,75 ₽", raw="500,75", value=500.75)
        for sep in (",", "."):
            with self.subTest(sep=sep):
                self.check(f"Могу предложить 500{sep}75", "NONE")

    def test_negation(self):
        for text in ("Не могу предложить 500", "Не готов купить за 500"):
            with self.subTest(text=text):
                self.check(text, "NONE")
        self.check("500 не потяну", "NONE", "500")
        self.check("Мне дорого. 500 предлагаю", "500", "500")
        data = candidates(("500", 500, .8))
        r = rows((False, "Скинете 500 рэ?"))
        self.assertEqual(revise(r, data, {"x": "500 рэ"}), {"x": "NONE"})

    def test_dates(self):
        self.check("Выпуск 2022 года", "NONE", "2022", "2022", 2022)
        self.check("Готов купить 12.05.2025", "NONE", raw="12", value=12)
        self.check("Готов купить 12.05.2025", "NONE", raw="12.05.2025", value=12)
        self.check("Могу предложить 2022 ₽", "2022 ₽", raw="2022", value=2022)

    def test_reduction_vs_target(self):
        for text in ("Скинете на 500?", "Скидка в размере 500?", "Сбросите 500?"):
            with self.subTest(text=text):
                self.check(text, "NONE", "500")
        self.check("Скинете до 500?", "500", "500")
        self.check("Готов купить до 500", "500")

    def test_multiple_choices(self):
        r = rows((False, "Могу предложить 500"), (False, "Готов взять за 700"))
        for a, b in ((.8, .2), (.2, .8)):
            data = candidates(("500", 500, a), ("700", 700, b))
            self.assertEqual(revise(r, data, {"x": "NONE"}), {"x": "NONE"})

    def test_confidence(self):
        self.check("Могу предложить 500", "NONE", p=.119999)
        self.check("Могу предложить 500", "500", p=.12)
        self.check("Могу предложить 500", "NONE", value=0)

    @patch("blend.adjust", return_value=np.array([1.0]))
    def test_blend_raw_confidence(self, _):
        r = rows((False, "Могу предложить 500"))
        for p, expected in ((.11, "NONE"), (.12, "500")):
            with self.subTest(p=p):
                data = candidates(("500", 500, [p]))
                self.assertEqual(predict(r, data, [1.], {"Services": .9}), {"x": expected})

    def test_blend_unicode(self):
        for raw in ("1\u202f500", "1\u00a0500", "1’500"):
            with self.subTest(raw=raw):
                price = raw + "\u00a0₽"
                r = rows((True, "Скидка 1500"), (False, f"Могу предложить {price} 😄"))
                data = candidates((raw, 1500, [.2]))
                self.assertEqual(predict(r, data, [1.], {"Services": .99}), {"x": price})


if __name__ == "__main__":
    unittest.main()
