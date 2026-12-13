import json
import unittest

import numpy as np
from solve import amount, examples, pattern
from selection import choose


class SolutionTests(unittest.TestCase):
    def test_units(self):
        for text, value in [("2,5 млн", 2500000), ("50т", 50000),
                            ("2 т.р.", 2000), ("1 500 ₽", 1500)]:
            self.assertEqual(amount(text), value)

    def test_selection(self):
        messages = [{"side": True, "text": "Цена 50000"},
                    {"side": False, "text": "<PERSON_NAME-#3> за 15к или 20 т.р.?"}]
        rows = {"001": {"vertical": "Goods", "payload": json.dumps(messages)}}
        records = list(examples(rows, pattern({"a": {"target": "сто"}})))
        self.assertEqual([x[1] for x in records], ["15к", "20 т.р."])
        def result(scores):
            data = (*list(zip(*records))[:3], np.array(scores)[:,None])
            return choose(rows, data, [1.], {}, margin=.05)["001"]
        self.assertEqual(result([.9,.88]), "20 т.р.")
        self.assertEqual(result([.2,.1]), "NONE")

    def test_source_punctuation(self):
        items = ["1’500 ₽", "полтора миллиона", "2,5 млн", "20 т.р.", "пятьсот тысяч рублей"]
        regex = pattern({})
        for item in items:
            self.assertEqual(regex.search("до " + item + "?").group(), item)

    def test_seller_only(self):
        messages = [{"side": True, "text": "Отдам за 25000"},
                    {"side": False, "text": "Устраивает"}]
        rows = {"007": {"vertical":"Goods", "payload":json.dumps(messages)}}
        self.assertEqual(list(examples(rows,pattern({}))), [])

    def test_files(self):
        from solve import DATA, FIELDS, read_csv
        for split, result in [("val", "validation"), ("test", "answer")]:
            rows = read_csv(DATA / (split + ".csv"), FIELDS + (["target"] if split == "val" else []))
            answers = read_csv(DATA / (result + ".csv"), ["chat_id", "target_price"])
            self.assertEqual(list(rows), list(answers))
            for key, row in rows.items():
                answer = answers[key]["target_price"]
                if answer != "NONE":
                    self.assertTrue(any(not m["side"] and answer in m["text"]
                                        for m in json.loads(row["payload"])), key)
