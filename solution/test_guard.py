import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import guard


class TestGuard(unittest.TestCase):
    def setUp(self):
        self.price = "12\u202f500 ₽"
        payload = json.dumps([
            {"side": True, "text": "Цена 15 000 ₽"},
            {"side": False, "text": f"Предлагаю {self.price}"},
        ], ensure_ascii=False)
        self.rows = {key: {"payload": payload} for key in ("a", "b")}

    def test_seller_rejected(self):
        with self.assertRaises(ValueError):
            guard.check_rows(self.rows, {"a": "15 000 ₽", "b": "NONE"})

    def test_wrong_id_order(self):
        with self.assertRaises(ValueError):
            guard.check_rows(self.rows, {"b": "NONE", "a": "NONE"})

    def test_whitespace(self):
        for key, answer in [(" \t", "NONE"), ("a", " \n\t")]:
            with self.subTest(key=key, answer=answer), self.assertRaises(ValueError):
                guard.check_rows({key: self.rows["a"]}, {key: answer})

    def test_exact_unicode_price(self):
        predictions = {"a": self.price, "b": "NONE"}
        self.assertIs(guard.check_rows(self.rows, predictions), predictions)
        with self.assertRaises(ValueError):
            guard.check_rows(self.rows, {"a": "12 500 ₽", "b": "NONE"})

    def test_manifest(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            code, cache = data / "solution", data / "experiments"
            code.mkdir()
            cache.mkdir()
            manifest = cache / "final_manifest.json"
            with mock.patch.multiple(guard, DATA=data, CODE=code,
                                     CACHE=cache, MANIFEST=manifest):
                for name in ("train", "val", "test"):
                    (data / f"{name}.csv").write_bytes(b"synthetic")
                for name in guard.MODULES:
                    (code / f"{name}.py").write_bytes(b"pass")
                model = cache / "final_lr42.npz"
                model.write_bytes(b"fake")
                guard.stamp(["lr"])
                self.assertTrue(manifest.is_file())
                guard.verify(["lr"])
                for path in (model, code / "solve.py"):
                    with self.subTest(path=path.name):
                        original = path.read_bytes()
                        path.write_bytes(b"changed")
                        with self.assertRaisesRegex(ValueError, path.name):
                            guard.verify(["lr"])
                        path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()