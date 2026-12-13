import unittest

import numpy as np

from tune import tune
from evaluate import report, paired
from selection import choose


def data(rows):
    keys, raw, values, probs = zip(*rows)
    return (
        np.asarray(keys, dtype=str),
        np.asarray(raw, dtype=str),
        np.asarray(values, dtype=float),
        np.asarray(probs, dtype=float),
    )


def gold(rows):
    return {k: {"vertical": v, "target": t} for k, v, t in rows}


class TestBargain(unittest.TestCase):
    def test_exact_raw_and_ties(self):
        g = gold([("a", "x", "010"), ("b", "x", "20")])
        d = data([
            ("a", "010", 10, [.9, .9]),
            ("a", "10", 10, [.9, .9]),
            ("b", "20", 20, [.8, .8]),
            ("b", "30", 30, [.8, .8]),
        ])
        p = choose(g, d, [.5, .5], {"x": .5})
        self.assertEqual(p, {"a": "010", "b": "20"})
        self.assertAlmostEqual(report(g, p), 1.0)
        self.assertAlmostEqual(report(g, dict(p, a="10")), .5)

    def test_wrong_non_none_and_macro(self):
        g = gold([
            ("a", "x", "10"),
            ("b", "x", "20"),
            ("c", "x", "NONE"),
            ("d", "x", "40"),
            ("e", "y", "50"),
        ])
        p = {"a": "10", "b": "99", "c": "30", "d": "NONE", "e": "50"}
        # Vertical x has one TP, two FP and two FN.
        self.assertAlmostEqual(report(g, p), (1 / 3 + 1) / 2)

    def test_none_and_missing_candidates(self):
        g = gold([
            ("a", "x", "NONE"),
            ("b", "x", "NONE"),
            ("c", "x", "30"),
            ("d", "x", "40"),
        ])
        d = data([
            ("a", "10", 10, [.1, .1]),
            ("d", "40", 40, [.9, .9]),
        ])
        p = choose(g, d, [.5, .5], {"x": .5})
        self.assertEqual(p, {"a": "NONE", "b": "NONE", "c": "NONE", "d": "40"})
        self.assertAlmostEqual(report(g, p), 2 / 3)

    def test_separated_models_and_optimal_tuning(self):
        g = gold([
            ("a", "x", "10"),
            ("b", "x", "20"),
            ("c", "x", "NONE"),
            ("d", "y", "40"),
            ("e", "y", "NONE"),
        ])
        d = data([
            ("a", "11", 11, [.1, .9]),
            ("a", "10", 10, [.51, .51]),
            ("b", "21", 21, [.9, .1]),
            ("b", "20", 20, [.51, .51]),
            ("c", "30", 30, [.39, .39]),
            ("d", "40", 40, [.74, .74]),
            ("e", "50", 50, [.61, .61]),
        ])
        thresholds = {"x": .45, "y": .65}
        self.assertEqual(choose(g, d, [1., 0.], thresholds)["b"], "21")
        self.assertEqual(choose(g, d, [0., 1.], thresholds)["a"], "11")

        weights, thresholds = tune(g, *d)
        self.assertIsInstance(weights, list)
        self.assertIsInstance(thresholds, dict)
        np.testing.assert_allclose(weights, [.5, .5])
        self.assertEqual(set(thresholds), {"x", "y"})
        for t in thresholds.values():
            self.assertGreaterEqual(t, .15 - 1e-9)
            self.assertLessEqual(t, .75 + 1e-9)
        p = choose(g, d, weights, thresholds)
        self.assertEqual(p, {k: v["target"] for k, v in g.items()})
        self.assertAlmostEqual(report(g, p), 1.0)

    def test_bootstrap_identity(self):
        g = gold([
            ("a", "x", "10"),
            ("b", "x", "20"),
            ("c", "y", "30"),
            ("d", "y", "NONE"),
        ])
        p = {"a": "10", "b": "99", "c": "30", "d": "NONE"}
        (low, high), fraction_greater = paired(g, p, p)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0)
        self.assertAlmostEqual(fraction_greater, 0.0)


if __name__ == "__main__":
    unittest.main()