import unittest
from copy import deepcopy
from unittest.mock import Mock, patch
import numpy as np
import policy9 as p

N, A, B = 'NONE', '100', '200'
U, D, S, V, BID, C = ('direct', 'dialog', 'special40', 'special40-veto',
                       'special40-bid', 'special40-confirm')
PATHS = (U, D, S, V, BID, C)
ADD, DROP, SWAP = {U, D, S, BID}, {U, D, S, V}, {S}


class TestServicesPolicy(unittest.TestCase):
    def exercise(self, *cases):
        # Each case contains old, proposed, expected flipping paths, occurrences.
        control = {k: c[0] for k, c in enumerate(cases)}
        proposed = {k: c[1] for k, c in enumerate(cases)}
        rows = {k: {'vertical': 'Services', 'messages': [
            (False, 'Уточните стоимость.'), (True, 'Цена 100 или 200.'),
            (False, 'Цена 100 или 200?')]} for k in control}
        flat = [(k, *x) for k, c in enumerate(cases) for x in c[3]]
        keys = np.array([x[0] for x in flat], dtype=int)
        raw = np.array([x[1] for x in flat], dtype=str)
        base = np.array([x[2] for x in flat], dtype=float)
        special = np.array([x[3] for x in flat], dtype=float)
        data = (keys, raw, raw.astype(float), np.column_stack((base, base)))
        extra = dict(special=special, dialog=1-base, signals=np.zeros((len(keys), 4)))
        before = deepcopy((rows, control, data, extra))
        choose = Mock(return_value=control.copy())
        refine = Mock(return_value=control.copy())
        revise = Mock(return_value=proposed.copy())
        with patch.multiple(p, adjust=lambda r, d: np.zeros(len(keys)),
                            choose=choose, refine=refine, revise=revise,
                            check_rows=lambda r, y: y):
            result = p.decide(rows, data, control, None, extra, PATHS)
            reverse = p.decide(rows, data, control, None, extra, PATHS[::-1])
        self.assertEqual(result, reverse)
        self.assertEqual(set(result), set(PATHS))
        self.assertEqual(choose.call_count, 2 * len(PATHS))
        self.assertEqual(refine.call_count, choose.call_count)
        self.assertEqual(revise.call_count, choose.call_count)
        for i, name in enumerate(PATHS):
            with self.subTest(path=name):
                expected = {k: c[1] if name in c[2] else c[0]
                            for k, c in enumerate(cases)}
                self.assertEqual(result[name], expected)
                flips = {k for k in control if result[name][k] != control[k]}
                self.assertEqual(flips, {k for k, c in enumerate(cases) if name in c[2]})
                w, d, _, _ = p.RUNS[name]
                avg = (1-w-d)*base + w*special + d*extra['dialog']
                score = choose.call_args_list[i][0][1][3]
                self.assertEqual(score.shape, (len(keys), 1))
                np.testing.assert_allclose(score[:, 0], np.clip(avg, 1e-6, 1-1e-6))
                np.testing.assert_allclose(revise.call_args_list[i][0][1][3], avg)
                self.assertIsNot(result[name], control)
        self.assertEqual((rows, control), before[:2])
        for x, y in zip(data, before[2]):
            np.testing.assert_array_equal(x, y)
        for key in extra:
            np.testing.assert_array_equal(extra[key], before[3][key])

    def test_direction_and_unchanged(self):
        self.exercise(
            (N, A, ADD | {C}, [(A, .90, .90)]),
            (A, N, DROP | {C}, [(A, .10, .02)]),
            (A, B, SWAP | {C}, [(B, .90, .90)]),
            (A, B, set(), [(B, .90, .74)]),
            (A, A, set(), [(A, .01, .01)]),
            (N, N, set(), [(B, .99, .99)]))

    def test_confirm_counterfactuals(self):
        self.exercise(
            (N, A, ADD, [(A, .90, .749)]),
            (N, A, ADD, [(A, .26, .75)]),
            (N, A, ADD | {C}, [(A, .27, .75)]),
            (A, N, DROP, [(A, .10, .081)]),
            (A, N, DROP, [(A, .37, .08)]),
            (A, N, DROP | {C}, [(A, .35, .08)]),
            (A, B, SWAP, [(B, .10, .75)]))

    def test_repeated_occurrences_and_first_tie(self):
        self.exercise(
            (A, B, set(), [(B, .90, .20), (B, .20, .90)]),
            (A, B, SWAP | {C}, [(B, .10, .20), (B, .90, .90)]),
            (A, B, SWAP | {C}, [(B, .25, .875), (B, .50, .50)]),
            (A, B, set(), [(B, .50, .50), (B, .25, .875)]))

    def test_zero_candidates(self):
        self.exercise()
        self.exercise((N, A, ADD, []), (A, N, DROP, []), (A, B, set(), []))

    def test_rejected_inputs(self):
        data = ([], [], [], np.empty((0, 2)))
        for row, control in [({'vertical': 'Goods'}, {0: A}),
                             ({'vertical': 'Services', 'target': A}, {0: A}),
                             ({'vertical': 'Services'}, {})]:
            before = deepcopy((row, control))
            with self.assertRaises(AssertionError):
                p.decide({0: row}, data, control, None, {}, PATHS)
            self.assertEqual((row, control), before)
