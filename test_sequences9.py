import hashlib
import json
import re
import unittest
import special9 as sp
import turns9 as tu

RX = re.compile(r'\d+')


def row(*messages, target='100', vertical='Services'):
    payload = json.dumps([dict(side=s, text=t) for s, t in messages], ensure_ascii=False)
    return dict(payload=payload, vertical=vertical, target=target)


def hashed_row(residue, vertical='Services', target='NONE'):
    for i in range(10000):
        r = row((0, '100 200 ' + 'x' * i), vertical=vertical, target=target)
        if int(hashlib.sha256(r['payload'].encode()).hexdigest()[:8], 16) % 18 == residue:
            return r
    raise AssertionError('No matching synthetic payload')


class TestSequences(unittest.TestCase):
    def test_turns_and_seller_context(self):
        rows = {'a': row((1, 'Цена'), (1, '200'), (0, 'дам'), (0, '100 или 150'),
                         (0, 'сегодня'), (1, 'нет'), (1, '180'), (0, '160'))}
        a = list(tu.seq(rows, RX, True))
        b = list(sp.samples(rows, RX, True))
        for out in (a, b):
            self.assertEqual([x[:2] for x in out], [('a', '100'), ('a', '150'), ('a', '160')])
        self.assertIn('Продавец: Цена 200 [SEP] Покупатель: дам [ 100 ] или 150 сегодня', a[0][2])
        self.assertIn('Ответ: нет 180 [SEP]', a[0][2])
        self.assertIn('Сумма продавца: ниже. Прошлая ставка: нет.', a[0][2])
        self.assertIn('Прошлая ставка: выше.', a[1][2])
        self.assertIn('Продавец: нет 180 [SEP]', a[2][2])
        self.assertIn('Ответ:  [SEP]', a[2][2])
        self.assertIn('Услуги. Покупатель: дам 100 или >>> 150 <<< сегодня', b[1][2])
        self.assertIn('Продавец до: Цена 200 [SEP] Продавец после: нет 180', b[1][2])
        self.assertEqual([x[3] for x in a], [1, 0, 0])

    def test_inference_without_target(self):
        rows = {'a': row((0, None), (0, '100')), 'b': row((0, '200'), vertical='Goods')}
        for generate in (tu.seq, sp.samples):
            expected = list(generate(rows, RX, False))
            bare = {k: dict(r) for k, r in rows.items()}
            for r in bare.values():
                del r['target']
            self.assertEqual(list(generate(bare, RX, False)), expected)
        self.assertEqual([x[3] for x in tu.seq(rows, RX)], [0, 0])
        self.assertEqual([x[0] for x in sp.samples(rows, RX, False)], ['a'])

    def test_boundary_labels(self):
        def labels(text, target, pattern=r'\d+'):
            rows = {'a': row((0, text), target=target)}
            return [x[3] for x in tu.seq(rows, re.compile(pattern), True)]
        self.assertEqual(labels('50 тыс и 50 руб и 50 тыс', '50 тыс'), [1, 0, 1])
        self.assertEqual(labels('500 и 50', '500', r'50'), [0, 0])
        self.assertEqual(labels('тыс руб', 'тыс руб', r'тыс'), [0])
        self.assertEqual(labels('100 100 200', '100'), [1, 1, 0])
        self.assertEqual(labels('100 200', 'NONE'), [0, 0])

    def test_masks_and_escape_overlap(self):
        rows = {'a': row((0, r'торг <id 999> 10\u123456 \u22Af12 15'), target='15')}
        self.assertEqual(sp.clean(r' торг <id 999> \u22Af  15 '), 'торг _ 15')
        for generate in (tu.seq, sp.samples):
            out = list(generate(rows, RX, False))
            self.assertEqual([x[1] for x in out], ['10', '123456', '22', '12', '15'])
            self.assertEqual([x[-1] for x in out], [False, True, True, False, False])
            self.assertIn('торг _', out[0][2])
            train = list(generate(rows, RX, True))
            self.assertEqual([x[1] for x in train], ['10', '12', '15'])
            self.assertFalse(any(x[-1] for x in train))
        self.assertIn('Прошлая ставка: выше.', list(tu.seq(rows, RX))[3][2])

    def test_training_filters_and_order(self):
        rows = {'keep': hashed_row(2), 'drop': hashed_row(1),
                'positive': hashed_row(1, target='100'),
                'aux': hashed_row(9, 'Goods'), 'excluded': hashed_row(2, 'Goods')}
        train = list(sp.samples(rows, RX, True))
        expected = [(k, v) for k in ('keep', 'positive', 'aux') for v in ('100', '200')]
        self.assertEqual([x[:2] for x in train], expected)
        self.assertTrue(train[-1][2].startswith('Goods.'))
        self.assertEqual(train, list(sp.samples(rows, RX, True)))
        self.assertEqual(len(list(sp.samples(rows, RX, False))), 6)
        self.assertEqual(len(list(tu.seq(rows, RX, True))), 10)

    def test_context_limits(self):
        rows = {'a': row((1, 'A' * 150), (0, 'B' * 150 + ' 100 ' + 'C' * 150), (1, 'D' * 150))}
        for generate, limits in ((tu.seq, (100, 100, 100, 105)), (sp.samples, (110, 95, 95, 130))):
            s = next(generate(rows, RX, False))[2]
            for char, limit in zip('ABCD', limits):
                self.assertIn(char * limit, s)
                self.assertNotIn(char * (limit + 1), s)


if __name__ == '__main__':
    unittest.main()
