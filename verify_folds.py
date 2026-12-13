#!/usr/bin/env python3
"""Строгая проверка OOF-кэша и достижимого потолка F1."""

from collections import Counter
from fractions import Fraction
from itertools import combinations

import numpy as np

from pipeline import datasets, splits
from selection import load
from solve import examples, pattern

MODELS = ['base42', 'lr42', 'cat42', 'nn42:2']


def check(ok, message):
    if not ok:
        raise SystemExit(f'Ошибка: {message}')


def disjoint(a, b, name):
    check(a.keys().isdisjoint(b), f'{name}: пересечение ID')
    payloads = {r['payload'] for r in a.values()}
    check(payloads.isdisjoint(r['payload'] for r in b.values()),
          f'{name}: пересечение payload')


def verify(i, a, b):
    keys, raw, values, scores = load([i], MODELS)
    expected = ([], [], [])
    for record in examples(b, pattern(a)):
        for column, value in zip(expected, record[:3]):
            column.append(value)

    for name, actual, wanted in zip(
            ('keys', 'raw', 'values'), (keys, raw, values), expected):
        check(np.array_equal(actual, np.asarray(wanted)),
              f'фолд {i}: несовпадение {name} или порядка')

    n = len(expected[0])
    check(scores.shape == (n, len(MODELS)),
          f'фолд {i}: неверная размерность вероятностей')
    check(scores.dtype.kind in 'fiu' and np.isfinite(scores).all()
          and (scores >= 0).all() and (scores <= 1).all(),
          f'фолд {i}: недопустимые вероятности')

    print(f'Фолд {i}: OK, чатов {len(b)}, кандидатов {n}')
    return {k for k, s in zip(keys, raw)
            if s != 'NONE' and s == b[k]['target']}


def ceiling(name, rows, reachable):
    gold = Counter(r['vertical'] for r in rows.values()
                   if r['target'] != 'NONE')
    hits = Counter(rows[k]['vertical'] for k in reachable)
    verticals = sorted({r['vertical'] for r in rows.values()})
    check(verticals, f'{name}: пустая выборка')
    result = []
    print(f'\n{name}: достижимый потолок F1')
    for v in verticals:
        g, h = gold[v], hits[v]
        f1 = Fraction(2 * h, max(1, g + h))
        result.append(f1)
        print(f'{v}: gold={g} reachable={h} FN={g-h} '
              f'F1={float(f1):.10f} ({f1})')
    macro = sum(result, Fraction()) / len(result)
    print(f'Macro F1={float(macro):.10f} ({macro})')


def main():
    check(__debug__, 'запустите без -O для проверок внутри load()')
    train, val, test = datasets()
    parts = [('train', train), ('val', val), ('test', test)]
    for (x, a), (y, b) in combinations(parts, 2):
        disjoint(a, b, f'{x}/{y}')

    seen, reachable = set(), set()
    folds = list(splits(train))
    check(len(folds) == 5, 'ожидалось ровно пять фолдов')
    for i, (a, b) in enumerate(folds):
        check(a and b, f'фолд {i}: пустая часть')
        disjoint(a, b, f'фолд {i}')
        check(a.keys() | b.keys() == train.keys(),
              f'фолд {i}: неверное покрытие train')
        check(all(r == train[k] for part in (a, b)
                  for k, r in part.items()),
              f'фолд {i}: строки отличаются от train')
        check(seen.isdisjoint(b), f'фолд {i}: повторный OOF ID')
        seen.update(b)
        reachable.update(verify(i, a, b))

    check(seen == train.keys(), 'неполное покрытие OOF')
    ceiling('OOF', train, reachable)

    val_reachable = {k for k, s, *_ in examples(val, pattern(train))
                     if s != 'NONE' and s == val[k]['target']}
    ceiling('Validation', val, val_reachable)


if __name__ == '__main__':
    try:
        main()
    except AssertionError:
        raise SystemExit('Ошибка: несовпадение индексов моделей в load()') from None
    except Exception as exc:
        raise SystemExit(f'Ошибка проверки: {type(exc).__name__}') from None