import argparse
import re
import numpy as np
from pipeline import datasets, splits
from selection import load, choose
from blend import predict
from evaluate import report, paired

WEIGHTS = [.5, .5]
THRESHOLDS = {'Realty': .425, 'Goods': .5, 'Transport': .475, 'Services': .35}
CONTROL = ['lr42', 'cat42']


def prepare(rows, fold, names):
    keys, raw, values, probs = load([fold], names)
    mask = np.isin(keys, list(rows))
    data = tuple(x[mask] for x in (keys, raw, values, probs))
    p = data[3]
    if p.shape != (mask.sum(), len(names)):
        raise ValueError(f'{fold}: неверная размерность, проверьте номера эпох')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'{fold}: некорректные вероятности')
    return data


def subset(data, names, models):
    return (*data[:3], data[3][:, [names.index(m) for m in models]])


def changes(rows, base, trial):
    print('Вертикаль\tИзменено\tИсправлено\tИспорчено\tОба неверны')
    for vertical in sorted({r['vertical'] for r in rows.values()}):
        keys = [k for k, r in rows.items()
                if r['vertical'] == vertical and base[k] != trial[k]]
        fixed = sum(trial[k] == rows[k]['target'] for k in keys)
        broken = sum(base[k] == rows[k]['target'] for k in keys)
        print(vertical, len(keys), fixed, broken, len(keys)-fixed-broken, sep='\t')


def compare(rows, base, trial, baseline, full=None):
    score = report(rows, trial)
    (lo, hi), win = paired(rows, base, trial)
    print(f'Δ CPU={score-baseline:+.6f}  95% CI=[{lo:+.6f}, {hi:+.6f}]  '
          f'P(Δ>0)={win:.2%}')
    if full is not None:
        print(f'Δ к полному ансамблю={score-full:+.6f}')
    changes(rows, base, trial)
    return score


def evaluate(title, rows, partitions, models):
    names = list(dict.fromkeys(CONTROL + models))
    parts, seen = [], set()
    for fold, heldout in partitions:
        if seen.intersection(heldout) or not heldout.keys() <= rows.keys():
            raise ValueError(f'{fold}: некорректное разбиение')
        seen.update(heldout)
        parts.append(prepare(heldout, fold, names))
    if seen != set(rows):
        raise ValueError('Неполное покрытие размеченных диалогов')
    data = tuple(np.concatenate(x) for x in zip(*parts))

    def ensemble(active):
        weights = np.full(len(active), 1. / len(active))
        return predict(rows, subset(data, names, active), weights)

    print(f'\n=== {title} | N={len(rows)} ===')
    print('Контроль CPU, LR + CatBoost')
    base = choose(rows, subset(data, names, CONTROL), WEIGHTS, THRESHOLDS)
    baseline = report(rows, base)
    print('\nПолный ансамбль', *models)
    full = compare(rows, base, ensemble(models), baseline)
    if len(models) > 1:
        for i, model in enumerate(models):
            print(f'\nБез {model}')
            trial = ensemble(models[:i] + models[i+1:])
            compare(rows, base, trial, baseline, full)


def main():
    parser = argparse.ArgumentParser(description='Независимая оценка ансамбля')
    parser.add_argument('models', nargs='+', help='lr42 cat42 nn42:2 expert42')
    parser.add_argument('--oof', action='store_true', help='Также оценить 5 фолдов')
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models):
        parser.error('Повторяющиеся модели')
    if any(not re.fullmatch(r'[\w-]+(?::[1-9]\d*)?', m) for m in args.models):
        parser.error('Некорректное имя модели или номер эпохи')
    train, val, _ = datasets()
    evaluate('VAL', val, [('final', val)], args.models)
    if args.oof:
        folds = [(str(i), b) for i, (_, b) in enumerate(splits(train))]
        if len(folds) != 5:
            raise ValueError('Ожидалось ровно 5 фолдов')
        evaluate('OOF', train, folds, args.models)


if __name__ == '__main__':
    main()