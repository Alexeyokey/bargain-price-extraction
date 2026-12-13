import numpy as np
from collections import defaultdict, namedtuple
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from blend import predict as fixed
from boundary import refine
from evaluate import paired
from guard import check_rows
from intent import adjust
from selection import datasets, splits, load, metric


MODELS = ['lr42', 'cat42', 'expert42', 'nn42:2']
MIX = np.full(4, .25)
CATEGORIES = ('Goods', 'Realty', 'Services', 'Transport')
GRID = np.arange(6, 31) / 40
Block = namedtuple('Block', 'rows data x')


def block(rows, fold):
    data = load([fold], MODELS)
    mask = np.fromiter((k in rows for k in data[0]), dtype=bool)
    if fold != 'final' and not mask.all():
        raise ValueError(f'Несовпадение идентификаторов фолда {fold}')
    data = tuple(a[mask] for a in data)
    keys, _, _, probs = data
    p = np.clip(probs.astype(float), 1e-6, 1 - 1e-6)
    z = logit(p)
    m = p.mean(axis=1)
    d = p.std(axis=1)
    a = adjust(rows, data)
    q = expit(logit(m) + a)
    v = np.array([rows[k]['vertical'] for k in keys], dtype=str)
    categories = (v[:, None] == np.array(CATEGORIES)).astype(float)
    pairs = [p[:, i] * p[:, j] for i in range(4) for j in range(i)]
    x = np.column_stack([
        p, z, m, logit(m), d, d * m, p.min(axis=1), p.max(axis=1),
        (p >= .5).mean(axis=1), m * (1 - m), *pairs,
        a, abs(a), a * m, a * d, q, categories,
        categories * logit(m)[:, None], categories * a[:, None],
        categories * d[:, None],
    ])
    if not np.isfinite(x).all():
        raise ValueError('Некорректные признаки')
    return Block(rows, data, x)


def folds(train):
    return [block(held, str(i)) for i, (_, held) in enumerate(splits(train))]


def fit(parts):
    x = np.vstack([b.x for b in parts])
    y = np.fromiter(
        (b.rows[k]['target'] == str(s)
         for b in parts for k, s in zip(*b.data[:2])), dtype=int)
    return LogisticRegression(C=.15, solver='liblinear', max_iter=500,
                              random_state=42).fit(x, y)


def winners(model, b):
    scores = {}
    pred = dict.fromkeys(b.rows, 'NONE')
    if len(b.x):
        probs = model.predict_proba(b.x)[:, 1]
        for k, s, p in zip(*b.data[:2], probs):
            if p > scores.get(k, -1.):
                scores[k], pred[k] = p, str(s)
    return scores, refine(b.rows, pred)


def calibrate(parts):
    # Внутренние OOF-прогнозы для независимого подбора порогов.
    counts = defaultdict(lambda: np.zeros((2, len(GRID))))
    for i, b in enumerate(parts):
        model = fit(parts[:i] + parts[i + 1:])
        scores, pred = winners(model, b)
        for k, row in b.rows.items():
            gold = row['target']
            take = scores.get(k, -1.) >= GRID
            tp, den = counts[row['vertical']]
            tp += take & (gold != 'NONE') & (pred[k] == gold)
            den += take.astype(float) + int(gold != 'NONE')
    thresholds = {}
    for vertical, (tp, den) in counts.items():
        f1 = 2 * tp / np.maximum(den, 1)
        best = GRID[f1 == f1.max()]
        thresholds[vertical] = float(best[np.argmin(abs(best - .4))])
    return thresholds


def predict(parts, target):
    thresholds = calibrate(parts)
    scores, pred = winners(fit(parts), target)
    for k, row in target.rows.items():
        if scores.get(k, -1.) < thresholds.get(row['vertical'], .4):
            pred[k] = 'NONE'
    return check_rows(target.rows, pred)


def run(train, target):
    return predict(folds(train), block(target, 'final'))


def compare(name, rows, base, trial):
    base = check_rows(rows, {k: base[k] for k in rows})
    trial = check_rows(rows, {k: trial[k] for k in rows})
    a, b = metric(rows, base), metric(rows, trial)
    (lo, hi), win = paired(rows, base, trial)
    print(name, *sorted({r['vertical'] for r in rows.values()}), 'Macro')
    print('fixed', a)
    print('stack', b)
    print(f'Δ {(b[-1]-a[-1])*100:+.3f} п.п., '
          f'95% ДИ [{lo*100:+.3f}, {hi*100:+.3f}], '
          f'P(Δ>0)={win:.4f}')


def main():
    train, val, _ = datasets()
    parts = folds(train)
    base, trial = {}, {}
    # Кросс-фиттинг второго слоя на готовых OOF-кэшах базовых моделей.
    for i, b in enumerate(parts):
        base.update(fixed(b.rows, b.data, MIX))
        trial.update(predict(parts[:i] + parts[i + 1:], b))
    compare('OOF', train, base, trial)
    target = block(val, 'final')
    compare('Validation', val, fixed(val, target.data, MIX),
            predict(parts, target))


if __name__ == '__main__':
    main()