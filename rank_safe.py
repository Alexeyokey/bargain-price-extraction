"""Попарное ранжирование предложений покупателя.
Четыре столбца OOF: lr, cat, expert, nn42:2. При применении nn заменяется large42:2.
Полный отчёт по изменению качества сохранён в README.md.
"""
import json
import math
import re
from collections import defaultdict
from itertools import groupby
from types import SimpleNamespace

import numpy as np
from sklearn.linear_model import LogisticRegression
from boundary import refine


_UNIT = r"(?:миллион\w*|млн|лям\w*|тыс\w*|тыщ\w*|[кk]{1,2}|т\.?\s*р|т|руб\w*|р|₽)(?![а-яa-z])"
_PRICE = re.compile(r"(\d+(?:[ '’]\d{3}(?!\d))*(?:[.,]\d+)?)\s*(" + _UNIT + r")?")
_MONEY = re.compile(r"(?<![а-яa-z])" + _UNIT)
_QTY = re.compile(r"^\s*(?:шт\w*|кг|км|мм|см|м[²³23]?|час\w*|мин\w*|дней|сут\w*|"
                  r"лет|год\w*|чел\w*|этаж\w*|комнат\w*|гб|gb|раза?)\b|^\s*%")
_CLOCK = re.compile(r"\b(?:после|утром|вечером|завтра|сегодня|приеду|в|к|с)\s*$")
_NO = re.compile(r"\b(?:нет|мало\w*|низк\w*|без торга|минимум|не (?:отдам|продам|готов\w*|"
                 r"интерес\w*|устраива\w*|получится|соглас\w*)|дешевле не|ниже не)\b")
_YES = re.compile(r"\b(?:договорились|согласен|согласна|забирайте|приезжайте|ладно|давайте|окей|хорошо)\b")
_BID = re.compile(r"\b(?:дам|даю|заберу|возьму|беру|куплю|предлагаю|предложу|готов\w*|"
                  r"отдадите|продадите|сделаете|сможете|устроит|согласны|давайте|заплачу)\b")
_CAP = re.compile(r"\b(?:бюджет\w*|максимум|потолок|на руках|не больше|не более|рас+читыва\w*)\b")
_ASK = re.compile(r"\b(?:предлагайте|ваша цена|сколько дадите|какой бюджет|ваши предложения)\b")
_QUOTE = re.compile(r"\b(?:вы писали|у вас|в объявлении|видел\w*|нашел|покупал\w*|предлагали|стоит)\b")
_LOG1000 = math.log(1000)


def _gap(x, y):
    if not (x > 0 and y > 0):
        return math.nan
    d = math.log(x) - math.log(y)
    if abs(abs(d) - _LOG1000) <= math.log(3):
        d -= math.copysign(_LOG1000, d)
    return round(d, 6)


def _nonprice(left, raw, right, value):
    if _MONEY.search(raw):
        return False
    return bool(_QTY.match(right) or re.search(r"\d\s*:\s*$", left)
                or re.match(r"\s*:\s*\d", right)
                or (0 < value <= 31 and _CLOCK.search(left))
                or re.fullmatch(r"(?:[01]?\d|2[0-3])[.:][0-5]\d", raw))


def _prices(text):
    result = []
    for m in _PRICE.finditer(text):
        number, unit = m.groups()
        number = re.sub(r"[ '’]|[.,](?=\d{3}$)", "", number)
        v = float(number.replace(",", "."))
        if unit and unit.startswith(("мил", "млн", "лям", "кк", "kk")):
            v *= 1e6
        elif unit and unit.startswith(("т", "к", "k")):
            v *= 1000
        if v > 0 and not _nonprice(text[:m.start()], m[0], text[m.end():], v):
            result.append(v)
    return result


def _relation(value, prices):
    gaps = [_gap(value, p) for p in prices]
    return (0 in gaps, any(-1.1 < d < 0 for d in gaps),
            any(0 < d < 1.1 for d in gaps), any(-.35 < d < 0 for d in gaps))


def _locations(row, tokens):
    payload = row.get("payload", [])
    messages = json.loads(payload) if isinstance(payload, str) else payload
    turns = []
    for seller, block in groupby(messages, lambda m: m.get("side") is not False):
        text = "\n".join(re.sub(r"<[^>]*>", "#", m.get("text") or "") for m in block)
        norm = text.lower().replace("ё", "е").replace("\xa0", " ").replace("\u202f", " ")
        turns.append((seller, text, norm, _prices(norm) if seller else []))
    pattern = re.compile("|".join(
        (r"(?<!\d)" + re.escape(s) + r"(?!\d)") if s[0].isdigit()
        else r"(?<!\w)" + re.escape(s) + r"(?!\w)"
        for s in sorted(tokens, key=lambda s: (-len(s), s))))
    found = defaultdict(list)
    empty = (False, "", "", [])
    for t, (seller, text, norm, _) in enumerate(turns):
        if seller:
            continue
        prev = turns[t - 1] if t else empty
        reply = turns[t + 1] if t + 1 < len(turns) else empty
        hits = list(pattern.finditer(text))
        for j, m in enumerate(hits):
            a = hits[j - 1].end() if j else 0
            b = hits[j + 1].start() if j + 1 < len(hits) else len(norm)
            left = norm[max(a, m.start() - 65):m.start()]
            right = norm[m.end():min(b, m.end() + 65)]
            found[m[0]].append(((t, m.start()), left, right, prev[2:], reply[2:]))
    return found


def _candidate(s, v, p, count, base, location):
    pos, left, right, (prev, pv), (reply, rv) = location
    l, r = left.rstrip(" .,:;!?-"), right.lstrip(" .,:;!?-")
    near = l + " @ " + r
    echo, below, above, close = _relation(v, pv)
    repeat, counter, lower, tight = _relation(v, rv)
    bid, cap = bool(_BID.search(near)), bool(_CAP.search(near))
    reject, accept = bool(_NO.search(reply)), bool(_YES.search(reply))
    refused = bool(re.search(r"\b(?:не дам|не куплю за|не потяну|не за)$", l)
                   or re.match(r"(?:это )?(?:дорого|много|не потяну|не готов|не дам)", r))
    delta = bool(re.search(r"\b(?:скидк\w*|скинете|сбросите|доплат\w*|залог|минус|плюс)(?: на)?$", l)
                 or re.match(r"(?:скинете|скидк\w*|доплат\w*|сверху|дешевле)", r))
    choice = bool(re.search(r"\b(?:а|но|тогда|лучше|или|давайте|максимум|хотя бы)(?: за)?$", l))
    bad = _nonprice(left, s.lower(), right, v)
    x = np.asarray([
        s == base, min(count - 1, 3) / 2, bool(_MONEY.search(s.lower())),
        bad, bid, cap, choice, refused, delta, bool(_QUOTE.search(near)),
        bool(re.search(r"\bза$", l)), bool(re.match(r"\s*\?", right)),
        not (l + r).strip(), bool(_ASK.search(prev)), bool(_NO.search(prev)),
        echo, below, above, close, repeat, counter, lower, tight,
        reject, accept, counter and reject, counter and bid, below and bid,
        echo and not bid, repeat and accept, reject and not bad,
        bid and not (bad or refused or delta), not reply,
    ], dtype=float)
    z = np.log(p / (1 - p))
    return SimpleNamespace(s=s, v=v, p=p, z=z, x=x, pos=pos, reject=reject,
                           bid=bid or cap, echo=echo, counter=counter, bad=bad)


def _chats(rows, data, pred):
    keys, raw, values, matrix = data
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        if k in rows and pred.get(k, "NONE") != "NONE" and raw[i]:
            groups[k].append(i)
    for k, ids in groups.items():
        if len(ids) < 2:
            continue
        by = defaultdict(list)
        for i in ids:
            by[str(raw[i])].append(i)
        base = pred[k]
        if len(by) < 2 or base not in by:
            continue
        if not np.isfinite(matrix[ids]).all() or not np.isfinite(np.asarray(values)[ids]).all():
            continue
        # All probabilities must refer to the same buyer occurrence.
        best = {s: int(matrix[ix].mean(axis=1).argmax()) for s, ix in by.items()}
        scores = {s: np.clip(matrix[ix[best[s]]], 1e-5, 1 - 1e-5) for s, ix in by.items()}
        rivals = [s for s, p in scores.items() if s != base and (p.mean() >= .075 or p.max() >= .30)]
        if not rivals:
            continue
        rivals.sort(key=lambda s: -scores[s].mean())
        if len(rivals) > 5 and scores[rivals[4]].mean() == scores[rivals[5]].mean():
            continue
        found = _locations(rows[k], by)
        options = []
        for s in [base] + rivals[:5]:
            ix = by[s]
            if len(found[s]) != len(ix):
                continue
            j = best[s]
            options.append(_candidate(s, float(values[ix[j]]), scores[s], len(ix), base, found[s][j]))
        if len(options) >= 2 and options[0].s == base:
            yield k, options


def _pair(a, b):
    # Ограниченные разности логитов снижают зависимость от калибровки нейросети.
    d = np.tanh((a.z - b.z) / 2.5)
    vote = np.tanh(a.z - b.z)
    gap = _gap(a.v, b.v)
    high = int(gap > 0) - int(gap < 0)
    near = abs(gap) <= .70
    late = 1 if a.pos > b.pos else -1
    old, new = (b, a) if late > 0 else (a, b)
    same = old.pos[0] == new.pos[0]
    raised = near and high == late
    both = min(a.p.mean(), b.p.mean())
    interaction = [
        2 * d.mean(), np.median(d), vote.mean(), d.min() + d.max(),
        late, late * same, late * near, late * both, high, high * near,
        high * both, high * near * (a.bid and b.bid), late * raised,
        late * old.reject, late * raised * old.reject, late * old.counter,
        late * new.echo, late * raised * new.bid, late * near * same,
        late * (new.bid and not old.bid), late * (old.bid and not new.bid),
    ]
    return np.concatenate((interaction, .45 * d, .75 * (a.x - b.x)))


def fit(train, data, pred):
    x, weights = [], []
    for k, options in _chats(train, data, pred):
        gold = next((a for a in options if a.s == train[k]["target"]), None)
        if gold is None:
            continue
        for other in options:
            if other is gold:
                continue
            x.append(_pair(gold, other))
            weights.append((1.5 if other is options[0] else 1.) / (len(options) - 1))
    if not x:
        return None
    x = np.asarray(x)
    y = np.repeat([1, 0], len(x))
    model = LogisticRegression(C=.4, fit_intercept=False, solver="liblinear",
                               max_iter=150, random_state=42)
    model.fit(np.vstack((x, -x)), y, sample_weight=np.tile(weights, 2) * .5)
    return model.coef_[0].copy()


def apply(model, rows, data, pred):
    result = {k: pred[k] for k in rows}
    if model is None or not np.isfinite(model).all():
        return result
    for k, options in _chats(rows, data, pred):
        base = options[0]
        for a in options[1:]:
            if a.bad or min(a.p.mean(), base.p.mean()) < .45:
                continue
            margin = .85 + .45 * (base.p[3] - a.p[3] > .45)
            if _pair(a, base) @ model < margin:
                continue
            if all(_pair(a, b) @ model > .35 for b in options[1:] if b is not a):
                result[k] = refine(rows, {k: a.s})[k]
                break
    return result
