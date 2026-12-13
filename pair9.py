"""pair9.py — conservative occurrence-aware maximum buyer offer reranker."""
import json
import re
from collections import defaultdict, namedtuple

import numpy as np

_CATS = ("Transport", "Realty", "Goods")
_TAG = re.compile(r"<[^>]*>")
_ESC = re.compile(r"\\[uU][0-9a-fA-F]{4}")
_NUM = re.compile(r"\d+(?:[ \xa0.,]\d{3})*(?:[.,]\d+)?")
_UNIT = re.compile(r"^\s*(млн|миллион\w*|лям\w*|тыс\w*|т\.?\s?р|кк?|т)\b")
_OFFER = re.compile(r"\b(?:забер|возьм|купл|готов|предлаг|предлож|даю|дам|"
                    r"отдад|уступ|продад|соглас|рассмотр|приед|забра|давай)\w*")
_REFUSE = re.compile(r"^[\s,.:—-]*(?:дорог\w*|много|нет\b|не\s+(?:потян|могу|"
                     r"смогу|возьм|забер|готов|дам|подход|интерес|устраив|буду))")
_EXTRA = re.compile(r"(?:скидк\w*|сброс\w*|доплат\w*|предоплат\w*|задат\w*|"
                    r"взнос\w*|пробег\w*|доставк\w*|платеж\w*)\s*(?:в|на)?\s*$")
_Bid = namedtuple("_Bid", "raw value index turn p z f")


def _amount(token, tail, nominal=None):
    n = _NUM.search(token)
    if not n:
        return nominal
    digits = re.sub(r"[ \xa0.,](?=\d{3}(?:\D|$))", "", n.group())
    x = float(digits.replace(",", "."))
    unit = _UNIT.match(token[n.end():] + tail)
    if nominal is not None and (not unit or not np.isclose(nominal, x)):
        return nominal
    if not unit:
        return x
    return x * (1e6 if unit[1].startswith(("м", "л", "кк")) else 1e3)


def _signals(left, right, value, seller):
    l = re.split(r"[\d!?;\n]", left)[-1][-48:]
    r = re.split(r"[\d!?;\n]", right)[0][:42]
    r = _UNIT.sub("", r, count=1)
    r = re.sub(r"^\s*(?:руб\w*|₽|р\b)\.?", "", r)
    offer = bool(_OFFER.search(l + " # " + r))
    cap = bool(re.search(r"(?:макс\w*|потолок|бюджет\w*|не больше|до)\s*$", l)
               or re.match(r"\s*(?:максимум|потолок|больше не)", r))
    bare = not re.search(r"[а-яa-z\d]", left + r) and not re.search(r"\d", right)
    neg = bool(_REFUSE.search(r) or re.search(
        r"(?:\bне\s+(?:(?:за|дам|могу|готов|возьму|потяну)\s*)?|"
        r"не готов\s+(?:дать|платить|за)\s*|дорого\s+за\s*)$", l))
    quoted = bool(re.search(r"(?:просите|хотите|писали|говорили|ваша цена|"
                            r"вы сказали|у вас|в объявлении)\s*(?:за)?\s*$", l))
    extra = bool(_EXTRA.search(l) or re.match(
        r"\s*(?:км\b|кг\b|метр|соток|год\w*\b|%|в месяц|за доставку)", r))
    echo = float(value in seller) * (0.25 if offer or cap else 1.0)
    za = bool(re.search(r"\bза\s*$", l))
    return np.array([offer, cap, bare, neg, echo, extra, quoted, za], float)


def _groups(rows, data):
    keys, raw, values, probs = data
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if key in rows and rows[key]["vertical"] in _CATS:
            groups[key].append(i)
    for key, indices in groups.items():
        if len(indices) < 2:
            continue
        row = rows[key]
        turns, seller, bids = [], set(), []
        for t, msg in enumerate(json.loads(row["payload"])):
            s = _TAG.sub(lambda m: " " * len(m[0]), msg.get("text") or "")
            s = _ESC.sub(lambda m: "\ufffd" * len(m[0]), s)
            if msg["side"]:
                amounts = {_amount(m[0], s[m.end():].lower()) for m in _NUM.finditer(s)}
                if amounts:
                    seller = amounts
            else:
                turns.append((t, s, seller))
        pos = offset = 0
        for i in indices:
            token = str(raw[i])
            if not token or not re.search(r"\d", token):
                continue
            pattern = (r"(?<!\d)" if token[0].isdigit() else "") + re.escape(token)
            rx = re.compile(pattern + (r"(?!\d)" if token[-1].isdigit() else ""))
            for j in range(pos, len(turns)):
                t, s, previous = turns[j]
                match = rx.search(s, offset if j == pos else 0)
                if not match:
                    continue
                pos, offset = j, match.end()
                left, right = s[:match.start()].lower(), s[offset:].lower()
                v = _amount(token.lower(), right, float(values[i]))
                p = np.clip(np.asarray(probs[i], float), .005, .995)
                if np.isfinite(v) and v > 0 and np.isfinite(p).all():
                    f = _signals(left, right, v, previous)
                    bids.append(_Bid(token, v, i, t, p, np.log(p / (1 - p)), f))
                break
        if len({b.raw for b in bids}) > 1:
            yield key, row["vertical"], bids


def _quality(b):
    return b.z.mean() + b.f @ np.array([.5, .7, .1, -2, -1.2, -2, -1, .2])


def _pair(a, b, cat):
    # Compare nearby monetary scales, including thousands and millions shorthand.
    ratio = np.log(a.value / b.value)
    scale = np.clip(round(ratio / np.log(1000)), -2, 2)
    gap = ratio - scale * np.log(1000)
    close = float(abs(gap) <= np.log(1.65))
    higher = np.sign(gap) * close if abs(gap) > 1e-6 else 0.
    later = np.sign(a.index - b.index)
    same = float(a.turn == b.turn)
    d = a.f - b.f
    dz = np.clip(a.z - b.z, -5, 5)
    dp = a.p - b.p
    suspect = max(a.f[3:7].max(), b.f[3:7].max())
    both = min(max(a.f[:3]), max(b.f[:3]))
    strength = 1 - .85 * suspect
    prior = .78 * dz.mean() + 2.35 * higher * strength
    prior += later * close * (.55 - .25 * same) * strength
    prior += d @ np.array([.8, .95, .15, -3.6, -2.5, -3.2, -2.4, .25])
    # All features reverse sign when the ordered pair is reversed.
    x = np.r_[dz / 2, dp, d, dz.mean(), np.median(dz), a.p.std() - b.p.std(),
              higher, higher * both, higher * strength, higher * bool(scale),
              np.clip(gap, -1, 1) * close, later, later * same, later * close,
              later * higher**2 * both, np.sign(ratio) * close,
              [higher * (cat == c) for c in _CATS],
              [dz.mean() * (cat == c) for c in _CATS]]
    return prior, x, higher


def fit(train, data):
    """Fit a ridge-regularized logistic correction to fixed pairwise log odds."""
    samples = []
    for key, cat, bids in _groups(train, data):
        target = train[key]["target"]
        positives = [b for b in bids if b.raw == target]
        if target == "NONE" or not positives:
            continue
        gold = max(positives, key=_quality)
        rivals = [b for b in bids if b.raw != target and b.p.max() >= .12]
        rivals = sorted(rivals, key=_quality, reverse=True)[:5]
        for b in rivals:
            prior, x, _ = _pair(gold, b, cat)
            weight = (.35 + min(1., 2 * b.p.mean())) / np.sqrt(len(rivals))
            samples.append((prior, x, weight))
    if not samples:
        return None
    base, X, weights = map(np.asarray, zip(*samples))
    w = np.zeros(X.shape[1])
    ridge = 24 * np.eye(len(w))
    # Positive-first pairs are equivalent to balanced mirrored observations.
    for _ in range(20):
        q = 1 / (1 + np.exp(np.clip(base + X @ w, -35, 35)))
        h = X.T @ ((weights * q * (1 - q))[:, None] * X) + ridge
        step = np.linalg.solve(h, X.T @ (weights * q) - ridge @ w)
        w += step
        if np.linalg.norm(step) < 1e-7:
            break
    return w


def apply(model, rows, data, pred):
    out = {k: pred.get(k, "NONE") for k in rows}
    for key, cat, bids in _groups(rows, data):
        current = out[key]
        incumbents = [b for b in bids if b.raw == current]
        if current == "NONE" or not incumbents:
            continue
        old = max(incumbents, key=_quality)
        flawed = old.f[3:7].max() >= .75
        for a in sorted(bids, key=_quality, reverse=True):
            if a.raw == current or a.p.mean() < .30 or a.f[3:7].max() >= .75:
                continue
            if not max(a.f[:3]) and not a.f[7] and a.p.mean() < .55:
                continue
            if _pair(a, old, cat)[2] <= 0 and not flawed:
                continue
            for b in bids:
                if b.raw == a.raw or (b.raw != current and b.p.mean() < .22):
                    continue
                prior, x, _ = _pair(a, b, cat)
                correction = 0 if model is None else np.clip(x @ model, -1.5, 1.5)
                if prior + correction < (1.95 if b.raw == current else .20):
                    break
            else:
                out[key] = a.raw
                break
    return out


if __name__ == "__main__":
    import io
    import unittest

    class PairTests(unittest.TestCase):
        def case(self, messages, tokens, amounts, scores, old, cat="Goods"):
            payload = [{"side": side, "text": text} for side, text in messages]
            rows = {"x": dict(vertical=cat, payload=json.dumps(payload), target=tokens[-1])}
            data = (np.array(["x"] * len(tokens)), np.array(tokens),
                    np.array(amounts), np.repeat(np.array(scores)[:, None], 4, axis=1))
            return apply(fit(rows, data), rows, data, {"x": old})["x"]

        def test_shorthand(self):
            self.assertEqual(self.case([(False, "За 500000 заберу"), (False, "Дам 550")],
                ["500000", "550"], [500000, 550], [.61, .52], "500000", "Transport"), "550")

        def test_negated(self):
            self.assertEqual(self.case([(False, "900 не потяну, максимум 850")],
                ["900", "850"], [900, 850], [.66, .52], "900"), "850")

        def test_echo(self):
            self.assertEqual(self.case([(True, "120"), (False, "120?"), (False, "Дам 110")],
                ["120", "110"], [120, 110], [.60, .55], "120"), "110")

        def test_invariants(self):
            messages = [(False, r"<100> \u1234 100"), (False, "Дам 110")]
            for old, cat in [("NONE", "Goods"), ("за 100", "Goods"), ("100", "Services")]:
                self.assertEqual(self.case(messages, ["100", "110"], [100, 110],
                    [.45, .80], old, cat), old)

        def test_repeat(self):
            self.assertEqual(self.case([(False, "100 не могу"), (False, "Дам 100"),
                (False, "Готов за 110")], ["100", "100", "110"], [100, 100, 110],
                [.15, .55, .55], "100", "Realty"), "110")

    unittest.main()
