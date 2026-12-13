"""dialog9.py — Services-specific candidate context classifier."""
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TAG = re.compile(r"<[^>]*>")
ESC = re.compile(r"\\u[0-9a-fA-F]{4}")
NUM = re.compile(r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?")
K = re.compile(r"^\s*(?:тыс\w*|[кk]|т\.?\s*р\.?|т)(?![а-яa-z])")
RUB = re.compile(r"^\s*(?:₽|руб\w*|р\.?)(?![а-яa-z])")
UNIT = re.compile(r"^\s*(?:час\w*|мин\w*|дн\w*|день|км|метр\w*|м[²2]?|шт\w*|чел\w*|лет|год\w*|тонн\w*|кг|раз\w*|этаж\w*|см|мм)\b")
PRICE = re.compile(r"цен\w*|стоим\w*|стоит|оплат\w*|бюджет\w*|сумм\w*|тариф\w*")
BID = re.compile(r"готов\w*|предлага\w*|дава\w*|заплачу|дам\b|возьмет\w*|сделает\w*|устро\w*|пойдет|максим\w*|рассчитыва\w*|улож\w*|соглас\w*|смож\w*")
ASK = re.compile(r"сколько|почем|какая цена|во сколько|подскаж\w*|правильно понял")
YES = re.compile(r"\b(?:да|ок|хорошо|договорились|соглас\w*|устроит|можно|сделаем|смогу|давайте)\b")
NO = re.compile(r"\b(?:нет|мало|дешево|дешевле|минимум|никак|откажусь|не получится|не смогу|не готов)\b")


def _norm(s):
    return " ".join(NUM.sub(" число ", s.lower().replace("ё", "е")).split())


def _prices(s):
    found = []
    for m in NUM.finditer(s):
        v = float("".join(m[0].split()).replace(",", "."))
        if not 0 < v < np.inf:
            continue
        left, right = s[max(0, m.start()-26):m.start()], s[m.end():m.end()+25]
        scale = bool(K.match(right))
        score = 3 * int(scale or bool(RUB.match(right)))
        score += 2 * int(bool(PRICE.search(left)))
        score += int(bool(re.search(r"\b(?:за|от|до|по)\s*$", left)))
        score -= 4 * int(bool(UNIT.match(right)))
        score -= 3 * int(bool(re.match(r"[:/]\d", right)))
        found.append((score, v * (1000 if scale else 1)))
    return [v for score, v in sorted(found, key=lambda p: p[0]) if score >= 0]


def _align(turns, ids, raw):
    parts = ["" if seller else s for seller, s in turns]
    offsets = np.cumsum([0] + [len(s)+1 for s in parts[:-1]]).tolist()
    original = "\0".join(parts)
    clean = ESC.sub(lambda m: "\0" * len(m[0]), original)
    for source in (clean, original):
        pos, hits = 0, []
        for i in ids:
            token = str(raw[i])
            a = source.find(token, pos) if token else -1
            if a < 0:
                continue
            pos = a + len(token)
            if clean[a:pos] != token:
                continue
            j = bisect_right(offsets, a) - 1
            hits.append((i, j, a-offsets[j], pos-offsets[j]))
        if len(hits) == len(ids) or source == original:
            return hits


def _relative(f, tag, x, refs):
    if not refs or x <= 0:
        return
    q = x / refs[-1]
    f.append(tag + "_present")
    if x in refs:
        f.append(tag + "_repeat")
    if q <= .01 or q >= 100:
        f.append(tag + "_abbrev")
        q *= 1000 if q <= .01 else .001
    cuts = (.05, .2, .4, .6, .75, .85, .95, .99999, 1.00001, 1.1, 1.3, 2, 5)
    f.append(tag + "_ratio" + str(bisect_right(cuts, q)))
    f.append(tag + ("_equal" if abs(q-1) < 1e-6 else "_lower" if q < 1 else "_higher"))


def _examples(rows, data):
    keys, raw, values, _ = data
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if key in rows and str(rows[key]["vertical"]).strip().casefold() in {"services", "услуги"}:
            groups[key].append(i)
    for key, ids in groups.items():
        messages = json.loads(rows[key]["payload"])
        turns = [(bool(m["side"]), TAG.sub(lambda z: " " * len(z[0]), m["text"] or ""))
                 for m in messages]
        hits = _align(turns, ids, raw)
        if not hits:
            continue
        text = [ESC.sub("      ", s).lower().replace("ё", "е") for _, s in turns] + [""]
        norm = [_norm(s) for s in text]
        sellers = [j for j, (side, _) in enumerate(turns) if side and norm[j]]
        prices = {j: _prices(text[j]) for j in sellers}
        priced = [j for j in sellers if prices[j]]
        counts = Counter(j for _, j, _, _ in hits)
        amounts = []
        for i, j, a, b in hits:
            x = float(values[i])
            tail = NUM.sub("", text[j][a:b]) + text[j][b:b+18]
            amounts.append(x * 1000 if 0 < x < 1000 and K.match(tail) and not K.match(NUM.sub("", text[j][a:b])) else x)
        for k, (i, j, a, b) in enumerate(hits):
            x = amounts[k]
            if not 0 < x < np.inf:
                continue
            t, u = bisect_right(sellers, j), bisect_right(priced, j)
            p = sellers[t-1] if t else -1
            n = sellers[t] if t < len(sellers) else -1
            q = priced[u-1] if u else -1
            left, right = _norm(text[j][:a]), _norm(text[j][b:])
            tail = NUM.sub("", text[j][a:b]) + text[j][b:b+25]
            buyer = (left[-115:] + " метка " + right[:115]).strip()
            prev = (norm[q][-90:] + " ответ " if p != q else "") + norm[p][-120:]
            reaction = norm[n][:135]
            f = ["bias", "mag" + str(int(np.floor(np.log10(x)))),
                 "count" + str(min(counts[j], 4)), "position" + str(min(k, 4))]
            f += ["round" + str(z) for z in (10, 100, 1000) if x % z == 0]
            tests = {
                "first": k == 0, "last": k == len(hits)-1, "alone": not left and not right,
                "start": not left, "end": not right, "question": "?" in right[:40],
                "currency": RUB.match(tail), "scale": K.match(tail), "unit": UNIT.match(tail),
                "bid": BID.search(buyer), "ask": ASK.search(buyer), "price": PRICE.search(buyer),
                "za": re.search(r"\bза\s*$", left), "po": re.search(r"\bпо\s*$", left),
                "limit": re.search(r"\b(?:до|максимум|около|не больше|в пределах)\s*$", left),
                "accept": YES.search(reaction), "reject": NO.search(reaction),
                "directprev": p >= 0 and p == j-1, "directnext": n == j+1,
                "noseller": p < 0, "noreply": n < 0, "sellerask": "?" in norm[p],
                "buyerbefore": x in amounts[:k], "buyerafter": x in amounts[k+1:],
                "sellerbefore": any(x in prices[h] for h in priced[:u]),
                "sellerafter": any(x in prices[h] for h in priced[u:]),
            }
            f.extend(name for name, flag in tests.items() if flag)
            _relative(f, "prev", x, prices.get(q, []))
            _relative(f, "next", x, prices.get(n, []))
            _relative(f, "buyer", x, [v for v in amounts[:k] if 0 < v < np.inf])
            lw, rw = left.split(), right.split()
            for width in (1, 2, 3):
                f += ["L_" + "_".join(lw[-width:]), "R_" + "_".join(rw[:width])]
            f.append("LR_" + "_".join(lw[-1:] + ["X"] + rw[:1]))
            f += [a1 + "_" + a2 for a1 in ("bid", "za", "limit", "question", "alone")
                  for a2 in ("accept", "reject", "prev_lower", "prev_equal") if a1 in f and a2 in f]
            yield i, buyer, prev or "пусто", reaction or "пусто", " ".join(f)


def _matrix(examples, vecs=None):
    cols = list(zip(*examples))
    fitting = vecs is None
    if fitting:
        df = 3 if len(examples) >= 100 else 1
        word = dict(min_df=df, ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\w+|[?!]")
        vecs = [TfidfVectorizer(**word),
                TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=df, sublinear_tf=True),
                TfidfVectorizer(**word), TfidfVectorizer(**word),
                TfidfVectorizer(analyzer="char", ngram_range=(3, 4), min_df=df, sublinear_tf=True),
                CountVectorizer(binary=True, min_df=df, tokenizer=str.split, token_pattern=None)]
    blocks = []
    for v, col, weight in zip(vecs, (1, 1, 2, 3, 3, 4), (1.5, 1.8, .8, 1.1, .9, .45)):
        block = v.fit_transform(cols[col]) if fitting else v.transform(cols[col])
        blocks.append(block * weight)
    return hstack(blocks, format="csr"), vecs


def fit(train, data):
    examples = list(_examples(train, data))
    keys, raw = data[:2]
    y = np.array([raw[i] == train[keys[i]]["target"] for i, *_ in examples], dtype=int)
    if len(np.unique(y)) < 2:
        return None, float(y[0]) if len(y) else 0.0
    X, vecs = _matrix(examples)
    clf = LogisticRegression(solver="liblinear", C=3, tol=1e-3, max_iter=200, random_state=0)
    return vecs, clf.fit(X, y)


def apply(model, rows, data):
    out = np.zeros(len(data[0]), dtype=float)
    examples = list(_examples(rows, data))
    if examples:
        vecs, clf = model
        idx = [e[0] for e in examples]
        out[idx] = clf if vecs is None else clf.predict_proba(_matrix(examples, vecs)[0])[:, 1]
    return out


if __name__ == "__main__":
    import unittest

    class DialogTests(unittest.TestCase):
        def test_alignment(self):
            turns = [(True, "700"), (False, r"\u0700 700 700")]
            hits = _align(turns, [0, 1, 2], ["0700", "700", "700"])
            self.assertEqual(hits, [(1, 1, 7, 10), (2, 1, 11, 14)])

        def test_model(self):
            def row(text, target, vertical="Services"):
                messages = [{"side": True, "text": "Цена 8 тыс рублей"},
                            {"side": False, "text": text}, {"side": True, "text": "Договорились"}]
                return dict(vertical=vertical, payload=json.dumps(messages), target=target)
            rows = {"a": row("<700> За 6000 сделаете?", "6000"),
                    "b": row("Нужно 3 часа", "NONE"), "c": row("6000", "6000", "Auto")}
            data = (np.array(["a", "b", "c"]), np.array(["6000", "3", "6000"]),
                    np.array([6000, 3, 6000]), None)
            model = fit(rows, data)
            p = apply(model, rows, data)
            self.assertGreater(p[0], p[1])
            self.assertEqual(p[2], 0)
            np.testing.assert_array_equal(p, apply(model, rows, data))

    unittest.main()
