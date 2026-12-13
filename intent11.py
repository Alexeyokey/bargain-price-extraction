import json
import re
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


_HIDDEN = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")
_NUMBER = re.compile(r"\d+(?:[ \t\u00a0\u202f]+\d+)*")
_TOKEN = re.compile(r"[а-яa-z]+|[?!%₽]")
_MARK = re.compile(r"\bСУММА\b")
_ROLE = re.compile(r"(?:покупатель|продавец|buyer|seller)\s*:", re.I)


def _hide(text):
    return _HIDDEN.sub(lambda m: " " * len(m.group()), text or "")


def _normalize(text):
    text = _NUMBER.sub(" число ", text.lower().replace("ё", "е"))
    return " ".join(text.split())


def _services(row):
    return str(row.get("vertical", "")).strip().casefold() in {
        "услуги", "services"
    }


def _align(row, indices, raw):
    messages = json.loads(row.get("payload") or "[]")
    buyer = "\0".join(
        _hide(m.get("text")) for m in messages if m.get("side") is False
    )
    cursor = 0
    for i in indices:
        literal = str(raw[i])
        if not literal.strip():
            yield i, None
            continue
        pattern = re.escape(literal)
        if literal[0].isdigit():
            pattern = r"(?<!\d)" + pattern
        if literal[-1].isdigit():
            pattern += r"(?!\d)"
        match = re.compile(pattern).search(buyer, cursor)
        if match is None:
            yield i, None
            continue
        a, b = match.span()
        cursor = b
        left = buyer[max(0, a - 160):a].rsplit("\0", 1)[-1]
        right = buyer[b:b + 160].split("\0", 1)[0]
        yield i, (_normalize(left), _normalize(right))


_RULES = [
    r"\bза\s+метка\b",
    r"\b(?:до|максимум|предел|не больше|не более)\s+метка\b",
    r"\b(?:бюджет|рассчитываю|располагаю|укладываюсь)\b.{0,30}метка",
    r"\b(?:могу|готов[аы]?|предлагаю|предложу|дам|даю)\b.{0,35}метка",
    r"\b(?:заплачу|оплачу|отдам|возьму|закажу|заберу)\b.{0,30}метка",
    r"\b(?:давайте|давай|согласен|согласна|договоримся)\b.{0,25}метка",
    r"метка.{0,30}\b(?:устроит|пойдет|согласны|нормально|норм|ок)\b",
    r"метка.{0,35}\b(?:сделаете|сможете|возьметесь|приедете|выполните)\b",
    r"\b(?:сделаете|сможете|возьметесь|можно|реально)\b.{0,35}метка",
    r"\b(?:если|может|хотя бы|хотябы)\b.{0,20}метка",
    r"\b(?:скинете|снизите|уступите|подвинетесь|скидк\w*)\b.{0,30}метка",
    r"\b(?:стоимость|цена|стоит|стоят|расценки|прайс)\b.{0,24}метка",
    r"метка.{0,20}\b(?:стоит|стоимость|цена|это|верно|правильно)\b",
    r"\b(?:сколько|почем|какая цена|во сколько)\b.{0,40}метка",
    r"\b(?:вы писали|вы сказали|у вас|в объявлении|указано)\b.{0,35}метка",
    r"\b(?:дорого|дороговато|много|перебор)\b.{0,20}метка|метка.{0,20}дорог",
    r"метка\s*(?:₽|р\b|руб\w*|тыс\w*|к\b)",
    r"метка\s*(?:%|процент\w*)",
    r"метка\s*(?:ч\b|час\w*|мин\w*|дн\w*|день|сут\w*|недел\w*|месяц\w*|лет\b)",
    r"метка\s*(?:м\b|м2\b|км\b|см\b|мм\b|кг\b|тонн\w*|шт\w*|кв\w*|метр\w*)",
    r"метка\s*(?:чел\w*|комнат\w*|этаж\w*|мест\w*|раз\b|год\w*)",
    r"метка\s*(?:янв|фев|мар|апр|мая|июн|июл|авг|сен|окт|ноя|дек|числа)",
    r"(?:число\s*[:./]\s*метка|метка\s*[:./]\s*число)",
    r"(?:число\s*[-–—]\s*метка|метка\s*[-–—]\s*число)",
    r"\b(?:телефон|номер|ватсап|whatsapp|звоните|адрес|дом|квартира)\b.{0,25}метка",
    r"\b(?:в|к|после|около)\s+метка\s*(?:час|утра|вечера|:|$)",
    r"метка\s*(?:руб\w*|р\b|₽)?\s*(?:за|в)\s+(?:час|день|месяц|метр|штуку)",
    r"\b(?:от|начиная с)\s+метка\b",
    r"\b(?:на|минус)\s+метка\s*(?:руб\w*|р\b|₽)?\s*(?:дешевле|меньше|скидк)",
]
_RULES = tuple(re.compile(p) for p in _RULES)


def _features(context, pair):
    context = _normalize(_MARK.sub(" метка ", _hide(context)))
    before, marker, after = context.partition("метка")
    if pair is None:
        left = _ROLE.split(before)[-1] if marker else ""
        right = _ROLE.split(after)[0] if marker else ""
    else:
        left, right = pair
    left, right = left.strip(), right.strip()
    local = f"{left[-85:]} метка {right[:85]}".strip()
    if marker:
        context = f"{before[-180:]} метка {after[:150]}"
    else:
        context = context[:330]
    lt, rt = _TOKEN.findall(left), _TOKEN.findall(right)
    anchors = [f"л{j}_{w}" for j, w in enumerate(reversed(lt[-4:]))]
    anchors += [f"п{j}_{w}" for j, w in enumerate(rt[:4])]
    words = " ".join([context, "граница", local, "граница", *anchors])
    flags = [bool(p.search(local)) for p in _RULES]
    flags.extend([
        "?" in local, "?" in right[:15], "!" in local,
        not lt, not rt, len(lt) + len(rt) <= 3,
        "число" in left, "число" in right,
        bool(re.search(r"\bне\s+\w+\s*$", left)),
        bool(re.match(r"^[\s?!.,]*$", right)),
        bool(re.search(r"\bза\s*$", left)) and "?" in right,
    ])
    return words, local, flags


def score(train, queries, data, contexts):
    """Fit on labeled Services occurrences and return global query probabilities."""
    keys, raw, _, _ = data
    result = np.full(len(keys), np.nan, dtype=float)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if key in train or key in queries:
            groups[key].append(i)

    examples, labels, output_indices = [], [], []
    for rows, fitting in ((train, True), (queries, False)):
        for key, indices in groups.items():
            if key not in rows or not _services(rows[key]):
                continue
            row = rows[key]
            for i, pair in _align(row, indices, raw):
                if not contexts[i] or not _hide(contexts[i]).strip():
                    continue
                examples.append(_features(contexts[i], pair))
                if fitting:
                    target = row["target"]
                    labels.append(int(target != "NONE" and str(raw[i]) == target))
                else:
                    output_indices.append(i)

    n = len(labels)
    if not n or not output_indices:
        return result
    y = np.asarray(labels, dtype=np.int32)
    if y.min() == y.max():
        result[output_indices] = (y.sum() + 0.5) / (n + 1)
        return result

    words, local, flags = zip(*examples)
    blocks = []
    for texts, options in [
        (words, dict(analyzer="word", ngram_range=(1, 3),
                     token_pattern=r"(?u)\b\w+\b|[?!%₽]", max_features=28000)),
        (local, dict(analyzer="char", ngram_range=(3, 5), max_features=35000)),
    ]:
        vectorizer = TfidfVectorizer(
            **options, min_df=2 if n >= 50 else 1,
            sublinear_tf=True, lowercase=False, dtype=np.float64
        )
        vectorizer.fit(texts[:n])
        blocks.append(vectorizer.transform(texts))
    blocks.append(csr_matrix(np.asarray(flags, dtype=float) * 0.65))
    X = hstack(blocks, format="csr")
    model = LogisticRegression(
        C=3.0, solver="liblinear", intercept_scaling=4,
        max_iter=250, tol=1e-4, random_state=0
    )
    model.fit(X[:n], y)
    result[output_indices] = model.predict_proba(X[n:])[:, 1]
    return result


if __name__ == '__main__':
    import unittest

    class TestIntent(unittest.TestCase):
        def test_alignment(self):
            payload = [
                {"side": True, "text": "1234"},
                {"side": False, "text": r"<1234> \u1234 за 1234?"},
                {"side": False, "text": None},
                {"side": False, "text": "бюджет 1234 рублей"},
            ]
            row = {"payload": json.dumps(payload)}
            pairs = list(_align(row, [0, 1], ["1234", "1234"]))
            self.assertEqual(pairs[0][1], ("за", "?"))
            self.assertEqual(pairs[1][1], ("бюджет", "рублей"))

        def test_scoring(self):
            train, queries, keys, raw, contexts = {}, {}, [], [], []
            for j in range(20):
                k, amount = str(j), str(100 + j)
                bid = j % 2 == 0
                text = ("могу за {} заказать?" if bid else "нужно {} штук")
                row = {"vertical": "Услуги", "payload": json.dumps(
                    [{"side": False, "text": text.format(amount)}])}
                if j < 16:
                    train[k] = dict(row, target=amount if bid else "NONE")
                else:
                    queries[k] = row
                keys.append(k)
                raw.append(amount)
                contexts.append(text.format("СУММА"))
            queries[keys[-1]]["vertical"] = "Транспорт"
            contexts[-2] = ""
            data = (np.array(keys), np.array(raw), np.arange(20), np.zeros((20, 4)))
            p = score(train, queries, data, contexts)
            self.assertTrue(np.isnan(p[:16]).all() and np.isnan(p[-2:]).all())
            self.assertTrue(0 < p[17] < p[16] < 1)
            changed = (*data[:2], np.zeros(20), np.ones((20, 4)))
            np.testing.assert_equal(p, score(train, queries, changed, contexts))

    unittest.main(argv=["unittest"], exit=False)
