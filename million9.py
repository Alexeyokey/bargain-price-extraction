import json
import re
import unittest
from collections import defaultdict

_U = "один два три четыре пять шесть семь восемь девять".split()
_E = "десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
_D = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
_H = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
_NUM = {w: i * k for words, start, k in ((_U, 1, 1), (_E, 10, 1), (_D, 2, 10), (_H, 1, 100))
        for i, w in enumerate(words, start)}
_NUM.update(одна=1, одно=1, две=2, полтора=1.5, полторы=1.5, пол=0.5)
_W = "(?:" + "|".join(sorted(_NUM, key=len, reverse=True)) + ")"
_N = rf"(?:\d{{1,3}}(?:\s*[.,]\s*\d{{1,3}})?|{_W}(?:\s+{_W}){{0,2}})"
_F = r"(?:половин(?:ой|а|у|ы)|четвертью|четверть|три\s+четверти|[13]\s*/\s*[24]|[½¼¾])"
_FULL = r"(?:миллион(?:а|ов|у|ом|ы)?|лям(?:а|ов)?)"
_M = rf"(?:{_FULL}|м\s*\.?\s*л\s*\.?\s*н(?:а|ов)?|милл?)"
_K = r"(?:тысяч(?:а|и|у|ами)?|т\s*\.?\s*ы\s*\.?\s*с|т(?:\s*\.?\s*р)?|[кk])"
_PRICE = re.compile(
    rf"(?<!\w)(?:(?P<n>{_N})\s*(?:(?:с|и)?\s*(?P<f>{_F})\s*)?"
    rf"(?P<u>{_M}|м)|(?P<implicit>{_FULL}))"
    rf"(?:\s*\.?\s*(?P<op>[+,]|плюс\b|и\b)?\s*"
    rf"(?:(?:с\s*)?(?P<post>{_F})|(?P<t>\d{{1,3}}[\s.]\d{{3}}|\d{{4,6}}|{_N})"
    rf"(?:\s*(?P<v>{_M}|{_K}))?))?(?!\w)", re.I)
_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")


def _number(s):
    if not s:
        return 1
    if s[0].isdigit():
        return float(re.sub(r"\s", "", s).replace(",", "."))
    return sum(_NUM[w] for w in s.lower().split())


def _fraction(s):
    s = re.sub(r"\s", "", (s or "").lower())
    if not s:
        return 0
    if s in ("¾", "3/4", "тричетверти"):
        return .75
    return .25 if s.startswith("четвер") or s in ("¼", "1/4") else .5


def _amount(m):
    n = _number(m["n"])
    t, v, op = m["t"], m["v"], (m["op"] or "").lower()
    if m["implicit"] and not (t or m["post"]):
        return 0
    if m["f"] and m["post"] or n <= 0:
        return 0
    total = (n + _fraction(m["f"]) + _fraction(m["post"])) * 1_000_000
    if not t:
        return round(total)
    grouped = re.fullmatch(r"\d{1,3}[\s.]\d{3}|\d{4,6}", t)
    x = int(re.sub(r"\D", "", t)) if grouped else _number(t)
    if v and re.fullmatch(_M, v, re.I):
        if op not in ("+", "плюс") or grouped:
            return 0
        total += x * 1_000_000
    elif grouped:
        if v or 1900 <= x <= 2100 or x >= 1_000_000:
            return 0
        total += x
    else:
        if x >= 1000 or not v and (x < 10 or op == ","):
            return 0
        total += x * 1000
    return round(total)


_BAD = re.compile(
    r"\b(?:объявлен\w*|выстав\w*|указан\w*|просите|хотите|стоил\w*|стоит|"
    r"продавал\w*|покупал\w*|купил\w*|продал\w*|оцен\w*|предлагали|предлагают|"
    r"кадастр\w*|площад\w*|пробег\w*|взнос\w*|доплат\w*|ставк\w*|платеж\w*|"
    r"остаток|ремонт\w*|аренд\w*|ваша\s+цена|цена\s+продавца)\b")
_AFTER = re.compile(
    r"^(?:[²³%]|кв\.?\s*м|квадрат\w*|метр\w*|см|мм|км|соток|га|года?|лет|"
    r"процент\w*|годовых|в\s+месяц|ежемесячно|на\s+ремонт|доплат\w*|взнос\w*|"
    r"стоит|просите|хотите|в\s+объявлении|за\s+метр)(?!\w)")
_BID = re.compile(
    r"\b(?:дам|даю|предлагаю|предложу|могу\s+(?:дать|предложить)|готов[аы]?|"
    r"заберу|возьму|куплю|беру|выкуплю|бюджет\w*|максимум|потолок|"
    r"на\s+руках|в\s+наличии|располагаю|имеется|наличными|моя\s+цена|рассмотрите|рассмотрит[еь]|уступите|отдадите)"
    r"\b[^\d!?;]{0,32}$")
_TAKE = re.compile(
    r"^(?:(?:руб(?:лей|ля)?|р|₽|наличными|налом|сегодня|сразу|за\s+нал)\.?\s*){0,3}"
    r"(?:заберу|возьму|куплю|беру|готов[аы]?|дам|отдадите|уступите|продадите|"
    r"устроит|подойдет|подойдёт|могу\s+(?:дать|предложить|заплатить)|рассмотрите|согласны|реально|можно\s+забрать)\b")


def _context(left, right, short=False):
    l, r = left[-90:].lower(), right[:75].lower()
    if re.search(r"(?:\d\s*(?:[-–—/]|или|до|по)|\bот|\d[.,:/])\s*$", l):
        return 0
    if re.match(r"\s*(?:[-–—/]|или\b|до\b|по\b)\s*\d|[.,:/]\d", r):
        return 0
    l = re.split(r"[!?;\n]|,(?!\d)|\.\s+", l)[-1].strip()
    r = r.lstrip(" \t.,:!—-")
    if _BAD.search(l) or _AFTER.match(r):
        return 0
    if re.search(r"\b(?:не\s+дам|не\s+куплю|не\s+готов|дороже|дешевле)\s*$", l):
        return 0
    za = bool(re.search(r"\bза\s*$", l))
    cash = bool(re.match(r"(?:наличными|налом|за\s+нал|руб(?:лей|ля)?\b|₽)", r))
    strong = bool(_BID.search(l) or _TAKE.match(r) or za and r.startswith("?"))
    if short and not (za or cash or _TAKE.match(r) or
                      re.search(r"\b(?:дам|предлагаю|бюджет|максимум)\s*$", l)):
        return 0
    if strong:
        return 2
    return int(za or cash or bool(re.search(r"\b(?:торг\s+до|наличными|есть|за)\s*$", l)))


def _locations(text, literal):
    if not literal:
        return
    a = r"(?<!\d)" if literal[0].isdigit() else ""
    b = r"(?!\d)" if literal[-1].isdigit() else ""
    yield from re.finditer(a + re.escape(literal) + b, text)


def _aligned(text, candidates):
    cursor = 0
    for literal, value, score in candidates:
        match = next(_locations(text[cursor:], literal), None)
        if match is None:
            continue
        a, b = cursor + match.start(), cursor + match.end()
        yield a, b, literal, value, score
        cursor = b


def _choose(row, candidates, old):
    original = "\0".join(x.get("text") or "" for x in json.loads(row["payload"])
                         if x.get("side") is False)
    text = _MASK.sub(lambda m: " " * len(m[0]), original)
    aligned = list(_aligned(text, candidates))
    anchors = [(p, a, b) for a, b, raw, _, p in aligned if raw == old]
    if old != "NONE" and not anchors:
        anchors = [(0, m.start(), m.end()) for m in _locations(text, old)]
    if anchors:
        peak = max(x[0] for x in anchors)
        anchors = [(a, b) for p, a, b in anchors if p == peak]
    offers, covered = [], []
    for m in _PRICE.finditer(text):
        a, b = m.span()
        amount = _amount(m)
        if not amount or original[a:b] != text[a:b]:
            continue
        left = text[:a].rsplit("\0", 1)[-1]
        right = text[b:].split("\0", 1)[0]
        grade = _context(left, right, (m["u"] or "").lower() == "м")
        covered.append((a, b))
        if not grade:
            continue
        parts = [p for i, j, _, _, p in aligned if a <= i and j <= b]
        whole = any(i == a and j == b for i, j, *_ in aligned)
        confidence = max(parts, default=0)
        if old != "NONE":
            if anchors and all(a <= i and j <= b and (i, j) != (a, b) for i, j in anchors):
                offers.append((amount, confidence, a, b))
        elif grade == 2 and (not whole or confidence >= .45):
            offers.append((amount, confidence, a, b))
    if not offers:
        return old
    amount, _, a, b = max(offers)
    for i, j, _, value, score in aligned:
        if any(s <= i and j <= e for s, e in covered):
            continue
        left = text[:i].rsplit("\0", 1)[-1]
        right = text[j:].split("\0", 1)[0]
        if value > amount and (score >= .45 or _context(left, right) == 2):
            return old
    return original[a:b]


def apply(rows, data, pred):
    grouped = defaultdict(list)
    for key, raw, value, probs in zip(*data):
        grouped[str(key)].append((str(raw), float(value), sum(map(float, probs)) / 4))
    result = {}
    for key, row in rows.items():
        old = pred.get(key, "NONE")
        result[key] = (_choose(row, grouped.get(str(key), ()), old)
                       if row.get("vertical") in ("Realty", "Transport") else old)
    return result


if __name__ == '__main__':
    class MillionTests(unittest.TestCase):
        def run_case(self, text, raw=(), old="NONE", vertical="Realty", seller=""):
            payload = [{"side": True, "text": seller}, {"side": False, "text": text}]
            rows = {"x": dict(vertical=vertical, payload=json.dumps(payload))}
            data = (["x"] * len(raw), raw, [0] * len(raw), [[.02] * 4] * len(raw))
            return apply(rows, data, {"x": old})["x"]

        def test_grammar(self):
            for price in ("2 млн 350", "1 миллион 200 тысяч", "2,5 млн", "1 м л н 250 тыс",
                          "два миллиона триста тысяч", "полтора миллиона", "2 с половиной млн",
                          "1 млн. + 250 000", "3 миллиона с половиной", "2млн300тыс", "1,8 м"):
                with self.subTest(price=price):
                    self.assertEqual(self.run_case(f"За {price} заберу!"), price)

        def test_extension(self):
            self.assertEqual(self.run_case("Дам 2 млн 300.", ["2", "300"], "300"), "2 млн 300")
            self.assertEqual(self.run_case("Дам 2 млн 300", ["2", "300"], "700"), "700")
            self.assertEqual(self.run_case("Дам 2 млн 300", vertical="Goods"), "NONE")

        def test_exclusions(self):
            for s in ("Куплю 2 м²", "Дам 2 м 30 см", "За 2-3 млн заберу", "Пробег 1 млн км",
                      "В объявлении 3 млн", "Взнос 1 млн 200", "Дам 2 млн или 3 млн",
                      r"Дам \u1234 млн", "За 2 млн 300 кв. м", "Готов 2 млн процентов"):
                self.assertEqual(self.run_case(s), "NONE", s)

        def test_occurrences(self):
            s = r"<2> \u0032 Цена 2. Дам 2 млн 300"
            self.assertEqual(self.run_case(s, ["2", "2", "300"], "300"), "2 млн 300")
            self.assertEqual(self.run_case("Здравствуйте", seller="Дам 3 млн 200"), "NONE")
            self.assertEqual(self.run_case("Дам 2 млн 100, максимум 2 млн 500"), "2 млн 500")

    unittest.main()
