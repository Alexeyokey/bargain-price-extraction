"""service9.py — консервативные поправки к логитам для категории Services."""
import json
import re
from collections import defaultdict

import numpy as np

_S = re.search
_CASH = r"^(?:₽|руб(?:лей|ля|ль)?\b\.?|р\b\.?|тыс(?:яч[аиу]?)?\b\.?|[тt]\.\s*р\.?|[кk]\b)\s*"
_UNIT = (r"(?:час(?:а|ов)?|ч|мин(?:ут[аы]?)?|секунд[ыа]?|дн(?:я|ей)|день|сут(?:ки|ок)?|"
         r"недел[июья]|мес(?:яц(?:а|ев)?)?|год(?:а)?|лет|утра|вечера|ночи|дня)")
_COUNT = (r"(?:кв\.?\s*м(?:етр\w*|[²2])?|м[²³23]?|метр\w*|км|см|мм|кг|тонн\w*|куб\w*|"
          r"штук\w*|шт|чел(?:овек\w*)?|этаж\w*|комнат\w*|комн|точек|точки|мест\w*|"
          r"рейс\w*|раз[а]?|машин\w*|заказ\w*|ок(?:он|на)|двер\w*|лист\w*|фото|заняти\w*)")
_PAY = (r"\b(?:бюджет\w*|максимум|потолок|лимит|рассчитыва[юе]\w*|готов[аы]?\s+"
        r"(?:за)?платить|могу\s+(?:дать|предложить|заплатить|оплатить)|"
        r"заплачу|доплачу|дам|предлагаю|выделил[аи]?|готов[аы]?\s+отдать)"
        r"(?:\s+[\w-]+){0,3}[\s:—=-]*$")
_BID = (r"\b(?:давайте|договоримся|уложимся|уложитесь|сделаете|сможете|возьметесь|"
        r"согласны|готовы|можно|получится|согласитесь)(?:\s+[\w-]+){0,2}\s+за\s*$")
_ACCEPT = (r"^(?:вас\s+|вам\s+|вы\s+)?(?:устроит|подойдет|пойдет|согласны|сможете|"
           r"сделаете|возьметесь|согласитесь|договоримся|потяну|заплачу|дам)\b")
_PROVIDER = (r"\b(?:сделаю|выполню|сделаем|выполним|беру|берем|работаю|работаем|"
             r"могу\s+(?:сделать|выполнить)|готов[аы]?\s+(?:выполнить|сделать)|"
             r"мои\s+услуги|мой\s+тариф)(?:\s+[\w-]+){0,4}[\s:—=-]*$")
_PAST = (r"\b(?:предлагали|предложили|предлагают|наш[её]л(?:а)?|нашли|платил[аи]?|делали|"
         r"заказывал[аи]?|обошлось|насчитали|оценили|просили|брали|стоило|"
         r"говорили|писали|сказали|озвучили|в\s+объявлении|у\s+других|"
         r"другие\s+\w+|в\s+прошлый\s+раз)(?:\s+[\w-]+){0,4}[\s:—=-]*$")
_CHECK = (r"\b(?:правильно\s+понимаю|я\s+так\s+понял[а]?|вы\s+имеете\s+в\s+виду|"
          r"получается|выходит|у\s+вас|ваша\s+цена|стоимость\s+будет|это)"
          r"(?:\s+[\w-]+){0,3}[\s:—=-]*$")
_TOTAL = r"(?:за\s+(?:все|оба|обе|весь\s+заказ|весь\s+объем)|под\s+ключ|все\s+вместе|в\s+сумме|итого)"
_RATE = rf"(?:за|в|/)\s*(?:один\s+|одну\s+)?(?:{_UNIT}|{_COUNT})\b"
_REACT = (r"\b(?:мало|слишком\s+дешево|за\s+столько\s+не|за\s+эти\s+деньги\s+не|"
          r"дешевле\s+не|ниже\s+не|не\s+соглашусь|согласен|согласна|по\s+рукам|"
          r"договорились|меня\s+устраивает|так\s+дешево\s+не)\b")


def _norm(s):
    return " ".join(s.lower().replace("ё", "е").split())


def _mask(s):
    return re.sub(r"<[^>]*>|\\u[0-9a-fA-F]{4}", lambda m: " " * len(m[0]), s or "")


def _turns(row, indices, raw):
    turns = []
    for msg in json.loads(row["payload"]):
        s = _mask(msg.get("text"))
        if not s.strip():
            continue
        side = bool(msg["side"])
        if turns and turns[-1][0] == side:
            turns[-1][1] += "\n" + s
        else:
            turns.append([side, s, []])
    # Курсор движется только после успешного совпадения покупателя.
    t, pos = 0, 0
    for i in indices:
        x = str(raw[i])
        if not x.strip():
            continue
        pat = re.compile((r"(?<!\d)" if x[0].isdigit() else "") + re.escape(x)
                         + (r"(?!\d)" if x[-1].isdigit() else ""))
        for j in range(t, len(turns)):
            seller, s, hits = turns[j]
            if seller:
                continue
            m = pat.search(s, pos if j == t else 0)
            if m:
                hits.append((i, m.start(), m.end()))
                t, pos = j, m.end()
                break
    return turns


def _local(left, x, right, value, echo, before, after):
    l = _norm(re.split(r"[!?;]|\.\s+|,\s*(?:а|но)\s+", left.lower())[-1][-100:])
    r = _norm(right[:90])
    x = _norm(x)
    suffix = re.sub(r"^[\d\s.,]+", "", x)
    cash = bool(_S(_CASH, suffix) or _S(_CASH, r))
    r = re.sub(_CASH, "", r, count=1)
    unit = _S(rf"^(?:{_UNIT}|{_COUNT})(?!\w)", suffix or r)
    clock = _S(r"\d{1,2}:\s*$", before) or _S(r"^\s*:\d{2}\b", after)
    size = _S(r"\d\s*[хx×]\s*$", before) or _S(r"^\s*[хx×]\s*\d", after)
    delta = _S(r"\b(?:скидк\w*|скинете|сбросите|уступите|дешевле)\s+(?:на\s+)?$", l)
    delta = delta or _S(r"^(?:дешевле|скидк\w*|процент\w*)\b", r)
    if (not cash and (unit or clock or size)) or r.startswith("%") or "%" in x:
        return [0., -1.9, 0., 0.], False, False
    if delta or _S(r"\b(?:аванс|задаток|предоплат[ау])\s*(?:в\s+размере\s+)?$", l):
        return [0., -1.25, 0., 0.], False, False
    if not cash and 0 <= value <= 24 and _S(r"\b(?:к|в|после|до)\s*$", l):
        if not _S(_PAY, l) and not _S(_ACCEPT, r):
            return [0., -.85, 0., 0.], False, False

    pay = bool(_S(_PAY, l))
    bid = bool(_S(_BID, l) or _S(_ACCEPT, r))
    provider = _S(_PROVIDER, l) or _S(r"^(?:я\s+|мы\s+)?(?:сделаю|выполню|сделаем|выполним)\b", r)
    past = _S(_PAST, l) or _S(r"^(?:мне\s+)?(?:предлагали|делали|предлагают|сделают)\b", r)
    check = _S(_CHECK, l) or _S(r"^(?:это\s+за|верно|правильно|получается|у\s+вас)\b", r)
    total = bool(_S(_TOTAL + r"[\s:—=-]*$", l) or _S("^" + _TOTAL + r"\b", r))
    rate = bool(_S(r"\bпо\s*$", l) or _S("^" + _RATE, r))
    material = bool(_S(r"\b(?:на\s+)?материал\w*[\s:—=-]*$", l)
                    or _S(r"^(?:на|за)\s+материал\w*\b", r))
    part = rate or material or bool(_S(r"\bза\s+работу\s*$", l) or _S(r"^за\s+работу\b", r))
    a = 1.45 if pay else 1.05 if bid else 0.
    c = d = 0.
    if provider:
        a, c = 0., -1.65
    elif past:
        a, c = 0., -1.55
    elif check and not pay:
        a, c = 0., -1.05
    elif echo and not (pay or bid) and ("?" in r or not l):
        c = -.85
    elif not a and _S(r"\b(?:давайте|предложу|хотелось\s+бы)\s*$", l):
        a = .85
    if c == 0:
        if total and a:
            d = .55
        elif material and not pay:
            d = -.65
        elif rate and not a:
            d = -.3
    return [a, 0., c, d], total, part


def signals(rows, data):
    """Столбцы: предложение, нецена, чужая цена, реакция/структура суммы."""
    keys, raw, values, probs = data
    out = np.zeros((len(keys), 4), dtype=float)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if rows.get(str(key), {}).get("vertical") == "Services":
            groups[str(key)].append(i)
    for key, ids in groups.items():
        turns = _turns(rows[key], ids, raw)
        for t, (seller, s, hits) in enumerate(turns):
            if seller or not hits:
                continue
            prev = _norm(turns[t - 1][1]) if t else ""
            nxt = _norm(turns[t + 1][1]) if t + 1 < len(turns) else ""
            totals, parts, eligible = [], [], []
            for k, (i, start, end) in enumerate(hits):
                lo = hits[k - 1][2] if k else 0
                hi = hits[k + 1][1] if k + 1 < len(hits) else len(s)
                x = s[start:end]
                echo = bool(_S(r"(?<!\d)" + re.escape(_norm(x)) + r"(?!\d)", prev))
                out[i], total, part = _local(s[lo:start], x, s[end:hi], values[i],
                                             echo, s[:start][-16:], s[end:end + 16])
                if out[i, 1] < 0 or out[i, 2] < 0:
                    continue
                eligible.append(i)
                if total:
                    totals.append(i)
                elif part:
                    parts.append(i)
                if k:
                    j = hits[k - 1][0]
                    gap = re.sub(_CASH, "", _norm(s[lo:start]), count=1)
                    if (j in eligible and gap in ("-", "–", "—", "до") and values[j] < values[i]
                            and max(out[j, 0], out[i, 0]) > 0):
                        out[i, 0] = max(out[i, 0], out[j, 0])
                        out[j, 0] = -.65
                        out[i, 3] += .35
            if len(totals) == 1 and parts:
                target = totals[0]
                if any(out[i, 0] > 0 for i in parts + totals):
                    out[target, 3] += .8
                    for i in parts:
                        if values[i] != values[target]:
                            out[i, 3] -= 1.1
            if eligible and _S(_REACT, nxt):
                bids = [i for i in eligible if out[i, 0] > 0]
                pool = totals if len(totals) == 1 else bids or eligible
                if len({values[i] for i in pool}) == 1:
                    i = pool[-1]
                    if out[i, 0] > 0 or (len(hits) == 1 and values[i] >= 100):
                        out[i, 3] += .65
    return np.clip(out, -2., 2.)


if __name__ == '__main__':
    import unittest

    class TestServices(unittest.TestCase):
        def run_case(self, messages, literals, vertical="Services"):
            payload = [{"side": side, "text": text} for side, text in messages]
            rows = {"x": {"vertical": vertical, "payload": json.dumps(payload)}}
            n = len(literals)
            data = (np.array(["x"] * n), np.array(literals),
                    np.array(literals, float), np.full((n, 4), .5))
            return signals(rows, data)

        def test_order(self):
            z = self.run_case([(True, "5000"), (False, r"<5000> \u5000 мне предлагали 5000"),
                               (True, "И что?"), (False, "Заплачу 5000"), (True, "Мало")], ["5000"] * 2)
            self.assertTrue(z[0, 2] < 0 < z[1, 0] and z[1, 3] > 0)

        def test_units(self):
            z = self.run_case([(False, "За 3 часа сделаете за 2500?")], ["3", "2500"])
            self.assertTrue(z[0, 1] < 0 < z[1, 0])

        def test_roles(self):
            for text in ("Сделаю за 4500", "У вас 4500?", "Мне предложили 4500"):
                self.assertLess(self.run_case([(False, text)], ["4500"])[0, 2], 0)

        def test_bundle(self):
            z = self.run_case([(False, "Предлагаю по 800 за час, за всё 3200")], ["800", "3200"])
            self.assertTrue(z[0, 3] < 0 < z[1, 3])

        def test_range(self):
            z = self.run_case([(False, "Бюджет от 4000 до 6000")], ["4000", "6000"])
            self.assertTrue(z[0, 0] < 0 < z[1, 0])

        def test_other(self):
            self.assertFalse(self.run_case([(False, "Дам 7000")], ["7000"], "Goods").any())

    unittest.main()
