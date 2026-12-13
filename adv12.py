import json
import re
import unittest
from collections import defaultdict

import numpy as np

_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}", re.I)
_NUM = re.compile(r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?!\d)")
_SCALE = re.compile(r"\s*(?:тыс\w*|[кk](?!\w)|т\.?\s*р\b)", re.I)
_BREAK = re.compile(r"[;\n]|(?<=[!?])|(?<!\d)\.(?!\d)|,\s*(?=(?:но|а|зато)\b)")
_CUES = {
    "hire": r"\b(?:ищу|нужен|нужна|нужно|требуется|заказать|сможете|сделаете|возьметесь|приедете|поможете)\b",
    "provide": r"\b(?:выполню|сделаю|приеду|отвезу|окажу|работаю|занимаюсь|беру|возьмусь|выезжаю|предлагаю услуги)\b",
    "pay": r"\b(?:заплачу|оплачу|плачу|дам|отдам|готова? платить|могу дать|предлагаю заплатить)\b",
    "budget": r"\b(?:бюджет\w*|рассчитыва\w*|уложиться|максимум|потолок|располагаю|выделил\w*)\b",
    "accept": r"\b(?:соглас\w*|договорились|устраивает|подходит|по рукам|берем|беру|хорошо|ладно|окей|ок)\b",
    "reject": r"\b(?:дорого|дороговато|много|откажусь|перебор|не устраивает|не подходит|не готов\w*)\b",
    "counter": r"\b(?:давайте|давай|уступите|скинете|снизите|подвинетесь|торг\w*|дешевле|вместо|хотя бы|если)\b",
    "competitor": r"\b(?:другие|другой|других|конкурент\w*|знаком\w*|нашел|нашла|нашли|предлагали|предложили|насчитали|объявлени\w*)\b",
    "reported": r"\b(?:сказал\w*|говорил\w*|написал\w*|озвучил\w*|просил\w*|обещал\w*|цитирую|по словам)\b",
    "ask_price": r"\b(?:сколько|почем|стоимость|расценк\w*|прайс\w*|какая цена|во сколько|сколько возьмете)\b",
    "quote": r"\b(?:стоит|стоить|обойдется|выйдет|получается|цена|стоимость|тариф\w*|минималка|за работу)\b",
    "ask_budget": r"\b(?:ваш бюджет|на какую сумму|сколько дадите|сколько готовы|ваша цена|сколько предлагаете)\b",
    "schedule": r"\b(?:сегодня|завтра|послезавтра|утром|вечером|днем|числа|дат[ауые]|времени|час\w*|запис\w*)\b",
    "party": r"\b(?:человек\w*|людей|гост\w*|участник\w*|детей|взросл\w*|пассажир\w*|нас|вдвоем|групп\w*)\b",
    "question": r"\?|(?:^|\s)(?:ли|можно|реально|получится|сможете)\b",
    "neg": r"\b(?:не|нет|ни|никогда|нельзя|вряд ли|кроме)\b",
    "money": r"₽|\b(?:руб\w*|тыс\w*|денег|оплат\w*|налич\w*|предоплат\w*)\b",
}
_AT = {
    "bid_left": r"\b(?:дам|заплачу|оплачу|предлагаю|могу дать|готова? отдать|бюджет)\b.{0,22}@",
    "bid_right": r"@.{0,20}\b(?:дам|заплачу|оплачу|предлагаю|устроит|пойдет|согласны|сможете|сделаете)\b",
    "for_price": r"\bза\s*(?:все\s*)?@",
    "counter_at": r"\b(?:давайте|давай|а если|может|можно|хотя бы|уступите до|скинете до)\b.{0,18}@",
    "upper": r"\b(?:до|максимум|не больше|не более|не выше|не дороже|в пределах|уложиться в)\s*@",
    "lower": r"\b(?:от|минимум|не меньше|не менее|начиная с)\s*@",
    "accept_at": r"\b(?:соглас\w*|договорились|хорошо|устраивает|подходит|ладно|ок)\b.{0,18}@|@.{0,16}\b(?:устраивает|подходит|согласен|согласна|договорились)\b",
    "reject_at": r"@.{0,16}\b(?:дорого|много|не подходит|не устраивает|не дам|не потяну)\b|\b(?:не дам|не готов\w*|не заплачу|не за)\s*(?:за\s*)?@",
    "quoted_at": r"\b(?:у вас|вы писали|вы говорили|вы просили|в объявлении|ваша цена|указано)\b.{0,24}@",
    "other_at": r"\b(?:мне предложили|мне предлагают|другие|у других|нашел|нашла|насчитали|обещали)\b.{0,28}@",
    "provider_at": r"\b(?:сделаю|выполню|приеду|отвезу|возьмусь|беру|моя цена|мой тариф)\b.{0,20}@|@.{0,16}\b(?:сделаю|выполню|возьмусь)\b",
    "price_check": r"@.{0,15}\?|\b(?:это|стоит|получается|выйдет|цена)\s*@",
    "currency": r"@\s*(?:₽|р(?:уб\w*)?\.?(?!\w)|тыс\w*|[кk](?!\w))",
    "rate": r"@.{0,14}(?:/|\bза\s+|\bв\s+)(?:час\w*|день|сутки|смен\w*|км|метр\w*|чел\w*|шт\w*|месяц\w*)\b",
    "quantity": r"@\s*(?:шт\w*|кг|тонн\w*|метр\w*|м[²³23]?|км|см|л|этаж\w*|комнат\w*|машин\w*|раз\w*|мест\w*)\b",
    "people": r"@\s*(?:чел\w*|гост\w*|челов\w*|взросл\w*|дет\w*|пассажир\w*|участник\w*)\b|\bнас\s*@",
    "duration": r"@\s*(?:час\w*|ч\.?|мин\w*|дн\w*|день|сут\w*|недел\w*|месяц\w*|лет|год\w*)\b",
    "month": r"@\s*(?:[-‐]?(?:го|ое|я)\s*)?(?:янв|фев|мар|апр|ма[йяе]|ию[нл]|авг|сен|окт|ноя|дек|числ)\w*",
    "date_range": r"\bс\s*@\s*(?:по|до)\b|\b(?:по|до)\s*@\s*(?:числ\w*|[-‐]?(?:го|ое))",
    "clock": r"@\s*(?:утра|вечера|ночи|дня|часов)\b|\b(?:в|к|после|около)\s*@\s*(?:ч\b|[:.])",
    "calendar_prep": r"\b(?:на|в|к|с|после|до|по)\s*@",
    "standalone": r"^\s*@\s*(?:₽|руб\w*|р\.?|тыс\w*)?\s*[.!?]?\s*$",
}
_SCOPES = ("local", "turn", "buyer_prev", "seller_prev", "seller_next")
_BASE = """aligned first last single relative same_turn_count seller_before seller_after
seller_echo seller_echo_ever seller_echo_next seller_higher seller_lower buyer_repeat
buyer_higher_before buyer_lower_before higher_other lower_other range_left range_right
date_separator time_separator quoted_span amount_log amount_round
p_lr p_cat p_expert p_neural p_mean p_spread p_other p_margin
echo_accept echo_question echo_reject counter_lower bid_after_budget
provider_quote competitor_quote calendar_party unit_money bid_consensus""".split()
_NAMES = _BASE + list(_AT) + [s + "_" + k for s in _SCOPES for k in _CUES]


def _norm(s):
    return s.lower().replace("ё", "е").replace("@", " ")


def _amounts(s):
    out = []
    for m in _NUM.finditer(s):
        x = float(re.sub(r"\s", "", m.group()).replace(",", "."))
        out.append(x * (1000 if _SCALE.match(s, m.end()) else 1))
    return out


def evidence(rows, full, idx, locations):
    """Return occurrence-aligned evidence features. Invalid locations produce zero rows."""
    keys, raw, values, probs = full
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    result = np.zeros((len(idx), len(_NAMES)), dtype=np.float32)
    wanted, groups = defaultdict(list), defaultdict(list)
    for r, i in enumerate(idx):
        if 0 <= i < len(keys):
            wanted[int(i)].append(r)
    chats = {str(keys[i]) for i in wanted}
    for i, key in enumerate(keys):
        if str(key) in chats and i in locations:
            groups[str(key)].append(i)
    for key, ids in groups.items():
        if key not in rows:
            continue
        msgs = json.loads(rows[key]["payload"])
        clean = [_MASK.sub(lambda m: " " * len(m.group()), m.get("text") or "") for m in msgs]
        texts = [_norm(t) for t in clean]
        sellers = [j for j, m in enumerate(msgs) if m["side"] and texts[j].strip()]
        buyers = [j for j, m in enumerate(msgs) if not m["side"] and texts[j].strip()]
        amounts = {j: _amounts(texts[j]) for j in sellers}
        occ = []
        for i in ids:
            j, a, b = map(int, locations[i])
            if not (0 <= j < len(msgs) and not msgs[j]["side"] and 0 <= a < b <= len(clean[j])):
                continue
            if re.compile(re.escape(str(raw[i]))).fullmatch(clean[j], a, b) and re.search(r"\d", clean[j][a:b]):
                occ.append((j, a, b, i))
        occ.sort()
        scores = [float(np.mean(probs[i])) for _, _, _, i in occ]
        vals = [float(values[i]) for _, _, _, i in occ]
        for k, (j, a, b, i) in enumerate(occ):
            if i not in wanted:
                continue
            x, t = vals[k], texts[j]
            lo = occ[k - 1][2] if k and occ[k - 1][0] == j else 0
            hi = occ[k + 1][1] if k + 1 < len(occ) and occ[k + 1][0] == j else len(t)
            left = _BREAK.split(t[max(lo, a - 64):a])[-1]
            right = _BREAK.split(t[b:min(hi, b + 64)])[0]
            marked = left + "@" + re.sub(r"[\d\s.,]+", "", t[a:b]) + right
            prev = [z for z in sellers if z < j]
            nxt = next((z for z in sellers if z > j), None)
            bp = next((z for z in reversed(buyers) if z < j), None)
            sp = prev[-1] if prev else None
            before, after = amounts.get(sp, []), amounts.get(nxt, [])
            scopes = (marked, t, texts[bp] if bp is not None else "",
                      texts[sp] if sp is not None else "", texts[nxt] if nxt is not None else "")
            f = {name: bool(re.search(pattern, marked)) for name, pattern in _AT.items()}
            for scope, text in zip(_SCOPES, scopes):
                for name, pattern in _CUES.items():
                    f[scope + "_" + name] = bool(re.search(pattern, text))
            other = max(scores[:k] + scores[k + 1:], default=0.0)
            p = np.asarray(probs[i], dtype=float)
            echo = x in before
            higher = any(v > x for v in before)
            bid = f["bid_left"] or f["bid_right"] or f["counter_at"]
            calendar = (f["month"] or f["date_range"] or f["clock"] or f["turn_schedule"]
                        or bool(re.search(r"\b\d{1,2}\s+(?:янв|фев|мар|апр|ма[йяе]|ию[нл]|авг|сен|окт|ноя|дек)\w*\b", t)))
            l, r = t[:a], t[b:]
            f.update(aligned=1, first=k == 0, last=k == len(occ) - 1, single=len(occ) == 1,
                     relative=k / max(1, len(occ) - 1), same_turn_count=sum(z[0] == j for z in occ),
                     seller_before=sp is not None, seller_after=nxt is not None, seller_echo=echo,
                     seller_echo_ever=any(x in amounts[z] for z in prev), seller_echo_next=x in after,
                     seller_higher=higher, seller_lower=any(v < x for v in before),
                     buyer_repeat=x in vals[:k], buyer_higher_before=any(v > x for v in vals[:k]),
                     buyer_lower_before=any(v < x for v in vals[:k]), higher_other=max(vals) > x,
                     lower_other=min(vals) < x, range_left=bool(re.search(r"\d\s*[-–—]\s*$", l)),
                     range_right=bool(re.match(r"\s*[-–—]\s*\d", r)),
                     date_separator=bool(re.search(r"\d[./]$", l) or re.match(r"[./]\d", r)),
                     time_separator=bool(re.search(r"\d:$", l) or re.match(r":\d", r)),
                     quoted_span=bool(re.search(r'[«“"][^»”"]*$', l) and re.match(r'[^»”"]*[»”"]', r)),
                     amount_log=np.log1p(max(0, x)), amount_round=x > 0 and x % 100 == 0,
                     p_lr=p[0], p_cat=p[1], p_expert=p[2], p_neural=p[3], p_mean=scores[k],
                     p_spread=np.ptp(p), p_other=other, p_margin=scores[k] - other,
                     echo_accept=echo and f["local_accept"], echo_question=echo and f["local_question"],
                     echo_reject=echo and f["local_reject"], counter_lower=higher and bid,
                     bid_after_budget=bid and f["seller_prev_ask_budget"],
                     provider_quote=f["turn_provide"] and (f["currency"] or f["for_price"]),
                     competitor_quote=f["local_competitor"] and (f["other_at"] or f["local_reported"]),
                     calendar_party=calendar and f["turn_party"],
                     unit_money=(f["quantity"] or f["duration"] or f["rate"]) and f["local_money"],
                     bid_consensus=bid * scores[k])
            result[wanted[i]] = [f[name] for name in _NAMES]
    return list(_NAMES), np.nan_to_num(result, copy=False)


if __name__ == "__main__":
    class EvidenceTest(unittest.TestCase):
        def build(self, turns, select=None):
            msgs = [{"side": bool(side), "text": text} for side, text in turns]
            rows = {"synthetic": {"vertical": "Услуги", "payload": json.dumps(msgs)}}
            raw, loc = [], {}
            for j, (side, text) in enumerate(turns):
                if not side:
                    for m in re.finditer(r"\d+", text or ""):
                        loc[len(raw)] = (j, *m.span())
                        raw.append(m.group())
            n = len(raw)
            full = (np.repeat("synthetic", n), np.array(raw), np.array(raw, float), np.full((n, 4), .6))
            names, x = evidence(rows, full, range(n) if select is None else select, loc)
            self.assertEqual(x.dtype, np.float32)
            self.assertEqual(len(names), len(set(names)))
            return [dict(zip(names, row)) for row in x]

        def test_echo_counter(self):
            a, b = self.build([(1, "Цена 8000 рублей"), (0, "8000 дорого, а давайте за 6000?")])
            self.assertTrue(a["echo_reject"] and b["counter_lower"])
            self.assertFalse(b["seller_echo"])

        def test_accept_and_provider(self):
            a, b = self.build([(1, "За 3500"), (0, "Согласен на 3500"), (0, "Выполню за 4500 руб")])
            self.assertTrue(a["echo_accept"] and b["provider_quote"])

        def test_calendar_and_quote(self):
            a, b, c, d = self.build([(0, "С 12 по 15 мая, нас 3 человека"),
                                      (0, "Мне предложили 7000 руб")])
            self.assertTrue(a["date_range"] and b["month"] and c["people"])
            self.assertTrue(c["calendar_party"] and d["competitor_quote"])

        def test_mask_order_duplicates(self):
            turns = [(0, None), (0, r"<123> \u0456 900"), (1, "900"), (0, "900 подходит")]
            a, b, c, d, e = self.build(turns, [3, 0, 2, 1, 3])
            self.assertEqual(a, e)
            self.assertFalse(b["aligned"] or d["aligned"])
            self.assertTrue(c["first"] and a["buyer_repeat"] and a["echo_accept"])
            self.assertEqual(self.build(turns, []), [])

    unittest.main()
