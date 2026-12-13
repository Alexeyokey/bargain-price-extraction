import json
import re
from collections import defaultdict, deque

import numpy as np

_BUDGET = r"\b(?:б[юу](?:[дт]?ж|жд|д[гш])[еэи][тд]\w*|бюдж(?:е)?\b)"
_PAY = r"(?:заплатить|платить|оплатить|отдать|дать|предложить|потратить|выделить)"
_ASK = re.compile(
    rf"{_BUDGET}|\b(?:на какую сумму|на сколько|на что) (?:вы )?(?:рас+читыва|ориентир)"
    r"|\bсколько (?:вы )?(?:предлагаете|дадите|заплатите|готовы (?:дать|платить|заплатить))"
    r"|\b(?:какая|какую) (?:цена|цену|сумма|сумму|стоимость).{0,18}(?:устро|предлаг|готов|рассматр)"
    r"|\b(?:ваша цена|ваши предложения по цене|за сколько хотите|сколько хотите заплатить)")
_DIM = re.compile(
    r"\b(?:размер\w*|габарит\w*|ширин\w*|высот\w*|длин[ауые]|глубин\w*|метраж\w*|площад\w*"
    r"|квадратур\w*|объем\w*|количеств\w*|тираж\w*|вес|сколько (?:метр|квадрат|штук|человек|час))")
_UNIT = re.compile(
    r"^(?:мм|см|км|м[²³23]?|метр\w*|кв\.? ?м|квадрат\w*|кг|тонн\w*|литр\w*|шт\w*|чел\w*"
    r"|час\w*|минут\w*|сут\w*|дней|дня|лет|год\w*|этаж\w*|комнат\w*|раз[а]?|страниц\w*)\b|^%")
_PAST = (r"(?:наш(?:ел|ла|ли)|находил[аи]?|купил[аи]?|покупал[аи]?|продал[аи]?|продан[аоы]?"
         r"|брал[аи]?|отдал[аи]?|сделали|обошл(?:ось|ась|ся)|предложили|предлагают|видел[аи]?)")
_TASK = (r"(?:все|всю работу|работу|заказ|задание|задачу|проект|объект|смену|выезд|рейс"
         r"|услугу|установку|монтаж|ремонт|доставку|занятие|сеанс|час|день|штуку)")


def _norm(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def _score(left, span, right, prev, value, service):
    unit = re.match(r"^(?:руб\w*|р\.?|₽|тыс\w*|тыщ\w*|[кk])(?=\W|$)\s*", right)
    money = unit or re.search(r"(?:руб\w*|₽|тыс\w*|тыщ\w*|\d\s*(?:[кkтр]|т\.? ?р)\.?)$", span)
    if unit:
        right = right[unit.end():]
    if not service and re.match(r"^м\s+(?:отдадите|заберу|продадите|наличными)\b",right):
        money = True
    if not money and (_UNIT.match(right) or re.search(r"\d\s*(?:[хx×*:a]|на)\s*$", left)
                      or re.match(r"^(?:[хx×*:]|на\b)\s*\d", right)):
        return -1.15 if service else -.55
    l = left[-85:].strip(" ,.!?:;—-")
    r = right[:85].strip(" ,.!?:;—-")
    s = f"{l} @ {r}".strip()
    bare = re.fullmatch(r"(?:(?:ну|до|около|примерно|в районе|порядка|где-то) )?@(?: примерно)?", s)
    plausible = money or value >= 100
    question = "?" in right[:70]
    digits = re.sub(r"\D", "", span)
    echo = digits and digits in re.findall(r"\d+", re.sub(r"(?<=\d)[ ’'](?=\d{3}\b)", "", prev))

    if re.search(rf"\b{_PAST}\b(?! бы\b)[^.!?;\d]{{0,30}}@|@ (?:я |уже |себе ){{0,3}}{_PAST}\b(?! бы\b)", s):
        return -1.25
    if re.search(r"\b(?:больше|выше|дороже|свыше) @ (?:я |уже |дать |платить )*не "
                 r"(?:могу|смогу|готов|дам|заплачу|потяну|рассматриваю)", s):
        return 1.4
    if re.search(rf"\bне (?:готов\w*|могу|смогу|буду) (?:{_PAY} )?(?:за )?@|@ (?:я )?не потяну", s):
        return -.75
    if re.search(rf"{_BUDGET}[^.!?;\d]{{0,28}}@|@ (?:это |мой |наш )*{_BUDGET}", s):
        return 1.55
    if re.search(rf"\b(?:готов[аы]?|могу|можем|смогу|хочу|планирую) (?:вам )?{_PAY} "
                 r"(?:(?:за работу|за все|только|до|максимум|не больше|не более|около) )*@"
                 r"|\b(?:заплачу|заплатим|предлагаю|предложу|даю|могу дать) (?:вам |за все |за работу )*@"
                 rf"|@ (?:я )?(?:могу|готов[аы]?) { _PAY}\b", s):
        return 1.3
    if re.search(r"\b(?:то есть|получается|правильно понимаю|правильно понял[аи]?|вы (?:писали|сказали|говорили)"
                 r"|у вас указано|в объявлении|итого) (?:что |за все |по |за )*@"
                 r"|@ (?:это )?(?:за что|за одного или|за час или|с материалами или|окончательная цена)", s):
        return -1.05
    if re.search(r"\b(?:сделаете|сможете|возьметесь|выполните|приедете|отвезете|давайте|договоримся) за @"
                 r"|\bза @ (?:вы |все )?(?:сделаете|сможете|возьметесь|выполните|готовы|согласны|реально|можно)"
                 r"|@ (?:вас )?(?:устроит|устраивает|пойдет|согласны)\b", s):
        return 1.05
    if echo and (bare or question):
        return -1.05
    if bare and _ASK.search(prev):
        return 1.45 if plausible else .8
    if bare and service and not money and _DIM.search(prev):
        return -1.35
    if re.search(r"\b(?:рас+читыва\w* на|хотелось бы уложиться в|уложиться в|располагаю суммой"
                 r"|на руках только|есть только|потолок|максимум|не больше|не более) @"
                 r"|@ (?:это |мой )*(?:максимум|потолок|предел)|\bв @ (?:уложимся|уложитесь|уложиться)", s):
        return 1.05 if plausible else .35
    if service and plausible and re.search(rf"\bза {_TASK} @|@ за {_TASK}\b", s):
        if question and re.search(r"\b(?:это|стоит|стоимость|цена|будет|выходит|или)\b", s):
            return -.65
        return .25 if question else .65
    return 0.


def adjust(rows, data):
    keys, raw, values, _ = data
    out = np.zeros(len(keys), dtype=float)
    groups = defaultdict(lambda: defaultdict(deque))
    for i, key in enumerate(keys):
        if key in rows and raw[i]:
            groups[key][str(raw[i])].append(i)
    for key, pending in groups.items():
        row = rows[key]
        service = row["vertical"] == "Services"
        tokens = sorted(pending, key=len, reverse=True)
        regex = re.compile("|".join(re.escape(t) if t[0].isdigit() else
                                   rf"(?<!\w){re.escape(t)}(?!\w)" for t in tokens))
        prev = lead = ""
        for msg in json.loads(row["payload"]):
            text = re.sub(r"<[^>]*>", "#", msg.get("text") or "")
            if msg["side"]:
                prev, lead = _norm(text)[-160:], ""
                continue
            used = False
            for match in regex.finditer(text):
                if not pending[match[0]]:
                    continue
                i = pending[match[0]].popleft()
                left = _norm(lead + " " + text[:match.start()])
                right = _norm(text[match.end():])
                delta = _score(left, _norm(match[0]), right, prev, values[i], service)
                out[i] = delta * (1. if service else .55)
                used = True
            if used or len(text) > 50:
                prev = ""
            lead = text if not used and re.search(_BUDGET, _norm(text)) else ""
    return out
