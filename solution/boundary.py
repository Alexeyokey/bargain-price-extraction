import json
import re

_S = r"[^\S\r\n]*"
_W = r"[^\S\r\n]+"
_N = r"\d+(?:[ ’'\u00a0\u202f]\d{3}(?!\d))*(?:[.,]\d+)*"
_MIL = r"(?:миллион(?:а|ов)?|млн|милл?|лям(?:а|ов)?|[кk]{2})"
_TH = r"(?:тысяч[аиу]?|тыс|тыщ[аиу]?|тыр|косар(?:ь|я|ей))"
_CUR = (
    r"(?:руб(?:лей|ля|ль)?|рэ|р|₽|\$|€|usd|eur|rub|евро"
    r"|доллар(?:а|ов)?|долл|бакс(?:а|ов)?)"
)
_TAIL = rf"\d{{1,3}}(?!\d|[.,]\d)(?:{_S}(?:{_TH}(?:\.(?={_S}{_CUR}(?!\w)))?|[кk]))?"
_HEAD = r"(?:\d{1,3}|один|два|три|четыре|пять|шесть|семь|восемь|девять)"
_KU = re.compile(rf"\+{_S}к[./]?{_S}у(?!\w)", re.I)
_BOUNDARY = re.compile(r"\b")

_PRICE = re.compile(
    rf"(?<!\w)(?<!\d[.,])(?:"
    rf"(?P<multi>(?:{_HEAD}{_S})?{_MIL}\.?{_S}{_TAIL})"
    rf"|(?P<short>\d{{1,3}}(?:[.,]\d{{1,2}})?(?P<gap>{_S})[мm]"
    rf"(?:{_S}(?P<tail>{_TAIL}))?)"
    rf"|(?P<approx>(?:тысяч|тыщ|тыс\.?){_W}(?:за{_W})?\d{{1,3}}(?!\d|[.,]\d))"
    rf"|(?:[$€]{_S})?(?:(?P<ending>\d{{1,3}}ть)|{_N})(?:"
    rf"{_S}(?P<tr>т\.{_S}р\.)"
    rf"|{_S}(?:\.{_S})?(?P<scale>{_MIL}|{_TH})(?:\.(?={_S}{_CUR}(?!\w)))?"
    rf"|(?P<k>[кk])"
    rf"|{_S}т\.?{_S}(?=руб|р\b|₽)"
    rf"|{_S}(?P<ton>т)"
    rf")?"
    rf")(?:{_S}(?P<cur>{_CUR}))?(?!\w)",
    re.I,
)

_MEASURE_LEFT = re.compile(
    r"(?:\b(?:длин\w*|ширин\w*|высот\w*|глубин\w*|площад\w*|размер\w*"
    r"|рост\w*|метр\w*|расстояни\w*|потол\w*|рулон\w*|кабел\w*"
    r"|забор\w*|труб\w*|ткан\w*|кв|пог)\.?\s*[:=—-]?\s*"
    r"|\d\s*[xх×*]\s*)$",
    re.I,
)
_MEASURE_RIGHT = re.compile(
    r"^\s*(?:[²³/×*]|\d|[xх]\s*\d|кв\b|пог\b|см\b|мм\b|м\b|метр\w*"
    r"|длин\w*|ширин\w*|высот\w*|глубин\w*|от\s+(?:дом|метро|дорог)"
    r"|до\s+(?:дом|метро|дорог)|на\s+\d)",
    re.I,
)
_OFFER_LEFT = re.compile(
    r"\b(?:дам|даю|предлагаю|предложу|бюджет|цена|готов\s+дать"
    r"|куплю\s+за|заберу\s+за|возьму\s+за)\s*[:=—-]?\s*$",
    re.I,
)
_OFFER_RIGHT = re.compile(
    r"^\s*[,—-]?\s*(?:заберу|возьму|куплю|отдадите|продадите"
    r"|отдашь|устроит|наличными|налом|на\s+руки)\b",
    re.I,
)
_OTHER_UNIT = re.compile(
    r"^\s*(?:км|кг|см|мм|м²|шт|штук\w*|дн\w*|час\w*|год\w*"
    r"|месяц\w*|комнат\w*|этаж\w*|соток|процент\w*)\b",
    re.I,
)
_DECIMAL_MIL = re.compile(r"\d+[.,]\d+\s*млн\.\s*руб", re.I)


def refine(rows, predictions) -> dict[str, str]:
    result = dict(predictions)
    for key, raw in predictions.items():
        if not raw or raw == "NONE" or key not in rows:
            continue
        row = rows[key]
        payload = row["payload"]
        messages = json.loads(payload) if isinstance(payload, str) else payload
        expensive = row.get("vertical") in {"Realty", "Transport"}
        needle = re.compile(r"(?<!\d)(?<!\d[.,])" + re.escape(raw) + r"(?!\d|[.,]\d)")
        choices = set()
        for message in messages:
            if message["side"]:
                continue
            text = message.get("text") or ""
            masked = re.sub(r"<[^>]*>", lambda m: "#" * len(m[0]), text)
            hits = list(needle.finditer(masked))
            if not hits:
                continue
            spans = []
            for match in _PRICE.finditer(masked):
                a, b = match.span()
                left, right = masked[:a], masked[b:]
                if match["short"] or match["ton"]:
                    if _MEASURE_LEFT.search(left) or _MEASURE_RIGHT.search(right):
                        continue
                    offer = _OFFER_LEFT.search(left) or _OFFER_RIGHT.search(right)
                    if not match["cur"] and not offer:
                        if match["ton"] or not expensive:
                            continue
                        if match["gap"] and not match["tail"]:
                            continue
                        if match["tail"] and len(match["tail"]) < 3:
                            continue
                if match["multi"] or match["short"] or match["approx"]:
                    if _OTHER_UNIT.search(right) or re.match(r"^\s*\d", right):
                        continue
                if match["approx"] and re.search(r"\d\s*$", left):
                    continue
                if match["ending"] and (
                    _OTHER_UNIT.search(right)
                    or re.match(r"^\s*(?:лет|минут\w*|литр\w*|раз[а]?)\b", right, re.I)
                ):
                    continue
                if right.startswith(".") and _DECIMAL_MIL.fullmatch(match[0]):
                    b += 1
                # Только целое число без валюты и масштаба, плюс вплотную.
                if row.get("vertical") == "Realty" and match[0].isdigit():
                    ku = _KU.match(right)
                    if ku:
                        b += ku.end()
                spans.append((a, b))
            for hit in hits:
                start, end = hit.span()
                candidate = raw
                for a, b in spans:
                    if a <= start and end <= b:
                        if any(a + n.start() < p < a + n.end()
                               for n in re.finditer(_N, masked[a:b])
                               for p in (start, end)):
                            break
                        candidate = text[a:b]
                        break
                else:
                    # Вне цены игнорируем цифры внутри слов и Unicode-экранирования.
                    if raw.isdigit() and not (
                        _BOUNDARY.match(masked, start) and _BOUNDARY.match(masked, end)
                    ):
                        continue
                choices.add(candidate)
        if len(choices) == 1:
            result[key] = choices.pop()
    return result


def self_test():
    cases = [
        ("За 2м отдадите?", "2", "2м"),
        ("Дам 2 млн 350", "2 млн", "2 млн 350"),
        ("За миллион 200?", "200", "миллион 200"),
        ("Лям 500 тысяч", "500 тысяч", "Лям 500 тысяч"),
        ("Тысяч 15 устроит?", "15", "Тысяч 15"),
        ("За 1 м 250 заберу", "1", "1 м 250"),
        ("Тысяч за 30?", "30", "Тысяч за 30"),
        ("Дам 500$", "500", "500$"),
        ("За 25.тыс?", "25", "25.тыс"),
        ("1.5 млн. руб.", "1.5 млн. руб", "1.5 млн. руб."),
        ("Дам 20 т.р.", "20 т.р", "20 т.р."),
        ("За 35\u00a0тыр?", "35", "35\u00a0тыр"),
        ("Предложу 3,2м", "3,2", "3,2м"),
        ("Дам 500 руб.", "500 руб", "500 руб"),
        ("Длина 2м", "2", "2"),
        ("Высота 2 м 500 мм", "2", "2"),
        ("За 500 или 500$?", "500", "500"),
        ("За 1500$?", "500", "500"),
        ("За 500$?", "NONE", "NONE"),
        ("3,5 см. Бюджет тысяч 5", "5", "тысяч 5"),
        ("2 млн 400 тыс. рублей", "2 млн", "2 млн 400 тыс. рублей"),
        ("Дам 500 рэ", "500", "500 рэ"),
        ("500рэ", "500", "500рэ"),
        ("За 35\u202f000\u00a0РЭ?", "35\u202f000", "35\u202f000\u00a0РЭ"),
        ("Дам 20ть", "20", "20ть"),
        ("Дам 20ть", "20т", "20ть"),
        ("20ть лет", "20", "20"),
        ("Через 20ть минут", "20", "20"),
        ("Артикул А20ть", "20", "20"),
        ("тысяч 5 \U0001F605", "5", "тысяч 5"),
        (r"тысяч 5 \ud83d\ude5a", "5", "тысяч 5"),
        ("А5, тысяч 5", "5", "тысяч 5"),
        ("5 или тысяч 5", "5", "5"),
        ("За 500 или 500 рэ?", "500", "500"),
        ("30+ку", "30", "30"),
    ]
    for text, raw, expected in cases:
        messages = [{"side": True, "text": "500$"}, {"side": False, "text": text}]
        row = {"vertical": "Transport", "payload": json.dumps(messages)}
        actual = refine({"x": row}, {"x": raw})["x"]
        assert actual == expected, (text, raw, expected, actual)

    for text, raw, expected in [
        ("30+ку", "30", "30+ку"),
        ("25000+ К/У", "25000", "25000+ К/У"),
        ("30+\u00a0КУ", "30", "30+\u00a0КУ"),
        ("30 + ку", "30", "30"),
        ("30 тыс + ку", "30 тыс", "30 тыс"),
        ("30 тыс+ку", "30", "30 тыс"),
        ("30к+ку", "30к", "30к"),
        ("30 руб+ку", "30", "30 руб"),
        ("30,5+ку", "30,5", "30,5"),
        ("30+кухня", "30", "30"),
    ]:
        row = {"vertical": "Realty", "payload": [{"side": False, "text": text}]}
        actual = refine({"x": row}, {"x": raw})["x"]
        assert actual == expected, (text, raw, expected, actual)
        assert refine({"x": row}, {"x": actual})["x"] == actual, text

    row = {"vertical": "Goods", "payload": [{"side": True, "text": "500$"}]}
    assert refine({"x": row}, {"x": "500"}) == {"x": "500"}
