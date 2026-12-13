"""attributes9.py — conservative occurrence-level measurement veto for Avito."""
import json
import re
from collections import Counter

NONE = "NONE"

# Each entry contains a quantity type, explicit units and contextual labels.
_FIELDS = (
    ("area", r"кв\.?\s*м(?:етр\w*)?|[мm][²2]|квадрат\w*|сот(?:ка|ки|ок)|га",
     r"площад\w*|метраж\w*|квадратур\w*"),
    ("distance", r"мм|см|дм|км|м|миллиметр\w*|сантиметр\w*|километр\w*|метр\w*",
     r"длин\w*|ширин\w*|высот\w*|глубин\w*|толщин\w*|диаметр\w*|расстояни\w*|пробег\w*|рост|размер\w*|сечени\w*"),
    ("volume", r"куб(?:а|ов|ы)?|куб\.?\s*м|[мm][³3]|литр\w*|мл|л",
     r"объем\w*|кубатур\w*|вместимост\w*"),
    ("duration", r"сек(?:унд\w*)?|мин(?:ут\w*)?|ч|час(?:а|ов|ы)?|дн(?:я|ей|и)|день|сут(?:ки|ок)|недел\w*|мес(?:яц\w*)?|год(?:а)?|лет",
     r"длительност\w*|продолжительност\w*|срок\w*|возраст\w*|по времени|на сколько времени"),
    ("time", r"утра|вечера|ночи|числа",
     r"во сколько|когда|до скольки|к какому времени|на какое число|какое время|время приезда"),
    ("temperature", r"°\s*[сc]?|градус\w*",
     r"температур\w*|мороз\w*|нагрев\w*"),
    ("mass", r"кг|к[гg]|гр|грамм\w*|килограмм\w*|тонн\w*",
     r"вес\w*|масс(?:а|ы|ой|у)|грузоподъемност\w*"),
    ("count", r"шт(?:ук\w*)?|чел(?:овек\w*)?|людей|мест(?:а)?|комнат\w*|этаж\w*|рейс\w*|подъезд\w*|единиц\w*|пач(?:ек|ки)|меш(?:ка|ков)|пар(?:ы)?",
     r"количеств\w*|сколько вас|сколько человек|сколько людей|число гостей|этаж\w*|комнат\w*"),
    ("grade", r"класс(?:а)?|сорт(?:а)?|разряд(?:а)?",
     r"марк(?:а|и|у|ой)|класс(?:а|ом)?|сорт(?:а)?|разряд\w*|прочност\w*|фракци\w*"),
    ("power", r"квт|вт|вольт\w*|ампер\w*|л\.?\s*с|ггц|мгц|гб|мб",
     r"мощност\w*|напряжени\w*|емкост\w*|оперативк\w*"),
)

_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")
_CASH = re.compile(
    r"₽|\$|€|\b(?:руб\w*|р|тр|тыс\w*|тысяч\w*|млн|миллион\w*|т\.?\s*р|"
    r"цен\w*|стоимост\w*|стоит|стоить|бюджет\w*|деньг\w*|денег|оплат\w*|расчет\w*|наличн\w*|"
    r"заплачу|плачу|предлагаю|дам|даю|отдам|заберу|куплю|возьму|готов\w*|"
    r"уступ\w*|скин\w*|скид\w*|торг\w*|дешев\w*|дорог\w*|дороже|"
    r"потяну|улож\w*|договорим\w*|почем|обойд\w*|расцен\w*|тариф\w*)\b")
_ASK = re.compile(
    r"(?:^|[\s,.;!?])(?:а\s+|и\s+)?(?:"
    r"сколько\s+(?:это\s+)?(?:будет|стоит|стоить|возьмете|выйдет|обойдется|по деньгам)|"
    r"(?:какая|какова)\s+(?:цена|стоимость)|(?:что|как)\s+по цене|"
    r"по (?:цене|деньгам|стоимости)\s+(?:что|сколько|как)|почем\b|"
    r"(?:цена|стоимость)\s*(?:какая|сколько|\?))")
_QUESTION = re.compile(
    r"\?|\b(?:сколько|како\w*|каки\w*|когда|уточните|подскажите|назовите|"
    r"сообщите|напишите|нужн\w*|требуется|интересует|до скольки)\b")
_PREFIX = re.compile(
    r"(?:(?:здравствуйте|добрый день|да|нет|ну|это|там|у меня|нам|мне|"
    r"нужно|надо|будет|всего|примерно|приблизительно|около|порядка|"
    r"максимум|макс|минимум|не более|не больше|не меньше|где то|"
    r"до|от|на|в|к|с|плюс|минус|м|марк[аи])\s*)*")
_SUFFIX = re.compile(
    r"(?:(?:максимум|макс|минимум|примерно|приблизительно|всего|"
    r"не больше|не более|не меньше|точно|где то|вроде|наверное)\s*)*")


def _norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("ё", "е")).strip()


def _words(s):
    return re.sub(r"[\s.,!?;:()—–\-]+", " ", s).strip()


def _explicit(left, x, right):
    if (re.fullmatch(r"(?:[01]?\d|2[0-3]):[0-5]\d", x)
            or (re.fullmatch(r"[01]?\d|2[0-3]", x)
                and re.match(r"^:[0-5]\d(?!\d)", right))
            or (re.search(r"\b(?:[01]?\d|2[0-3]):$", left)
                and re.fullmatch(r"[0-5]\d", x))):
        return "unit_time"
    if re.search(r"\b(?:в|до|к|после|с)\s*$", left) and (
            re.fullmatch(r"(?:[01]?\d|2[0-3])\.[0-5]\d", x)
            or re.match(r"^\.[0-5]\d(?!\d)", right)):
        return "unit_time"
    for kind, unit, label in _FIELDS:
        if re.match(r"^мб(?!\w)",right) and not re.search(r"\b(?:память|объем|размер)\b",left):
            continue  # colloquial "может быть"
        if re.match(rf"^(?:[-–]\s*)?(?:{unit})(?!\w)", right):
            return "unit_" + kind
        if kind == "time":
            continue
        if re.search(rf"\b(?:{label})\b\s*[:=—-]?\s*"
                     r"(?:(?:до|от|около|примерно|максимум|не более|равна|будет|м)\s*)?$", left):
            return "label_" + kind
        if re.match(rf"^(?:по|в)\s+(?:{label})\b", right):
            return "label_" + kind
    return ""


def _literal(x):
    return re.compile(r"(?<!\d)" + re.escape(x) + r"(?!\d)")


def _seller(text, x, allow_question, followup=False):
    if not text or len(text) > 320 or _CASH.search(text):
        return ""
    if re.search(r"\b(?:сколько\s+за|за\s+сколько|почем|дорого|дешево)\b", text):
        return ""
    for match in _literal(x).finditer(text):
        proof = _explicit(text[:match.start()].rstrip(), x,
                          text[match.end():].lstrip())
        if proof:
            return "echo_" + proof.split("_", 1)[1]
    if allow_question and followup:
        # A non-identical number can answer a technical statement when the
        # customer explicitly requests the price separately in the next turn.
        units=[kind for kind,unit,_ in _FIELDS if re.search(rf"\d\s*(?:{unit})(?!\w)",text)]
        if len(units)==1:
            return "followup_"+units[0]
    if not allow_question or not _QUESTION.search(text):
        return ""
    kinds = set()
    for kind, unit, label in _FIELDS:
        if re.search(rf"\b(?:{label})\b", text):
            kinds.add(kind)
        if re.search(rf"\b(?:сколько|скольких|скольки|какое количество)"
                     rf"(?:\s+\w+){{0,2}}\s+(?:{unit})(?!\w)", text):
            kinds.add(kind)
    if kinds == {'time'} and re.search(r"\b(?:до скольки|во сколько)\b", text) and not re.search(r"\b(?:час\w*|врем\w*|завтра|сегодня|прие\w*)\b",text):
        return ""
    if len(kinds) == 1:
        return "answer_" + next(iter(kinds))
    return ""


def _classify(left, x, right, before, after):
    left, x, right = map(_norm, (left, x, right))
    if not re.fullmatch(r"[+-]?\d(?:[\d ]*\d)?(?:[.,:]\d+)?", x):
        return ""
    local = _ASK.split(right, maxsplit=1)[0].strip()
    if (_CASH.search(" ".join((left[-80:], x, local[:80])))
            or re.match(r"^(?:[кk]|т)(?!\w)", local)
            or re.search(r"\b(?:за|по|предложу|могу|давайте)\s*$", left)):
        return ""
    proof = _explicit(left, x, local)
    if proof:
        return proof
    if not _PREFIX.fullmatch(_words(left)) or not _SUFFIX.fullmatch(_words(local)):
        return ""
    if before and before[0]:
        followup=bool(after and not after[0] and
                      re.search(r"\b(?:цен[аеыу]|стоимост\w*|сколько стоит|по деньгам)\b",after[1]) and
                      (_QUESTION.search(after[1]) or _ASK.search(after[1])))
        inherited = _seller(before[1], x, True, followup or bool(_ASK.search(right)))
        if inherited:
            return inherited
    if after and after[0]:
        return _seller(after[1], x, False)
    return ""


def _occurrences(row, price):
    messages = json.loads(row["payload"])
    turns = [(m["side"], _MASK.sub(lambda a: " " * len(a[0]), m.get("text") or ""))
             for m in messages]
    pattern = _literal(price)
    for i, (seller, text) in enumerate(turns):
        if seller:
            continue
        before = turns[i - 1] if i else None
        after = turns[i + 1] if i + 1 < len(turns) else None
        before = (before[0], _norm(before[1])) if before else None
        after = (after[0], _norm(after[1])) if after else None
        for match in pattern.finditer(text):
            yield _classify(text[:match.start()], price, text[match.end():], before, after)


def _decision(row, price, expected=None):
    if not price or price == NONE:
        return ""
    hits = list(_occurrences(row, price))
    # A string prediction cannot identify which duplicate occurrence won.
    if not hits or not all(hits) or (expected is not None and len(hits) != expected):
        return ""
    return hits[0]


def reason(row, price):
    return _decision(row, price)


def apply(rows, data, pred):
    keys, raw, values, probs = data
    counts = Counter((k, s) for k, s in zip(keys, raw) if pred.get(k) == s)
    out = dict(pred)
    for key, row in rows.items():
        price = pred.get(key, NONE)
        out[key] = NONE if _decision(row, price, counts[key, price]) else price
    return out


if __name__ == "__main__":
    import unittest

    class TestAttributes9(unittest.TestCase):
        def row(self, *texts):
            return dict(vertical="Services", payload=json.dumps([
                dict(side=bool(i % 2 == 0), text=t) for i, t in enumerate(texts)]))

        def test_inheritance(self):
            for q in ("Какая площадь?", "Сколько часов?", "Какой вес?",
                      "Какая марка бетона?", "Сколько человек?", "Когда удобно?"):
                self.assertTrue(reason(self.row(q, "До 15, а сколько будет стоить?"), "15"), q)
            self.assertTrue(reason(self.row("У нас 15 км", "15 максимум"), "15"))

        def test_units(self):
            for s in ("15 м²", "15 градусов", "15 минут", "15 шт", "15:30", "длина 15"):
                self.assertTrue(reason(self.row(None, s), "15"), s)

        def test_preserve(self):
            for s in ("за 15", "15 рублей", "бюджет до 15", "15 и заберу", "15к"):
                self.assertFalse(reason(self.row("Какая площадь?", s), "15"), s)
            self.assertFalse(reason(self.row("Сколько стоит час?", "15"), "15"))
            self.assertFalse(reason(self.row("Здравствуйте", "до 15"), "15"))
            self.assertFalse(reason(self.row("Сколько часов?", "15", None, "дам 15"), "15"))

        def test_alignment(self):
            row = self.row("Размер?", r"<15> \u0015 15 см")
            self.assertTrue(reason(row, "15"))
            data = (["a"], ["15"], [15], [[0.8] * 4])
            self.assertEqual(apply({"a": row, "b": row}, data, {"a": "15"}),
                             {"a": NONE, "b": NONE})

        def test_limits(self):
            self.assertTrue(reason(self.row("До 90 градусов", "До 80", None), "80")=="")
            r=self.row("До 90 градусов","До 80")
            r["payload"]=json.dumps(json.loads(r["payload"])+[dict(side=False,text="А сколько стоит?")])
            self.assertEqual(reason(r,"80"),"followup_temperature")
            for question,reply in [("До скольки хотел?","80"),("Цена?","80 мб устроит?"),
                                    (None,"Наличный расчет в размере 80")]:
                self.assertFalse(reason(self.row(question,reply),"80"))

    unittest.main()
