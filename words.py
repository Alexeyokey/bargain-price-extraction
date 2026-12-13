import re

_UNITS = {
    "ноль": 0, "нуль": 0,
    "один": 1, "одна": 1, "одно": 1, "одну": 1,
    "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9,
}

_TEENS = {
    "десять": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19,
}

_TENS = {
    "двадцать": 20, "тридцать": 30, "сорок": 40,
    "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
    "восемьдесят": 80, "девяносто": 90,
}

_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900,
}

_HALF = {"полтора": 1.5, "полторы": 1.5}
_VALUES = {**_UNITS, **_TEENS, **_TENS, **_HUNDREDS, **_HALF}


def _alt(words):
    return "(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")"


_U = _alt(_UNITS)
_T = _alt(_TENS)
_H = _alt(_HUNDREDS)
_SMALL = rf"(?:{_T}(?:\s+{_U})?|{_alt(_TEENS)}|{_U})"
_BIG = rf"{_H}(?:\s+{_SMALL})?"
_NUM = rf"(?:{_BIG}|{_SMALL}|{_alt(_HALF)})"

_THOUSAND = r"(?:тысяч(?:а|и|у)?|тыс\.?)"
_MILLION = r"(?:миллион(?:а|ов)?|млн\.?)"
_CURRENCY = (
    r"(?:рубл(?:ь|я|ей|ю|ям|ями|ях)|руб\.?|р\.|₽"
    r"|доллар(?:а|ов)?|долл\.?|\$|евро|€|rub|usd|eur)"
)
_KOPECK = r"(?:копей(?:ка|ки|ку|ек)|копеек|коп\.?)"

_K = rf"(?:{_NUM}\s+)?{_THOUSAND}"
_M = rf"(?:{_NUM}\s+)?{_MILLION}"
_SCALED = rf"(?:{_M}(?:\s+{_K})?|{_K})(?:\s+{_NUM})?"
_MONEY = rf"{_CURRENCY}(?:\s+{_SMALL}\s+{_KOPECK})?"

WORDS = (
    rf"(?<!\w)(?:(?:{_SCALED}|{_BIG})(?:\s*{_MONEY})?"
    rf"|{_NUM}\s*{_MONEY}|{_SMALL}\s+{_KOPECK})(?!\w)"
)


def word_amount(text: str) -> float:
    total = current = 0.0
    has_number = False

    for token in re.findall(r"[а-яё]+|[a-z]+|[₽$€]", text.lower()):
        if token in _VALUES:
            current += _VALUES[token]
            has_number = True
        elif re.fullmatch(_MILLION, token):
            total += (current if has_number else 1) * 1_000_000
            current = 0.0
            has_number = False
        elif re.fullmatch(_THOUSAND, token):
            total += (current if has_number else 1) * 1_000
            current = 0.0
            has_number = False
        elif re.fullmatch(_KOPECK, token):
            total += current / 100
            current = 0.0
            has_number = False
        elif token == "р" or re.fullmatch(_CURRENCY, token):
            total += current
            current = 0.0
            has_number = False

    return float(total + current)