import re
from words import word_amount

def amount(text) -> float:
    if not text:
        return 0.0
    s = str(text).lower().replace("\u00a0", " ").replace("\u202f", " ")
    m = re.search(
        r"(?<![\d.,])(\d{1,3}(?:[ .,'’]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)"
        r"\s*(лям(?:а|ов)?|млн?\.?|миллион(?:а|ов)?|мил|millions?|[kк]+|тыщ|тыс(?:яч[аиу]?)?\.?|т(?:\.?\s*р\.?)?)?",
        s,
    )
    if not m:
        return word_amount(s)
    number, unit = m.groups()
    number = re.sub(r"[ '’]", "", number)
    number = re.sub(r"[.,](?=\d{3}(?:[.,]|$))", "", number)
    try:
        value = float(number.replace(",", "."))
    except ValueError:
        return 0.0
    if unit:
        if unit.startswith(("лям", "мл", "мил", "million")) or unit in ("кк", "kk"):
            value *= 1_000_000
        else:
            value *= 1_000
    return value
