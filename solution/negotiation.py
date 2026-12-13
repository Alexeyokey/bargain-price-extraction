"""Conservative second pass for explicit offers and discount amounts."""
import json
import re
from collections import defaultdict

from boundary import refine

_DISCOUNT = re.compile(
    r"\b(?:скин(?:ете|ьте|ешь|уть)|сброс(?:ите|ить|ишь)|сбав(?:ьте|ите|ить)|"
    r"скидк[уа]|скидочк[ау])(?: (?:еще|рублей|хотя бы|на|в|в размере)){0,3} @"
)
_PROPOSAL = re.compile(
    r"\b(?:вижу (?:цену|стоимость)|цену вижу|готов[аы]? (?:купить|взять|забрать)|"
    r"рассматрива(?:ем|ю) (?:цены|варианты)|ищ(?:у|ем) в пределах|"
    r"предлагаю за все|могу предложить|готов[аы]? предложить|"
    r"хотелось бы уложиться|рас+читыва(?:л[аи]?|ю|ем) (?:примерно |где-то )?(?:на|в))"
    r"(?: (?:около|примерно|в|за|до|в районе|порядка|на))? @"
    r"|\bза @ (?:мы |с вами )?(?:договоримся|договорились|сойдемся|забираю|беру|возьмете|выкупите)\b"
    r"|@ (?:я )?(?:даю|могу дать|готов заплатить|предлагаю)\b"
)
_REFUSAL = re.compile(
    r"\b(?:мне|нам|это|слишком) дорого @|@ (?:для меня |это )?(?:дорого|дороговато|не (?:потяну|осилю))\b"
)

_QUOTE = re.compile(r"\b(?:ваш[аиу]? цен[аыу]|цен[аыу] у вас|сколько стоит|по объявлению)\b")
_UNIT = re.compile(r"^(?:шт\w*|час\w*|м[²2]?|см|мм|км|кг|год\w*|дней|человек\w*)\b|^%")


def _classify(left, raw, right):
    left = re.split(r"[!?;\n]|\.(?!\d)", left)[-1]
    right = re.split(r"[!?;\n]|\.(?!\d)", right)[0]
    left = " ".join(left.lower().replace("ё", "е").split()).rstrip(" .,:;?!")
    right = " ".join(right.lower().replace("ё", "е").split()).lstrip(" .,:;?!")
    text = left[-85:] + " @ " + right[:85]
    if re.fullmatch(r"\d{1,2}[./-]\d{1,2}[./-](?:19|20)?\d\d", raw):
        return "date"
    if re.fullmatch(r"(?:19[6-9]\d|20[012]\d)", raw) and re.match(r"г(?:\b|од\w*\b|в\b)", right):
        return "year"
    if _DISCOUNT.search(text):
        return "discount"
    if _REFUSAL.search(text) and not re.search(r"\b(?:выше|больше|свыше|дороже)$", left):
        return "refusal"
    if _UNIT.search(right) or _QUOTE.search(right):
        return None
    if re.search(r"\b(?:не|вы|он|они|она)(?:\s+\S+){0,4}$", left):
        return None
    if _PROPOSAL.search(text):
        return "offer"
    return None


def revise(rows, data, predictions):
    """Keep accepted bids unless every occurrence points to a discount, refusal or year."""
    candidates = defaultdict(set)
    for key, current in predictions.items():
        if current != "NONE":
            candidates[key].add(current)
    keys, raw, values, probability = data
    for key, token, value, confidence in zip(keys, raw, values, probability):
        if key not in rows or not token:
            continue
        if predictions[key] == "NONE" and value > 0 and confidence >= .12:
            candidates[key].add(str(token))

    result = dict(predictions)
    recovered = {}
    for key, tokens in candidates.items():
        labels = defaultdict(set)
        payload = rows[key]["payload"]
        for msg in (json.loads(payload) if isinstance(payload, str) else payload):
            if msg["side"]:
                continue
            text = re.sub(r"<[^>]*>", "#", msg["text"] or "")
            for token in tokens:
                pattern = r"(?<!\d)(?<!\d[.,])" + re.escape(token) + r"(?!\d|[.,]\d)"
                for m in re.finditer(pattern, text):
                    labels[token].add(_classify(text[:m.start()], token, text[m.end():]))
        current = predictions[key]
        if current == "NONE":
            offers = [s for s, tags in labels.items() if tags == {"offer"}]
            if len(offers) == 1:
                recovered[key] = offers[0]
        elif labels[current] and labels[current] <= {"discount", "refusal", "year", "date"}:
            result[key] = "NONE"
    result.update(refine(rows, recovered))
    return result
