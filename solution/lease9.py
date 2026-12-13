"""lease9.py — conservative, supervised extension of periodic price spans.

fit/frequencies accept (rows, targets), {id: row_with_target_or_gold},
or an iterable of (row, target) pairs. Targets are exact strings or NONE.
"""
import json
import re
from collections import defaultdict

_MASK = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")
_NUM = re.compile(
    r"(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\d)|\d+)(?:[.,]\d+)?"
)
_PRICE = re.compile(
    r"(?<!\d)(?P<num>" + _NUM.pattern + r")"
    r"(?:[^\S\r\n]*(?P<mag>миллион(?:а|ов)?|млн|тыс(?:яч(?:а|и|у)?)?|[ткk])"
    r"(?=[рp]|\W|$)\.?)?"
    r"(?:[^\S\r\n]*(?P<cur>руб(?:л(?:ей|я|ь))?|р[уy]б|[рp]|rub|₽|\$|€)"
    r"(?!\w)\.?)?", re.I,
)
_UNITS = {
    "month": r"месяц(?:а|ев)?|мес|м-ц|month|mo|ежемесячно|помесячно",
    "day": r"сут(?:ки|ок)?|день|дня|дней|сyтки|day|посуточно|ежедневно",
    "week": r"недел(?:ю|я|и|ь)|нед|week|еженедельно",
    "year": r"год(?:а)?|лет|year|ежегодно",
    "hour": r"час(?:а|ов)?|ч|hour|почасово",
    "night": r"ночь|ночи|ночей|night",
    "quarter": r"квартал|ежеквартально",
}
_TAIL = re.compile(
    r"(?P<gap>[^\S\r\n]*)"
    r"(?:(?P<link>[/⁄]|в|за|на|per|каждый|каждую|каждые)"
    r"(?P<inner>[^\S\r\n]*))?"
    r"(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _UNITS.items()) + r")"
    r"(?!\w|[-‐‑]\w)", re.I,
)


def _features(row, price, tail, dot):
    unit = tail.lastgroup
    word = tail[unit].casefold()
    link = (tail["link"] or "").casefold().replace("⁄", "/")
    mag = (price["mag"] or "").casefold()
    cur = (price["cur"] or "").casefold()
    mult = 6 if mag.startswith("м") else 3 if mag else 0
    num = re.sub(r"\s", "", price["num"])
    if re.fullmatch(r"\d{1,3}[.,]\d{3}", num) and not mag:
        num = re.sub(r"[.,]", "", num)
    whole = re.split(r"[.,]", num)[0].lstrip("0")
    scale = max(0, len(whole) - 1) + mult
    compact = (bool(tail["gap"]), bool(tail["inner"]),
               bool(re.search(r"\s", price[0])))
    currency = ("symbol" if cur in ("₽", "$", "€") else
                "short" if len(cur) == 1 else "word" if cur else "absent")
    return (row["vertical"], unit, link, word, scale, compact, currency, mult, dot)


def _align(row, answer):
    """One vote per chat. Reject ambiguous repeated amounts symmetrically."""
    if not isinstance(answer, str) or answer == "NONE":
        return None
    first = _NUM.match(answer)
    if not first:
        return None
    found = None
    for msg in json.loads(row["payload"]):
        if msg.get("side") is not False:
            continue
        text = msg.get("text") or ""
        clean = _MASK.sub(lambda m: " " * len(m[0]), text)
        for price in _PRICE.finditer(clean):
            if price["num"] != first[0]:
                continue
            start = price.start()
            tail = _TAIL.match(clean, price.end())
            if not tail:
                return None
            end = tail.end()
            if clean[start:end] != text[start:end]:
                return None
            dot = text[end:end + 1] == "."
            bare = text[start:end]
            full = text[start:end + int(dot)]
            ends = {price.end("num"), price.end()}
            for group in ("mag", "cur"):
                pos = price.end(group)
                if pos != -1:
                    ends.add(pos)
                    if text[pos:pos + 1] == ".":
                        ends.add(pos + 1)
            if answer == bare:
                outcome = 1
            elif dot and answer == full:
                outcome = 2
            elif any(text[start:e] == answer for e in ends):
                outcome = 0
            else:
                return None
            item = (_features(row, price, tail, dot), outcome, bare, full)
            if found is not None and found != item:
                return None
            found = item
    return found


def _samples(train):
    if (isinstance(train, tuple) and len(train) == 2
            and isinstance(train[0], dict) and "payload" not in train[0]):
        rows, targets = train
        for key, row in rows.items():
            yield row, targets[key]
        return
    for item in train.values() if isinstance(train, dict) else train:
        if isinstance(item, dict):
            yield item, item["target"] if "target" in item else item["gold"]
        else:
            yield item


def frequencies(train):
    """Feature tuple -> (excluded, included_without_dot, included_with_dot).

    Features: vertical, unit, connector, normalized unit spelling, log10 scale,
    whitespace flags, currency class, magnitude exponent, available final dot.
    Only aligned gold prices with an adjacent periodic suffix enter support.
    """
    counts = defaultdict(lambda: [0, 0, 0])
    for row, gold in _samples(train):
        item = _align(row, gold)
        if item:
            features, outcome, _, _ = item
            counts[features][outcome] += 1
    return {key: tuple(value) for key, value in counts.items()}


def fit(train):
    model = defaultdict(dict)
    for features, counts in frequencies(train).items():
        model[features[:3]][features[3:]] = counts
    return dict(model)


def _choose(bucket, query):
    word, scale, compact, cur, mag, dot = query
    pooled = [sum(counts[i] for counts in bucket.values()) for i in range(3)]
    scores = [0.0, 0.0, 0.0]
    observed_dot = dot and any(k[0] == word and k[-1] for k in bucket)
    for (w, s, c, u, m, d), (no, yes, dotted) in bucket.items():
        if dot and d and w != word:
            continue
        if observed_dot and not d:
            continue
        weight = (0.65 ** min(3, abs(scale - s)) *
                  0.65 ** (word != w) * 0.75 ** (compact != c) *
                  0.75 ** (cur != u) * 0.75 ** (mag != m))
        scores[0] += weight * no
        scores[1] += weight * (yes + (0 if dot else dotted))
        scores[2] += weight * (dotted if dot else 0)
    best = 2 if scores[2] > scores[1] else 1
    local = bucket.get(query)
    if local and local[best] * 2 <= sum(local):
        return 0
    total, wins = sum(scores), scores[best]
    # Conservative Wilson-style majority gate with discounted support.
    # This is a decision heuristic, not a calibrated confidence interval.
    if total < 4 or 2 * wins - total <= 1.96 * total ** 0.5:
        # Back off to the same category, period and connector when punctuation
        # and currency combinations are sparse. Never override local contrary evidence.
        n = sum(pooled)
        if n >= 4 and pooled[1] >= .75*n and pooled[2] == 0:
            return 1
        return 0
    return best


def apply(model, rows, pred):
    out = {key: pred.get(key, "NONE") for key in rows}
    for key, row in rows.items():
        item = _align(row, out[key])
        if not item:
            continue
        features, outcome, bare, full = item
        if outcome != 0:
            continue
        choice = _choose(model.get(features[:3], {}), features[3:])
        if choice:
            out[key] = full if choice == 2 else bare
    return out


if __name__ == '__main__':
    import unittest

    class LeaseTests(unittest.TestCase):
        @staticmethod
        def row(text, vertical="Realty", seller=None):
            return {"vertical": vertical, "payload": json.dumps([
                {"side": True, "text": seller}, {"side": False, "text": text}])}

        def test_extension(self):
            samples = [(self.row(f"{n} руб. в месяц."), f"{n} руб. в месяц")
                       for n in range(21000, 21008)]
            rows = {0: self.row("Дам 23000 руб. в месяц.", seller="23000"),
                    1: self.row("23000 руб. в месяц.", "Auto"),
                    2: self.row("23000 руб. в месяц.")}
            pred = {0: "23000", 1: "23000", 2: "NONE"}
            self.assertEqual(apply(fit(samples), rows, pred),
                             {0: "23000 руб. в месяц", 1: "23000", 2: "NONE"})

        def test_support(self):
            row = self.row("25 тыс./мес., торг")
            yes = (row, "25 тыс./мес.")
            no = (row, "25 тыс.")
            run = lambda data: apply(fit(data), {0: row}, {0: no[1]})[0]
            self.assertEqual(run([yes] * 3), no[1])
            self.assertEqual(run([yes] * 6), yes[1])
            self.assertEqual(run([yes, no] * 8), no[1])

        def test_alignment(self):
            for text in (r"\u2500 за сутки", "<2500 за сутки>",
                         "2500 <x> за сутки", "2500, за сутки",
                         "2500 или 2500 за сутки", "12500 за сутки"):
                self.assertIsNone(_align(self.row(text), "2500"))
            row = self.row("<phone> 2\u00a0500 ₽ за сутки!")
            self.assertEqual(_align(row, "2\u00a0500")[2], "2\u00a0500 ₽ за сутки")

    unittest.main()
