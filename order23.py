# order23.py
"""
Chronological, privacy-filtered candidate windows for metaE5.

Generate with python order23.py
Run unit tests with python -m unittest order23

Preserves clean12.npz row order, folds, labels and category mapping.
Candidate offsets are bound before redaction. Comparisons use amount()
on complete original numeric expressions, never on masked representations.


"""

import hashlib
import math
import re
import unicodedata
import unittest
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from tokenizers import Tokenizer

from compat18 import ROOT, clean_messages, data12, exact, pattern, splits
from amounts import amount
from solve import PRICE, RUB


NAMES = {
    "Services": "Услуги",
    "Goods": "Товар",
    "Realty": "Недвижимость",
    "Transport": "Транспорт",
}

EXPECTED_ROWS = 31545
MAX_LEN = 192
BODY_LEN = MAX_LEN - 2
STATS = Counter()

# Internal redaction sentinel. Never emitted into model text.
_HIDDEN = "\x00"

_DIGITS = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"\S+")

# Match contacts on complete messages, before splitting around the hit.
_TAG = re.compile(
    r"<[^<>]*>"
    r"|&lt;.*?&gt;"
    r"|\[(?:url|email|phone|address|contact|"
    r"телефон|адрес|почта)[^\]]*\]"
    r"|\b(?:PHONE|EMAIL|ADDRESS|CONTACT|URL|LINK|"
    r"TELEGRAM|WHATSAPP)[_-]?#?\d+\b",
    re.I,
)

_SCHEME = re.compile(
    r"(?<!\w)(?:https?|ftp|file|mailto|tel|sms|tg|"
    r"whatsapp|viber|skype|javascript|data)"
    r"\s*:\s*\S+"
    r"|(?<!\w)www\s*\.\s*\S+",
    re.I,
)

_SPACED_MAIL = re.compile(
    r"[\w.+%-]+[ \t]*[@＠][ \t]*"
    r"[\w-]+(?:[ \t]*\.[ \t]*[\w-]+)+",
    re.I,
)

_DOMAIN = re.compile(
    r"(?:[a-zа-яё0-9_-]+\.)+"
    r"(?:[a-zа-яё]{2,63}|xn--[a-z0-9-]+)"
    r"(?=$|[^\w-])",
    re.I,
)

_SPACED_DOMAIN = re.compile(
    r"(?<!\w)[a-zа-яё0-9_-]+"
    r"(?:[ \t]+\.[ \t]*|[ \t]*\.[ \t]+)"
    r"(?:ru|рф|com|net|org|io|me|su|by|kz|"
    r"online|site|info|pro|app|xn--[a-z0-9-]+)"
    r"(?:[/\\]\S*)?(?!\w)",
    re.I,
)

_IP = re.compile(
    r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"
    r"|(?:[0-9a-f]{0,4}:){3,}[0-9a-f:]{0,39}",
    re.I,
)

_PHONE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+?[78][ \t().-]*)?"
    r"[349]\d{2}[ \t().-]*\d{3}"
    r"[ \t.-]*\d{2}[ \t.-]*\d{2}"
    r"|\+\d(?:[ \t().-]*\d){9,14}"
    r")(?!\d)",
    re.I,
)

_CONTACT_LINE = re.compile(
    r"(?im)(?<!\w)(?:"
    r"телефон(?:а|у)?|тел\.|моб\.|ватсап|вацап|"
    r"whats?app|вайбер|viber|телеграм(?:м)?|telegram|"
    r"электронная\s+почта|e-?mail"
    r")\s*[:=]\s*[^\r\n]+"
)

_ADDRESS_LINE = re.compile(
    r"(?im)^[^\r\n]*(?:"
    r"(?<!\w)(?:адрес(?:у|а)?|улиц(?:а|е|ы|у)|"
    r"проспект(?:е|а)?|переул(?:ок|ке)|"
    r"набережн(?:ая|ой)|шоссе|бульвар|"
    r"микрорайон|ул\.|пр-т\.?|пер\.|наб\.)"
    r"(?=\s|[:,]|$)"
    r"|(?<!\w)(?:дом|корпус|квартира|д\.|кв\.|корп\.)"
    r"\s*№?\s*\d+"
    r")[^\r\n]*$"
)

# Only explicitly commercial slash expressions are retained.
_TARIFF_UNIT = (
    r"(?:"
    r"ч(?:ас(?:а|ов)?)?|мин(?:ут(?:а|ы)?)?|"
    r"сут(?:ки|ок)?|день|дня|дней|дн|"
    r"нед(?:еля|елю|ели)?|мес(?:яц(?:а|ев)?)?|"
    r"год|года|лет|смен(?:а|у|ы)?|"
    r"км|метр(?:а|ов)?|м(?:²|2)?|"
    r"кг|тонн(?:а|у|ы)?|шт(?:ук(?:а|и)?)?|"
    r"ед(?:иниц(?:а|у|ы)?)?|"
    r"чел(?:овек(?:а)?)?|заказ|рейс|выезд|"
    r"урок|занятие|сеанс|услуг(?:а|у)|"
    r"hour|day|month|km|kg|pc"
    r")"
)

_RATE = rf"(?:[ \t]*/[ \t]*{_TARIFF_UNIT}\.?)"

_COMMERCIAL_TOKEN = re.compile(
    rf"""[("'«]*
    (?:
        (?:цена|стоимость|оплата|тариф|сумма|итого|
           всего|за|от|до|price|руб|р):?
    )?
    (?:
        (?:{PRICE})\.?
        |(?:{RUB})\.?
    )
    (?:/{_TARIFF_UNIT}\.?)?
    [.,!?;)"'»]*""",
    re.I | re.X,
)

_COMMON_SLASH = re.compile(
    r"(?:б/у|б\\у|км/ч|м/с|24/7)[.,!?]*",
    re.I,
)

# Calendar patterns deliberately avoid treating arbitrary decimal
# expressions and bare four-digit prices as calendar information.
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH_NUM = r"(?:0?[1-9]|1[0-2])"
_YEAR = r"(?:19|20)\d{2}"

_FULL_DATE = (
    rf"(?<![\d.,])(?:"
    rf"{_DAY}\.{_MONTH_NUM}\.(?:{_YEAR}|\d{{2}})"
    rf"|{_DAY}/{_MONTH_NUM}/(?:{_YEAR}|\d{{2}})"
    rf"|{_DAY}-{_MONTH_NUM}-(?:{_YEAR}|\d{{2}})"
    rf"|{_YEAR}[-/]{_MONTH_NUM}[-/]{_DAY}"
    rf")(?!\d)"
)

_CLOCK = (
    r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d"
    r"(?::[0-5]\d)?(?!\d)"
)

_SLASH_DATE = rf"(?<!\d){_DAY}/{_MONTH_NUM}(?![/\d])"

_SAFE_DATE_TOKEN = re.compile(
    rf"(?:{_FULL_DATE}|{_SLASH_DATE}|{_CLOCK})[.,!?;]*",
    re.I,
)

_MONTH_WORD = (
    r"(?:январ[ьяе]|феврал[ьяе]|март[ае]?|"
    r"апрел[ьяе]|ма[йяе]|июн[ьяе]|июл[ьяе]|"
    r"август[ае]?|сентябр[ьяе]|октябр[ьяе]|"
    r"ноябр[ьяе]|декабр[ьяе])"
)

_YEAR_LEFT = re.compile(
    rf"(?:\bгод(?:а|у|ом)?(?:\s+(?:выпуска|постройки))?"
    rf"|\bвыпуск(?:а)?|\bпостройк[аи]"
    rf"|\bг\.?\s*в\.?|\b{_MONTH_WORD})"
    rf"\s*[:=-]?\s*$",
    re.I,
)

_YEAR_RIGHT = re.compile(
    r"^\s*(?:"
    r"год(?:а|у|ом)?\b"
    r"|г\.\s*в\.?"
    r"|гв\b"
    r"|г\.(?=\s|$|[,;])"
    r"|г\s+(?:выпуска|постройки)\b"
    r")",
    re.I,
)

_MONEY_LEFT = re.compile(
    r"(?:\b(?:цена|цену|стоимость|сумма|бюджет|"
    r"предлагаю|дам|отдам|возьму|заберу|куплю|"
    r"продам|оплата|рублей|рубля|руб|торг|за|итого))"
    r"\s*[:=—-]?\s*$",
    re.I,
)

_MONEY_RIGHT = re.compile(
    rf"^\s*(?:₽|(?:{RUB})(?![а-яёa-z])"
    rf"|тыс(?:яч[аиу]?)?\.?|тыщ|млн\.?"
    rf"|[кk]{{1,2}}\b|/{_TARIFF_UNIT}\b"
    rf"|за\s+(?:час|день|месяц|работу|штуку)\b)",
    re.I,
)

_DATE_LEFT = re.compile(
    r"(?:\bдата|\bдату|\bзапись|\bзаписаться|"
    r"\bвстреча|\bприезд|\bчисла|\bна)"
    r"\s*[:=-]?\s*$",
    re.I,
)

_TIME_LEFT = re.compile(
    r"(?:\bв|\bк|\bпосле|\bоколо|\bпримерно в|"
    r"\bвремя|\bначало|\bприехать в|\bподъеду в)"
    r"\s*[:=-]?\s*$",
    re.I,
)

_TIME_RIGHT = re.compile(
    r"^\s*(?:час(?:а|ов)?\b|ч\.(?=\s|$)|"
    r"утра\b|вечера\b|ночи\b|минут(?:а|ы)?\b)",
    re.I,
)

_MONTH_RIGHT = re.compile(rf"^\s*{_MONTH_WORD}\b", re.I)

# A matched expression remains atomic throughout character and token
# clipping. A tariff is attached to the number but excluded from the
# candidate offset unless it belongs to the original hit.
_EXPRESSION = re.compile(
    rf"(?P<date>{_FULL_DATE}|{_SLASH_DATE})"
    rf"|(?P<clock>{_CLOCK})"
    rf"|(?P<price>{PRICE})(?P<rate>{_RATE})?",
    re.I,
)

_TRANSLATE = str.maketrans({
    "＠": "@",
    "﹫": "@",
    "：": ":",
    "／": "/",
    "。": ".",
    "．": ".",
    "＜": "<",
    "＞": ">",
    "｜": "|",
    "［": "[",
    "］": "]",
})


def _unsafe_token(w):
    if "@" in w or "\\" in w and not _COMMON_SLASH.fullmatch(w):
        return True

    if _IP.search(w):
        return True

    if re.search(r"(?i)(?:%[0-9a-f]{2}|&#\w+;|//)", w):
        return True

    if _COMMERCIAL_TOKEN.fullmatch(w):
        return False

    if _SAFE_DATE_TOKEN.fullmatch(w) or _COMMON_SLASH.fullmatch(w):
        return False

    if _DOMAIN.search(w):
        return True

    if "/" in w:
        return True

    if ":" in w and "." in w:
        return True

    return False


def _guard(s):
    """Redact complete sensitive spans without changing character offsets."""
    shadow = s.translate(_TRANSLATE)
    blocked = bytearray(len(s))

    def hide(m):
        a, b = m.span()
        blocked[a:b] = b"\x01" * (b - a)
        return " " * (b - a)

    for rx in (
        _TAG,
        _SCHEME,
        _SPACED_MAIL,
        _SPACED_DOMAIN,
        _ADDRESS_LINE,
        _CONTACT_LINE,
        _PHONE,
    ):
        shadow = rx.sub(hide, shadow)

    for m in _TOKEN.finditer(shadow):
        if _unsafe_token(m[0]):
            hide(m)

    result = "".join(
        _HIDDEN if blocked[i] else c
        for i, c in enumerate(s)
    )
    assert len(result) == len(s)
    return result


def _guard_message(clean, original):
    """Combine prepare12 cleaning with protection on original coordinates."""
    assert len(clean) == len(original)
    safe = _guard(clean)

    if original == clean:
        return safe

    raw_safe = _guard(original)
    return "".join(
        _HIDDEN if r == _HIDDEN else c
        for c, r in zip(safe, raw_safe)
    )


def _plain(s):
    s = s.replace(_HIDDEN, " ")
    s = s.replace("м²", "м кв.").replace("М²", "М кв.")
    s = unicodedata.normalize("NFKC", s)

    # Disallow user-supplied structural markers and tokenizer specials.
    s = re.sub(r"[<>@\[\]|]", " ", s)
    s = "".join(
        " " if unicodedata.category(c) in {"Cf", "Cc"} else c
        for c in s
    )
    return " ".join(s.split())


def scrub(s):
    """
    Remove sensitive spans and reserved delimiters.

    Digits deliberately survive this intermediate operation so that
    complete commercial expressions remain available to amount().
    Only fully masked strings are passed to the tokenizer.
    """
    return _plain(_guard(s))


def _shape(s):
    s = _plain(s)
    s = _DIGITS.sub(lambda m: "N" * min(7, len(m[0])), s)

    # Also remove numeric Unicode characters outside decimal digit runs.
    return "".join("N" if c.isnumeric() else c for c in s)


def _value(raw):
    try:
        v = float(amount(raw))
    except (ValueError, OverflowError):
        return None

    return v if math.isfinite(v) and v >= 0 else None


def relative(value, anchor):
    if value == anchor:
        return "равно"
    return "ниже" if value < anchor else "выше"


def _temporal(s, a, b):
    raw = s[a:b].strip()
    left = s[max(0, a - 52):a]
    right = s[b:b + 52]

    if re.fullmatch(_FULL_DATE, raw, re.I):
        return "дата"

    if re.fullmatch(_CLOCK, raw, re.I):
        return "время"

    if _MONEY_LEFT.search(left) or _MONEY_RIGHT.search(right):
        return ""

    if re.fullmatch(_SLASH_DATE, raw):
        return "дата"

    if re.fullmatch(_YEAR, raw):
        if _YEAR_LEFT.search(left) or _YEAR_RIGHT.search(right):
            return "год"
        return ""

    if re.fullmatch(_DAY, raw) and _MONTH_RIGHT.search(right):
        return "дата"

    if re.fullmatch(r"(?:[01]?\d|2[0-3])\.[0-5]\d", raw):
        if _TIME_LEFT.search(left):
            return "время"

    if re.fullmatch(rf"{_DAY}\.{_MONTH_NUM}", raw):
        if _DATE_LEFT.search(left):
            return "дата"

    if re.fullmatch(r"(?:[01]?\d|2[0-3])", raw):
        if _TIME_LEFT.search(left) or _TIME_RIGHT.search(right):
            return "время"

    if re.fullmatch(r"\d{1,3}", raw) and _TIME_RIGHT.search(right):
        return "срок"

    return ""


@dataclass(frozen=True)
class _Number:
    text: str
    value: object = None
    kind: str = ""
    start: int = -1
    end: int = -1

    @property
    def focus(self):
        return self.start >= 0


def _words(s):
    # The fallback masks any numeric characters outside PRICE matches.
    text = _shape(s)
    return text.split() if text else []


def _number(s, lo, hi, focus=None):
    raw = s[lo:hi]
    kind = _temporal(s, lo, hi)

    if focus is None:
        text = _shape(raw)

        # Keep an oversized compound atomic. Its comparison still uses
        # the complete original expression, including magnitude units.
        if len(text) > 48:
            text = "число"

        value = None if kind else _value(raw)
        return _Number(text, value, kind)

    a, b = focus
    assert lo <= a < b <= hi

    if _HIDDEN in s[a:b]:
        # Preserve the row without exposing contact fragments or their
        # magnitude, digit count or ordering.
        middle = "скрыто"
        prefix = ""
        suffix = ""
        value = None
        kind = ""
    else:
        middle = _shape(s[a:b])
        assert middle

        prefix = _shape(s[lo:a])
        suffix = _shape(s[b:hi])

        if len(prefix) > 48:
            prefix = "число"
        if len(suffix) > 48:
            suffix = "число"

        # A partial hit inside a date or time inherits its full context.
        kind = kind or _temporal(s, a, b)
        value = None if kind else _value(s[a:b])

    before = (prefix + " " if prefix else "") + ">>> "
    after = " <<<" + (" " + suffix if suffix else "")

    text = before + middle + after
    start = len(before)
    end = start + len(middle)

    assert text[start:end] == middle
    return _Number(text, value, kind, start, end)


def _parts(s, focus=None):
    """
    Enumerate expressions before applying any context length cap.

    A candidate inside a larger numeric expression owns the complete
    surrounding expression for clipping, but only its exact masked
    substring receives the candidate markers.
    """
    spans = [m.span() for m in _EXPRESSION.finditer(s)]

    if focus is not None:
        a, b = focus
        assert 0 <= a < b <= len(s)

        lo, hi = a, b
        others = []

        for u, v in spans:
            if u < b and v > a:
                lo = min(lo, u)
                hi = max(hi, v)
            else:
                others.append((u, v))

        spans = sorted(others + [(lo, hi)])
        target = (lo, hi)
    else:
        target = None

    parts = []
    cursor = 0

    for u, v in spans:
        assert cursor <= u < v
        parts.extend(_words(s[cursor:u]))
        part = _number(s, u, v, focus if (u, v) == target else None)
        if part.text:
            parts.append(part)
        cursor = v

    parts.extend(_words(s[cursor:]))

    if focus is not None:
        assert sum(
            isinstance(p, _Number) and p.focus for p in parts
        ) == 1

    return parts


def _cost(p):
    if isinstance(p, str):
        return len(p) + 1
    return len(p.text) + 13


def _fit(parts, budget, reverse=False):
    """Trim only between complete words and numeric expressions."""
    kept = []
    used = 0
    source = reversed(parts) if reverse else iter(parts)

    for p in source:
        cost = _cost(p)
        if used + cost > budget:
            break
        kept.append(p)
        used += cost

    if reverse:
        kept.reverse()

    return kept


def _neighbors(lines, budget, reverse):
    """Keep the closest messages and retain their speaker labels."""
    result = []
    source = reversed(lines) if reverse else iter(lines)

    for role, parts in source:
        if not parts:
            continue

        available = budget - len(role) - 4
        if available <= 0:
            break

        kept = _fit(parts, available, reverse=reverse)
        if not kept:
            break

        result.append([role, *kept])
        budget -= len(role) + 4 + sum(map(_cost, kept))

        if len(kept) != len(parts):
            break

    if reverse:
        result.reverse()

    return result


def _rank_codes(values):
    """
    Fixed-width alphabetic ranks are injective and lexicographically
    ordered. Equal monetary amounts always share a code.

    Codes are only needed when multiple distinct values occupy the
    same side of the anchor.
    """
    ordered = sorted(set(values))

    width = 1
    capacity = 26
    while capacity < len(ordered):
        width += 1
        capacity *= 26

    result = {}

    for index, value in enumerate(ordered):
        n = index
        chars = []

        for _ in range(width):
            n, d = divmod(n, 26)
            chars.append(chr(ord("A") + d))

        result[value] = "".join(reversed(chars))

    assert len(set(result.values())) == len(result)
    return result


def _render(ms, t, hit, cat):
    j, a, b, raw = hit

    assert cat in NAMES
    assert len(ms) == len(t)
    assert not ms[j]["side"]
    assert t[j][a:b] == raw
    assert (ms[j].get("text", t[j]) or "")[a:b] == raw
    assert raw and re.search(r"\d", raw)

    def role(i):
        return "Продавец:" if ms[i]["side"] else "Покупатель:"

    def safe_line(i):
        original = ms[i].get("text", t[i]) or ""
        return _guard_message(t[i], original)

    previous = []
    following = []

    for i in range(max(0, j - 4), min(len(ms), j + 5)):
        if i == j:
            continue

        parts = _parts(safe_line(i))

        if parts:
            destination = previous if i < j else following
            destination.append((role(i), parts))

    center = _parts(safe_line(j), (a, b))
    pivot = next(
        k for k, p in enumerate(center)
        if isinstance(p, _Number) and p.focus
    )
    anchor = center[pivot]

    left = _fit(center[:pivot], 130, reverse=True)
    right = _fit(center[pivot + 1:], 130)

    lines = [
        *_neighbors(previous, 235, reverse=True),
        [role(j), *left, anchor, *right],
        *_neighbors(following, 235, reverse=False),
    ]

    parts = [NAMES[cat]]
    for line in lines:
        parts.append("|")
        parts.extend(line)

    values = {
        p.value for p in parts
        if isinstance(p, _Number) and p.value is not None
    }

    x = anchor.value

    if x is None:
        need_ranks = len(values) > 1
    else:
        need_ranks = (
            sum(v < x for v in values) > 1
            or sum(v > x for v in values) > 1
        )

    ranks = _rank_codes(values) if need_ranks else {}

    def decorate(p):
        labels = []

        if p.kind:
            labels.append(p.kind)
        elif p.value is not None:
            if not p.focus and x is not None:
                labels.append(relative(p.value, x))

            if ranks:
                labels.append(ranks[p.value])

        if not labels:
            return p.text

        return p.text + " [" + " ".join(labels) + "]"

    out = []
    bounds = []
    cursor = 0
    start = end = None

    for p in parts:
        if out:
            cursor += 1

        if isinstance(p, str):
            text = p
        else:
            text = decorate(p)

            if p.focus:
                assert start is None
                start = cursor + p.start
                end = cursor + p.end

            # Entire expression, attached tariff and synthetic labels
            # form one indivisible interval during token cropping.
            bounds.append((cursor, cursor + len(text), p.focus))

        assert text
        out.append(text)
        cursor += len(text)

    s = " ".join(out)

    assert cursor == len(s)
    assert start is not None and 0 <= start < end <= len(s)
    assert s[start:end] == anchor.text[anchor.start:anchor.end]
    assert s[start - 4:start] == ">>> "
    assert s[end:end + 4] == " <<<"
    assert s.count(">>>") == s.count("<<<") == 1
    assert s.count(">") == s.count("<") == 3
    assert _HIDDEN not in s
    assert not re.search(r"[@\d]", s)
    assert not any(c.isnumeric() for c in s)
    # Redacted decimals such as N.NNN are not network addresses.
    # Mask any residual domain-like string. Only runs of synthetic Ns and
    # decimal dots may remain. Keep all anchor and cropping offsets intact.
    s = _DOMAIN.sub(lambda m: m[0] if re.fullmatch(r"N+(?:\.N+)+", m[0])
                    else "".join("N" if c=="N" else "_" for c in m[0]), s)
    assert not any(not re.fullmatch(r"N+(?:\.N+)+",m[0]) for m in _DOMAIN.finditer(s))
    assert not _SCHEME.search(s)

    return s, start, end, bounds


def one(ms, t, hit, cat):
    """Public order20-compatible text and half-open character offsets."""
    s, start, end, _ = _render(ms, t, hit, cat)
    return s, start, end


def collect():
    tr, va, te, full, *_ = data12()

    with np.load(ROOT / "clean12.npz", allow_pickle=False) as data:
        idx, cats, folds, y = (
            data[name] for name in ("idx", "cats", "folds", "y")
        )

    assert len(idx) == EXPECTED_ROWS
    assert len(cats) == len(folds) == len(y) == len(idx)
    assert len(np.unique(idx)) == len(idx)
    assert np.array_equal(folds == 5, y < 0)

    by = defaultdict(list)

    for i, key in enumerate(full[0]):
        by[key].append(i)

    # The position in clean12.idx is the sole source of row ordering.
    order = {int(i): j for j, i in enumerate(idx)}
    seq = [None] * len(idx)

    for f, (aa, bb) in enumerate([*splits(tr), (tr, {**va, **te})]):
        for key, row, ms, ids, hits in exact(
            bb, pattern(aa), by, full
        ):
            assert len(ids) == len(hits)

            t = clean_messages(ms)

            assert all(
                len(clean) == len(m.get("text") or "")
                for clean, m in zip(t, ms)
            )

            for i, hit in zip(ids, hits):
                i = int(i)
                l = order.get(i)

                if l is None:
                    continue

                assert int(idx[l]) == i
                assert int(folds[l]) == f
                assert cats[l] == row["vertical"]
                assert hit[-1] == full[1][i]
                assert seq[l] is None

                sample = _render(ms, t, hit, str(cats[l]))
                seq[l] = sample

                s, start, end, _ = sample

                STATS[("rows", str(cats[l]))] += 1

                if s[start:end] == "скрыто":
                    STATS[("protected_anchor", str(cats[l]))] += 1

        print(
            "fold", f,
            "prepared", sum(e is not None for e in seq),
            flush=True,
        )

    assert all(e is not None for e in seq)
    assert len(seq) == EXPECTED_ROWS

    return seq, cats, folds, y


def _cut(stop, anchor, tail, intervals):
    """
    Compute a half-open body slice in original tokenizer coordinates.

    Intervals are also half-open. Moving the left edge rightwards or
    the right edge leftwards can only remove complete expressions.
    """
    focus = [(u, v) for u, v, flag in intervals if flag]
    assert len(focus) == 1

    first, last = focus[0]
    assert 1 <= first <= anchor <= tail < last <= stop
    assert last - first <= BODY_LEN

    lo = max(1, min(stop - BODY_LEN, anchor - 92))
    lo = max(lo, last - BODY_LEN)
    lo = min(lo, first)
    hi = min(stop, lo + BODY_LEN)

    # Merge overlapping token intervals. This also handles a tokenizer
    # assigning one boundary token to two neighboring text fragments.
    merged = []

    for u, v, _ in sorted(intervals):
        if merged and u < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], v))
        else:
            merged.append((u, v))

    for u, v in merged:
        if u < lo < v:
            lo = v
        if u < hi < v:
            hi = u

    assert 1 <= lo <= first <= anchor <= tail < last <= hi <= stop
    assert hi - lo <= BODY_LEN

    for u, v in merged:
        assert not (u < lo < v or u < hi < v)

    return lo, hi


def _pack_one(sample, encoding):
    s, start, end, bounds = sample

    ids = encoding.ids
    assert ids[0] == 0 and ids[-1] == 2

    anchor = encoding.char_to_token(start)
    tail = encoding.char_to_token(end - 1)

    assert anchor is not None and tail is not None
    assert 0 < anchor <= tail < len(ids) - 1

    intervals = []

    for left, right, flag in bounds:
        u = encoding.char_to_token(left)
        v = encoding.char_to_token(right - 1)

        assert u is not None and v is not None
        assert 0 < u <= v < len(ids) - 1

        intervals.append((u, v + 1, flag))

    lo, hi = _cut(len(ids) - 1, anchor, tail, intervals)

    clip = [0] + ids[lo:hi] + [2]
    pos = anchor - lo + 1
    end_pos = tail - lo + 2

    assert 1 not in clip
    assert clip[0] == 0 and clip[-1] == 2
    assert 0 < pos < end_pos <= len(clip) - 1
    assert len(clip) <= MAX_LEN
    assert clip[pos:end_pos] == ids[anchor:tail + 1]

    # Verify that both endpoint characters belong to their tokens.
    a0, a1 = encoding.offsets[anchor]
    b0, b1 = encoding.offsets[tail]

    assert a0 <= start < a1
    assert b0 <= end - 1 < b1

    return clip, pos, end_pos


def run():
    STATS.clear()
    seq, cats, folds, y = collect()

    tok = Tokenizer.from_file(str(ROOT / "e5/tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()

    ids = []
    lens = []
    pos = []
    ends = []

    # Bound peak memory without changing row order or tokenizer settings.
    batch_size = 512

    for base in range(0, len(seq), batch_size):
        batch = seq[base:base + batch_size]
        chunks = tok.encode_batch([e[0] for e in batch])

        assert len(chunks) == len(batch)

        for sample, encoding in zip(batch, chunks):
            clip, p, q = _pack_one(sample, encoding)

            ids.extend(clip)
            lens.append(len(clip))
            pos.append(p)
            ends.append(q)

            if len(encoding.ids) > MAX_LEN:
                STATS[("token", "cropped")] += 1

        if base % (batch_size * 10) == 0:
            print("encoded", len(lens), flush=True)

    category_ids = {name: i for i, name in enumerate(NAMES)}

    pack = {
        "tokens": np.asarray(ids, dtype=np.int32),
        "lens": np.asarray(lens, dtype=np.int32),
        "pos": np.asarray(pos, dtype=np.int32),
        "ends": np.asarray(ends, dtype=np.int32),
        "folds": folds,
        "y": y,
        "cats": np.asarray(
            [category_ids[str(c)] for c in cats],
            dtype=np.int8,
        ),
    }

    assert len(lens) == EXPECTED_ROWS
    assert all(
        len(pack[name]) == EXPECTED_ROWS
        for name in ("lens", "pos", "ends", "folds", "y", "cats")
    )
    assert int(pack["lens"].sum()) == len(pack["tokens"])
    assert np.all(pack["lens"] <= MAX_LEN)
    assert np.all(pack["pos"] > 0)
    assert np.all(pack["pos"] < pack["ends"])
    assert np.all(pack["ends"] < pack["lens"])
    assert not np.any(pack["tokens"] == 1)

    offsets = np.cumsum(pack["lens"], dtype=np.int64)
    starts = offsets - pack["lens"]

    assert np.all(pack["tokens"][starts] == 0)
    assert np.all(pack["tokens"][offsets - 1] == 2)

    path = ROOT / "order23.npz"
    temporary = ROOT / "order23.tmp.npz"

    np.savez_compressed(temporary, **pack)

    # Verify the serialized schema and contents before replacing output.
    with np.load(temporary, allow_pickle=False) as check:
        assert set(check.files) == set(pack)
        for name, array in pack.items():
            assert check[name].dtype == array.dtype
            assert np.array_equal(check[name], array)

    temporary.replace(path)

    print(dict(STATS))
    print(
        len(lens),
        len(ids),
        min(lens),
        max(lens),
        sum(n == MAX_LEN for n in lens),
        hashlib.sha256(path.read_bytes()).hexdigest(),
        flush=True,
    )


class Order23Tests(unittest.TestCase):

    @staticmethod
    def sample(text, raw, previous=None, following=None):
        ms = []

        if previous is not None:
            ms.append({"side": True, "text": previous})

        j = len(ms)
        ms.append({"side": False, "text": text})

        if following is not None:
            ms.append({"side": True, "text": following})

        t = [m["text"] for m in ms]
        a = text.index(raw)

        return one(
            ms, t, (j, a, a + len(raw), raw), "Services"
        )

    def test_commercial_scrub(self):
        self.assertEqual(scrub("Цена:2.500"), "Цена:2.500")
        self.assertEqual(scrub("5000/час."), "5000/час.")
        self.assertEqual(scrub("1200р/час"), "1200р/час")
        self.assertEqual(scrub("руб./час."), "руб./час.")

    def test_contacts(self):
        for text in (
            "user" "@example.ru",
            "user @ example.ru",
            "https://example.ru/2500",
            "example.ru/path",
            "t.me/somebody",
            "@somebody",
            "127.0.0.1:8080",
            "+7 (999) 123-45-67",
            "<PHONE-#123>",
            "Адрес: ул. Ленина, д. 15",
        ):
            with self.subTest(text=text):
                self.assertEqual(scrub(text), "")

    def test_exact_anchor(self):
        s, a, b = self.sample(
            "Цена:2.500, готов оплатить.",
            "2.500",
            previous="Могу за 2500 руб",
        )

        self.assertEqual(s[a:b], "N.NNN")
        self.assertIn("равно", s)
        self.assertEqual(s[a - 4:a], ">>> ")
        self.assertEqual(s[b:b + 4], " <<<")
        self.assertNotRegex(s, r"[@\d]")

    def test_comparisons(self):
        s, a, b = self.sample(
            "Предлагаю 2000",
            "2000",
            previous="1500, 1800, 2 тыс, 2500",
        )

        self.assertEqual(s[a:b], "NNNN")
        self.assertEqual(s.count("ниже"), 2)
        self.assertIn("равно", s)
        self.assertIn("выше", s)
        self.assertNotIn("[год]", s)

    def test_temporal_context(self):
        cases = (
            ("Выпуск 2000 года", "2000", "год"),
            ("Встреча в 12:30", "12", "время"),
            ("Запись на 15.05.2026", "15.05.2026", "дата"),
            ("Приеду 12 мая", "12", "дата"),
        )

        for text, raw, kind in cases:
            with self.subTest(text=text):
                s, a, b = self.sample(text, raw)
                self.assertIn("[" + kind + "]", s)
                self.assertEqual(s[a:b], _shape(raw))

        for text in ("2000", "За 2000", "2000 рублей", "2000/час."):
            with self.subTest(text=text):
                s, _, _ = self.sample(text, "2000")
                self.assertNotIn("[год]", s)
                self.assertNotIn("[время]", s)

    def test_contact_anchor(self):
        s, a, b = self.sample(
            "Пишите https://example.ru/2500",
            "2500",
        )

        self.assertEqual(s[a:b], "скрыто")
        self.assertNotIn("example", s)
        self.assertNotIn("https", s)
        self.assertNotRegex(s, r"[@\d]")

    def test_marker_collision(self):
        s, a, b = self.sample(
            ">>> [равно] | <<< <pad> Предлагаю 3500",
            "3500",
        )

        self.assertEqual(s.count(">>>"), 1)
        self.assertEqual(s.count("<<<"), 1)
        self.assertNotIn("[равно]", s)
        self.assertNotIn("<pad>", s)
        self.assertEqual(s[a:b], "NNNN")

    def test_compound_anchor(self):
        text = "Договоримся за 2 500 руб/час."
        s, a, b = self.sample(text, "2 500 руб")

        self.assertEqual(s[a:b], "N NNN руб")
        self.assertIn("/час.", s)

    def test_rank_injectivity(self):
        values = list(range(100))
        ranks = _rank_codes(values)

        self.assertEqual(len(set(ranks.values())), len(values))
        self.assertEqual(
            [ranks[v] for v in values],
            sorted(ranks.values()),
        )

    def test_atomic_token_crop(self):
        intervals = [
            (100, 115, False),
            (195, 207, True),
            (295, 310, False),
        ]

        lo, hi = _cut(400, 200, 202, intervals)

        self.assertLessEqual(hi - lo, BODY_LEN)
        self.assertLessEqual(lo, 195)
        self.assertGreaterEqual(hi, 207)

        for u, v, _ in intervals:
            self.assertFalse(u < lo < v)
            self.assertFalse(u < hi < v)


if __name__ == "__main__":
    run()
