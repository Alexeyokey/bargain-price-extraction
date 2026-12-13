"""segments.py

Условная реконструкция границ цены после blend.predict.

Обучение сравнивает точную разметку с конкурирующими отрезками
вокруг того же числового кандидата. Функция потерь представляет
собой регуляризованный условный log-softmax по допустимым отрезкам.

Признаки описывают соединения токенов, обе границы, форму суммы,
окружение и вертикаль. Значения чисел и идентификаторы чатов
в признаки не попадают.

Применение

    model = fit(train)
    predictions = apply(model, rows, predictions)

Для внешней кросс-валидации fit вызывается отдельно на обучающей
части каждого фолда после получения базовых предсказаний.

Синтетический тест запускается командой python segments.py.
Тест, время работы и качество на реальных фолдах здесь не измерялись.
"""

import json
import re
from array import array
from collections import Counter
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


# Радиус поиска и ограничения сложности локальной решётки.
_RADIUS = 9
_MAX_SPAN = 15
_MAX_CHOICES = 128
_MAX_OCCURRENCES = 12

# Параметры регуляризации и консервативного принятия исправлений.
_L2 = 3.0
_MIN_GAIN = 1.55
_MIN_MARGIN = 0.85
_MIN_SUPPORT = 2
_BACKOFF_SUPPORT = 5
_EXTRA_SUPPORT = 3

_TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\s]", re.UNICODE)
_BLOCK = re.compile(r"<[^>]*>|[\r\n]+")
_ALPHA = re.compile(r"[^\W\d_]+", re.UNICODE)
_DIGIT = re.compile(r"\d")

# Приближение исходного генератора кандидатов из solve.py.
# Используется только для восстановления обучающих точек привязки.
_BASE_NUM = r"\d+(?:(?:[.,]\d+)|(?:[ ’'\u00a0\u202f]\d{3}(?!\d)))*"
_BASE_RUB = r"(?:руб(?:лей|ля|ль)?|р|₽)"
_BASE_UNIT = (
    r"(?:миллион(?:а|ов)?|мил|млн|мл|лям(?:а|ов)?"
    r"|тыщ|тыс(?:яч[аиу]?)?|[кk]{1,2}|т)"
)
_BASE = re.compile(
    _BASE_NUM
    + rf"(?:[^\S\n]*(?:т\. *р\.|{_BASE_UNIT}"
      rf"(?:\.?[^\S\n]*{_BASE_RUB})?|{_BASE_RUB})(?![а-яa-z]))?",
    re.I,
)

_CURRENCY = re.compile(
    r"(?:руб(?:л(?:ь|я|ей|ю|ям|ями|ях))?|р|рэ|rub"
    r"|доллар(?:а|ов)?|долл|бакс(?:а|ов)?|usd|eur|евро"
    r"|коп(?:ей(?:ка|ки|ку|ек)|еек)?)"
)
_THOUSAND = re.compile(
    r"(?:тысяч(?:а|и|у|ей)?|тыс|тыщ(?:а|и|у)?"
    r"|тыр|т[рp]|косар(?:ь|я|ей)|[кk])"
)
_MILLION = re.compile(
    r"(?:миллион(?:а|ов)?|млн|милл?|мл|лям(?:а|ов)?|[кk]{2})"
)
_NUMBER_WORD = re.compile(
    r"(?:ноль|нуль|один|одна|одно|одну|два|две|три|четыре"
    r"|пять|шесть|семь|восемь|девять|десять|одиннадцать"
    r"|двенадцать|тринадцать|четырнадцать|пятнадцать"
    r"|шестнадцать|семнадцать|восемнадцать|девятнадцать"
    r"|двадцать|тридцать|сорок|пятьдесят|шестьдесят"
    r"|семьдесят|восемьдесят|девяносто|сто|двести|триста"
    r"|четыреста|пятьсот|шестьсот|семьсот|восемьсот"
    r"|девятьсот|полтора|полторы)"
)
_OFFER = re.compile(
    r"(?:дам|даю|даете|предлага\w*|предлож\w*|готов\w*"
    r"|забер\w*|возьм\w*|куп\w*|отда\w*|прода\w*"
    r"|беру|бюджет\w*|цен\w*|устро\w*|налич\w*)"
)
_MEASURE = re.compile(
    r"(?:кг|км|см|мм|шт|штук\w*|метр\w*|размер\w*"
    r"|площад\w*|длин\w*|высот\w*|ширин\w*|глубин\w*"
    r"|год\w*|лет|дней|час\w*|минут\w*|месяц\w*|процент\w*)"
)

_ANCHOR = frozenset(("N", "W"))
_SCALE = frozenset(("K", "M", "m", "t"))
_MONEY = frozenset(("C", "S", "K", "M", "m", "t"))
_CONNECTOR = frozenset((".", ",", "+", "-", "/", "'", "Z"))
_STOP = frozenset(("O", "U", "V", "P", "B"))
_BAD_START = frozenset((".", ",", "/", "'", "Z"))
_BAD_END = frozenset((",", "+", "-", "/", "'", "Z"))


class _Token(NamedTuple):
    start: int
    end: int
    kind: str
    form: str
    gap: str
    case: str


_BORDER = _Token(-1, -1, "B", "B", "B", "B")


def _word_kind(word):
    if _CURRENCY.fullmatch(word):
        return "C"
    if _THOUSAND.fullmatch(word):
        return "K"
    if _MILLION.fullmatch(word):
        return "M"
    if _NUMBER_WORD.fullmatch(word):
        return "W"
    if word in ("м", "m"):
        return "m"
    if word in ("т", "t"):
        return "t"
    if word == "за":
        return "Z"
    if _MEASURE.fullmatch(word):
        return "U"
    if _OFFER.fullmatch(word):
        return "V"
    return "O"


def _learn_affixes(train):
    """Дополнительные буквенные элементы из повторяющихся разметок."""
    counts = Counter()

    for row in train.values():
        gold = row.get("target")
        if not isinstance(gold, str) or gold == "NONE":
            continue
        if not _DIGIT.search(gold):
            continue

        words = {
            w for w in _ALPHA.findall(gold.lower().replace("ё", "е"))
            if len(w) <= 12 and _word_kind(w) == "O"
        }
        counts.update(words)

    return frozenset(
        word for word, count in counts.items()
        if count >= _EXTRA_SUPPORT
    )


def _gap(s):
    if not s:
        return "join"
    if "\u00a0" in s or "\u202f" in s:
        return "nbsp"
    return "space" if len(s) == 1 else "wide"


def _tokenize(text, affixes):
    tokens = []
    end = 0

    for match in _TOKEN.finditer(text):
        raw = match.group()
        word = raw.lower().replace("ё", "е")
        gap = _gap(text[end:match.start()]) if tokens else "B"
        case = "-"

        if raw.isdecimal():
            kind = "N"
            form = "N" + str(min(len(raw), 7))

        elif raw in "₽$€£¥":
            kind = "S"
            form = raw

        elif raw.isalpha():
            kind = _word_kind(word)
            if kind == "O" and word in affixes:
                kind = "A"

            if kind in ("C", "K", "M", "m", "t", "A"):
                form = kind + "_" + word
            elif kind in ("O", "U", "V"):
                form = kind + str(min(len(word), 5))
            else:
                form = kind

            case = "upper" if raw.isupper() else (
                "title" if raw[:1].isupper() else "lower"
            )

        elif raw in (".", ",", "+", "/"):
            kind = form = raw

        elif raw in ("-", "–", "—"):
            kind = form = "-"

        elif raw in ("'", "’"):
            kind = form = "'"

        else:
            kind = "P"
            form = raw if raw in "?!%:;()×²³" else "P"

        tokens.append(_Token(
            match.start(), match.end(), kind, form, gap, case
        ))
        end = match.end()

    return tokens


def _buyer_texts(row):
    payload = row.get("payload", [])
    messages = json.loads(payload) if isinstance(payload, str) else payload

    for message in messages or ():
        if not isinstance(message, dict) or message.get("side") is not False:
            continue

        text = message.get("text")
        if isinstance(text, str) and text:
            yield text


def _occurrences(row, raw, affixes):
    """Находим точные вхождения с сохранением исходных смещений."""
    found = []

    for message in _buyer_texts(row):
        if raw not in message:
            continue

        for text in _BLOCK.split(message):
            if raw not in text:
                continue

            tokens = _tokenize(text, affixes)
            starts = {t.start: i for i, t in enumerate(tokens)}
            ends = {t.end: i + 1 for i, t in enumerate(tokens)}

            pos = text.find(raw)
            while pos >= 0:
                a = starts.get(pos)
                b = ends.get(pos + len(raw))

                if a is not None and b is not None and a < b:
                    # Исключаем совпадения внутри буквенно-цифровых кодов.
                    embedded = (
                        tokens[a].kind == "N"
                        and a > 0
                        and tokens[a].gap == "join"
                        and tokens[a - 1].kind in ("O", "U", "V")
                    )

                    if not embedded:
                        found.append((text, tokens, (a, b)))
                        if len(found) > _MAX_OCCURRENCES:
                            return []

                pos = text.find(raw, pos + 1)

    return found


def _training_seeds(text, tokens, gold):
    """Проецируем исходные числовые кандидаты на размеченный отрезок."""
    a, b = gold
    starts = {t.start: i for i, t in enumerate(tokens)}
    ends = {t.end: i + 1 for i, t in enumerate(tokens)}
    seeds = set()

    for match in _BASE.finditer(text):
        i = starts.get(match.start())
        j = ends.get(match.end())

        if i is None or j is None or i >= b or j <= a:
            continue

        left = max(a, i)
        right = min(b, j)

        if any(tokens[k].kind in _ANCHOR for k in range(left, right)):
            seeds.add((i, j))

    if not seeds:
        for i in range(a, b):
            if tokens[i].kind in _ANCHOR:
                seeds.add((i, i + 1))

    if not seeds:
        for i in range(a, b):
            if tokens[i].kind in _SCALE:
                seeds.add((i, i + 1))

    return sorted(seeds)


def _choices(tokens, source):
    """Локальная решётка возможных расширений и разбиений."""
    a, b = source

    if b - a > _MAX_SPAN:
        return [source]

    anchors = [
        i for i in range(a, b)
        if tokens[i].kind in _ANCHOR
    ]

    if not anchors:
        anchors = [
            i for i in range(a, b)
            if tokens[i].kind in _SCALE
        ]

    if not anchors:
        return [source]

    lo = a
    hi = b

    while lo > 0 and a - lo < _RADIUS:
        if tokens[lo - 1].kind in _STOP:
            break
        lo -= 1

    while hi < len(tokens) and hi - b < _RADIUS:
        if tokens[hi].kind in _STOP:
            break
        hi += 1

    result = [source]
    seen = {source}

    for anchor in anchors:
        for left in range(lo, anchor + 1):
            if tokens[left].kind in _BAD_START:
                continue

            limit = min(hi, left + _MAX_SPAN)

            for right in range(anchor + 1, limit + 1):
                span = (left, right)

                if span in seen or tokens[right - 1].kind in _BAD_END:
                    continue

                # Не создаём предложения, пересекающие чужое слово.
                if any(tokens[k].kind in _STOP
                       for k in range(left, right)):
                    continue

                seen.add(span)
                result.append(span)

                if len(result) > _MAX_CHOICES:
                    return [source]

    return result


def _at(tokens, i):
    return tokens[i] if 0 <= i < len(tokens) else _BORDER


def _support_keys(tokens, i, state):
    left = _at(tokens, i - 1)
    right = _at(tokens, i)

    coarse = (state, left.kind, right.kind)
    fine = (state, left.form, right.form, right.gap)

    return coarse, fine


def _gold_edges(tokens, span):
    a, b = span
    yield a, "L"
    yield b, "R"

    for i in range(a + 1, b):
        yield i, "J"


def _edit_edges(source, target):
    """Решения о соединении и разрезе, необходимые для изменения."""
    a, b = source
    c, d = target

    if c > a:
        yield c, "L"

    if d < b:
        yield d, "R"

    for i in range(c + 1, d):
        if not a < i < b:
            yield i, "J"


class _Context:
    """Общие признаки локального окна и кэш признаков разрезов."""

    def __init__(self, tokens, vertical):
        self.tokens = tokens
        self.vertical = str(vertical or "")
        self.edge_cache = {}
        self.span_cache = {}

    def edge(self, i, state):
        key = (i, state)
        cached = self.edge_cache.get(key)
        if cached is not None:
            return cached

        t = self.tokens
        p = _at(t, i - 2)
        x = _at(t, i - 1)
        y = _at(t, i)
        q = _at(t, i + 1)

        pair = (x.kind, y.kind)
        gap = y.gap
        v = self.vertical

        features = (
            ("edge", state, pair),
            ("gap", state, pair, gap),
            ("fine", state, x.form, y.form),
            ("fine_gap", state, x.form, y.form, gap),
            ("left_context", state, p.kind, pair),
            ("right_context", state, pair, q.kind),
            ("window", state, p.kind, pair, q.kind),
            ("left_style", state, pair, x.gap, gap),
            ("right_style", state, pair, gap, q.gap),
            ("case", state, pair, x.case, y.case),
            ("vertical_edge", state, v, pair),
            ("vertical_gap", state, v, pair, gap),
            ("vertical_fine", state, v, x.form, y.form),
        )

        self.edge_cache[key] = features
        return features

    def features(self, span):
        cached = self.span_cache.get(span)
        if cached is not None:
            return cached

        a, b = span
        t = self.tokens
        body = t[a:b]

        first = body[0]
        last = body[-1]
        left = _at(t, a - 1)
        right = _at(t, b)
        left2 = _at(t, a - 2)
        right2 = _at(t, b + 1)

        shape = tuple(x.kind for x in body)
        fine_shape = tuple(x.form for x in body)
        gaps = tuple(x.gap for x in body[1:])
        v = self.vertical

        numbers = [x for x in body if x.kind == "N"]
        n_numbers = min(4, len(numbers))
        n_words = min(4, shape.count("W"))
        n_scale = min(3, sum(k in _SCALE for k in shape))
        has_currency = "C" in shape or "S" in shape
        has_dot = "." in shape
        has_connector = any(k in _CONNECTOR for k in shape)
        compact = bool(gaps) and all(g == "join" for g in gaps)

        structure = (
            n_numbers,
            n_words,
            n_scale,
            has_currency,
            has_dot,
        )

        features = [
            ("length", min(b - a, 9)),
            ("shape", shape),
            ("fine_shape", fine_shape),
            ("spaced_shape", shape, gaps),
            ("vertical_shape", v, shape),
            ("structure", structure),
            ("vertical_structure", v, structure),
            ("ends", first.kind, last.kind),
            ("fine_ends", first.form, last.form),
            ("outer", left.kind, right.kind),
            ("outer_shape", left.kind, shape, right.kind),
            ("start", left.kind, first.form),
            ("finish", last.form, right.kind),
            ("start_gap", left.kind, first.kind, first.gap),
            ("finish_gap", last.kind, right.kind, right.gap),
            ("context_left", left2.kind, left.kind, first.kind),
            ("context_right", last.kind, right.kind, right2.kind),
            ("context_v", v, left.kind, right.kind),
            ("edge_cases", first.case, last.case),
            ("currency", has_currency, last.kind),
            ("scale", n_scale, last.kind),
            ("number_count", n_numbers, n_scale),
            ("compact", compact, first.kind, last.kind),
            ("connector", has_connector, n_numbers, n_scale),
            ("outside_money", left.kind in _MONEY,
             right.kind in _MONEY, structure),
            ("outside_number", left.kind in _ANCHOR,
             right.kind in _ANCHOR, n_numbers),
        ]

        if numbers:
            widths = tuple(x.form for x in numbers)
            features.extend((
                ("widths", widths),
                ("width_structure", widths, n_scale, has_currency),
                ("width_ends", widths[0], widths[-1], last.kind),
                ("width_vertical", v, widths[0], last.kind),
            ))

        if len(numbers) >= 2:
            features.extend((
                ("compound", numbers[0].form, numbers[-1].form,
                 numbers[-1].gap, n_scale),
                ("compound_shape", shape, numbers[-1].form),
            ))

        if last.kind == ".":
            previous = _at(t, b - 2)
            features.extend((
                ("terminal_dot", previous.form, right.kind),
                ("terminal_dot_shape", previous.kind, structure),
                ("terminal_dot_gap", previous.form, last.gap),
            ))

        features.extend(self.edge(a, "L"))
        features.extend(self.edge(b, "R"))

        for i in range(a + 1, b):
            features.extend(self.edge(i, "J"))

        result = tuple(features)
        self.span_cache[span] = result
        return result


class _Design:
    """Разреженная матрица с группами альтернатив переменной длины."""

    def __init__(self):
        self.vocab = {}
        self.indices = array("i")
        self.indptr = array("i", [0])
        self.starts = []
        self.weights = []

    def add(self, context, choices, weight):
        self.starts.append(len(self.indptr) - 1)
        self.weights.append(weight)

        vocab = self.vocab

        for span in choices:
            for feature in context.features(span):
                index = vocab.get(feature)
                if index is None:
                    index = len(vocab)
                    vocab[feature] = index

                self.indices.append(index)

            self.indptr.append(len(self.indices))

    def train(self):
        if not self.starts:
            return {}

        indices = np.frombuffer(self.indices, dtype=np.int32)
        indptr = np.frombuffer(self.indptr, dtype=np.int32)

        x = csr_matrix(
            (
                np.ones(len(indices), dtype=np.float64),
                indices,
                indptr,
            ),
            shape=(len(indptr) - 1, len(self.vocab)),
        )
        x.sum_duplicates()
        x.sort_indices()

        starts = np.asarray(self.starts, dtype=np.int64)
        sizes = np.diff(np.append(starts, x.shape[0]))
        weights = np.asarray(self.weights, dtype=np.float64)
        xt = x.T

        # В каждой группе первая строка соответствует gold.
        # Нормализация выполняется независимо внутри каждой группы.
        def objective(coef):
            scores = x @ coef
            maximum = np.maximum.reduceat(scores, starts)
            probabilities = np.exp(scores - np.repeat(maximum, sizes))
            normalizer = np.add.reduceat(probabilities, starts)

            losses = maximum + np.log(normalizer) - scores[starts]
            loss = weights @ losses + 0.5 * _L2 * (coef @ coef)

            probabilities *= np.repeat(weights / normalizer, sizes)
            probabilities[starts] -= weights

            gradient = xt @ probabilities + _L2 * coef
            return float(loss), np.asarray(gradient, dtype=np.float64)

        with threadpool_limits(limits=1, user_api="blas"):
            result = minimize(
                objective,
                np.zeros(x.shape[1], dtype=np.float64),
                method="L-BFGS-B",
                jac=True,
                options={
                    "maxiter": 55,
                    "maxcor": 8,
                    "ftol": 1e-8,
                    "gtol": 1e-5,
                },
            )

        if not np.isfinite(result.x).all():
            raise FloatingPointError("Некорректные веса модели границ")

        return {
            feature: float(result.x[index])
            for feature, index in self.vocab.items()
            if abs(result.x[index]) > 1e-10
        }


def fit(train):
    """Обучает условную модель исключительно по переданному train."""
    affixes = _learn_affixes(train)
    design = _Design()
    coarse_counts = Counter()
    fine_counts = Counter()

    for row in train.values():
        gold = row.get("target")

        if not isinstance(gold, str) or not gold or gold == "NONE":
            continue

        occurrences = _occurrences(row, gold, affixes)
        if not occurrences:
            continue

        groups = []
        coarse_seen = set()
        fine_seen = set()

        for text, tokens, target in occurrences:
            if target[1] - target[0] > _MAX_SPAN:
                continue

            for i, state in _gold_edges(tokens, target):
                coarse, fine = _support_keys(tokens, i, state)
                coarse_seen.add(coarse)
                fine_seen.add(fine)

            context = _Context(tokens, row.get("vertical"))
            unique_groups = set()

            for source in _training_seeds(text, tokens, target):
                choices = _choices(tokens, source)

                if len(choices) < 2 or target not in choices:
                    continue

                # Несколько исходных кандидатов могут порождать
                # совершенно одинаковую задачу выбора отрезка.
                signature = tuple(sorted(choices))
                if signature in unique_groups:
                    continue

                unique_groups.add(signature)

                ordered = [target]
                ordered.extend(span for span in choices if span != target)
                groups.append((context, ordered))

        # Повтор одного сообщения не увеличивает статистику поддержки.
        coarse_counts.update(coarse_seen)
        fine_counts.update(fine_seen)

        # Общий вес одного чата не зависит от числа его вхождений.
        if groups:
            weight = 1.0 / len(groups)
            for context, choices in groups:
                design.add(context, choices, weight)

    coefficients = design.train()

    return {
        "affixes": affixes,
        "coef": coefficients,
        "coarse": dict(coarse_counts),
        "fine": dict(fine_counts),
        "groups": len(design.starts),
    }


def _evidence(model, tokens, source, target):
    """Проверяет независимую поддержку каждого изменённого разреза."""
    penalty = 0.0
    changes = 0

    for i, state in _edit_edges(source, target):
        changes += 1
        coarse, fine = _support_keys(tokens, i, state)
        n_fine = model["fine"].get(fine, 0)
        n_coarse = model["coarse"].get(coarse, 0)

        x = _at(tokens, i - 1)
        y = _at(tokens, i)

        # Для выученных буквенных дополнений нужна поддержка
        # соответствующей буквенной формы.
        specific = x.kind == "A" or y.kind == "A"

        if specific and n_fine < _MIN_SUPPORT:
            return None

        if n_fine >= _MIN_SUPPORT:
            if n_fine < 4:
                penalty = max(penalty, 0.30)
        elif n_coarse >= _BACKOFF_SUPPORT:
            penalty = max(penalty, 0.65)
        else:
            return None

        if state == "J" and x.kind == y.kind == "N":
            if n_fine < _MIN_SUPPORT:
                return None

    if not changes:
        return None

    # Более длинная реконструкция требует несколько большей уверенности.
    return penalty + 0.10 * max(0, changes - 2)


def _score(context, span, coefficients):
    return sum(
        coefficients.get(feature, 0.0)
        for feature in context.features(span)
    )


def _reconstruct(model, row, text, tokens, source):
    a, b = source
    raw = text[tokens[a].start:tokens[b - 1].end]
    choices = _choices(tokens, source)

    if len(choices) < 2:
        return raw

    context = _Context(tokens, row.get("vertical"))
    coefficients = model["coef"]
    original = _score(context, source, coefficients)

    best = source
    best_score = original
    second_score = -np.inf

    for span in choices[1:]:
        score = _score(context, span, coefficients)

        if score > best_score:
            second_score = best_score
            best_score = score
            best = span
        elif score > second_score:
            second_score = score

    if best == source:
        return raw

    if best_score - second_score < _MIN_MARGIN:
        return raw

    penalty = _evidence(model, tokens, source, best)
    if penalty is None:
        return raw

    if best_score - original < _MIN_GAIN + penalty:
        return raw

    left, right = best
    candidate = text[tokens[left].start:tokens[right - 1].end]

    if not candidate or candidate == "NONE":
        return raw

    return candidate


def apply(model, rows, predictions):
    """Возвращает новый словарь в порядке rows без изменения NONE."""
    result = {
        key: predictions.get(key, "NONE")
        for key in rows
    }

    if not model or not model.get("coef"):
        return result

    affixes = model["affixes"]

    for key, row in rows.items():
        raw = result[key]

        if not isinstance(raw, str) or not raw or raw == "NONE":
            continue

        occurrences = _occurrences(row, raw, affixes)
        if not occurrences:
            continue

        proposal = None
        ambiguous = False

        for text, tokens, source in occurrences:
            candidate = _reconstruct(model, row, text, tokens, source)

            if candidate == raw:
                ambiguous = True
                break

            if proposal is None:
                proposal = candidate
            elif proposal != candidate:
                ambiguous = True
                break

        if proposal is not None and not ambiguous:
            result[key] = proposal

    return result


def self_test():
    """Синтетические проверки с раздельными обучающими и тестовыми чатами."""

    def make_row(text, target=None, vertical="Goods", encoded=False):
        if isinstance(text, str):
            text = [text]

        messages = [{"side": True, "text": "999 €"}]
        messages.extend({"side": False, "text": s} for s in text)

        row = {
            "vertical": vertical,
            "payload": (
                json.dumps(messages, ensure_ascii=False)
                if encoded else messages
            ),
        }

        if target is not None:
            row["target"] = target

        return row

    train = {}

    for i in range(48):
        n = str(110 + i)
        m = str(10 + i)
        tail = str(300 + i)

        train["currency_" + str(i)] = make_row(
            f"Дам {n} €",
            f"{n} €",
            encoded=i % 2 == 0,
        )
        train["dot_" + str(i)] = make_row(
            f"Дам {n} руб.",
            f"{n} руб",
        )
        train["compound_" + str(i)] = make_row(
            f"Дам {m} млн {tail} тыс рублей",
            f"{m} млн {tail} тыс рублей",
            "Transport",
        )
        train["prefix_" + str(i)] = make_row(
            f"Бюджет тысяч {m}",
            f"тысяч {m}",
        )
        train["compact_" + str(i)] = make_row(
            f"Дам {n}$",
            f"{n}$",
        )
        train["unit_yes_" + str(i)] = make_row(
            f"Дам {m} м",
            f"{m} м",
            "Transport",
        )
        train["unit_no_" + str(i)] = make_row(
            f"Дам {m} м",
            m,
            "Goods",
        )
        train["simple_" + str(i)] = make_row(
            f"Дам {n}",
            n,
        )
        train["none_" + str(i)] = make_row(
            f"У вас {n} €?",
            "NONE",
        )

    model = fit(train)
    assert model["groups"] > 0
    assert model["coef"]

    cases = [
        ("Дам 784 €", "784", "784 €", "Goods"),
        ("Дам 784 €", "784 €", "784 €", "Goods"),
        ("Дам 784 руб.", "784 руб.", "784 руб", "Goods"),
        ("Дам 784 руб.", "784 руб", "784 руб", "Goods"),
        ("Дам 784$", "784", "784$", "Goods"),
        ("Бюджет тысяч 87", "87", "тысяч 87", "Goods"),
        (
            "Дам 87 млн 654 тыс рублей",
            "87 млн",
            "87 млн 654 тыс рублей",
            "Transport",
        ),
        (
            "Дам 87 млн 654 тыс рублей",
            "654 тыс рублей",
            "87 млн 654 тыс рублей",
            "Transport",
        ),
        ("Дам 87 м", "87", "87 м", "Transport"),
        ("Дам 87 м", "87", "87", "Goods"),
        ("Дам 784", "784", "784", "Goods"),
        ("Дам 784 €", "NONE", "NONE", "Goods"),
        ("Дам 1784 €", "784", "784", "Goods"),
        ("<PRICE-784> €", "784", "784", "Goods"),
        ("Артикул А784 €", "784", "784", "Goods"),
        ("Дам 784 неизвестно", "784", "784", "Goods"),
        ("Дам 784 € или 784", "784", "784", "Goods"),
        (["Дам 784 €", "Дам 784"], "784", "784", "Goods"),
        (["Дам 784 €", "Дам 784 €"], "784", "784 €", "Goods"),
    ]

    rows = {}
    base = {}
    expected = {}

    for i, (text, raw, gold, vertical) in enumerate(cases):
        key = str(i)
        rows[key] = make_row(
            text,
            target="ЭТА МЕТКА НЕ ДОЛЖНА ЧИТАТЬСЯ",
            vertical=vertical,
            encoded=i % 2 == 0,
        )
        base[key] = raw
        expected[key] = gold

    rows["seller"] = {
        "vertical": "Goods",
        "payload": [{"side": True, "text": "Дам 784 €"}],
    }
    base["seller"] = "784"
    expected["seller"] = "784"

    saved_base = dict(base)
    actual = apply(model, rows, base)

    assert actual is not base
    assert base == saved_base
    assert list(actual) == list(rows)

    for key, gold in expected.items():
        assert actual[key] == gold, (
            key, base[key], actual[key], gold,
        )

    # Повторное применение к уже исправленным синтетическим примерам.
    assert apply(model, rows, actual) == actual

    # Проверка отсутствия зависимости от меток на этапе применения.
    unlabeled = {
        key: {k: v for k, v in row.items() if k != "target"}
        for key, row in rows.items()
    }
    assert apply(model, unlabeled, base) == actual

    # Без положительных обучающих примеров исправления отключены.
    empty = fit({})
    assert apply(empty, rows, base) == base

    negative = fit({"x": make_row("Дам 784 €", "NONE")})
    assert apply(negative, rows, base) == base

    # Одинаковые ширины и формы должны давать одинаковые признаки.
    t1 = _tokenize("Дам 123 млн 456 тыс рублей", model["affixes"])
    t2 = _tokenize("Дам 987 млн 654 тыс рублей", model["affixes"])
    f1 = _Context(t1, "Transport").features((1, len(t1)))
    f2 = _Context(t2, "Transport").features((1, len(t2)))
    assert f1 == f2

    # Все изменённые ответы обязаны быть точными подстроками покупателя.
    for key, value in actual.items():
        if value != base[key]:
            assert any(value in text for text in _buyer_texts(rows[key]))

    print(
        "Синтетические проверки пройдены.",
        "Групп обучения", model["groups"],
        "Признаков", len(model["coef"]),
        "Примеров проверки", len(rows),
    )


if __name__ == "__main__":
    self_test()
