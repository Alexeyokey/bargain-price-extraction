"""Локальный классификатор кандидатов для neural.py.

В ветке model == 'nn' функции pipeline.run используйте

    from neural import fit
    p = fit(a, b, y, DATA / 'models', seed, epochs)

Для полного обучения передавайте epochs=4 и выбирайте эпоху по OOF.
Целевой macro F1 0.87 требует экспериментальной проверки на данных.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import copy
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from numbers import Real

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


_BATCH = 32
_MAX_LENGTH = 192
_MAX_LR = 5e-5
_MARKERS = ("[PRICE_START]", "[PRICE_END]")

_VERTICALS = {
    "Goods": "Товары",
    "Realty": "Недвижимость",
    "Services": "Услуги",
    "Transport": "Транспорт",
}

_RESERVED = re.compile(
    r"\[(?:PRICE_START|PRICE_END|CLS|SEP|PAD|MASK|UNK)\]",
    re.I,
)
_HEADER = re.compile(r"^\s*([^.]+)\.\s*Покупатель:\s*", re.I)
_MARKED = re.compile(r">>>\s*(.*?)\s*<<<", re.S)
_DIGIT_TOKEN = re.compile(r"(?:##|▁)?\d+")
_LONG_NUMBER = re.compile(r"(?<!\d)\d{9,}(?!\d)")
_SPACE = re.compile(r"\s+")

_OFFER_LEFT = re.compile(
    r"(?:забер\w*|возьм\w*|куплю|беру|готов\w*|предлага\w*|"
    r"дам|даю|могу|отдад\w*|уступ\w*|продад\w*|соглас\w*|"
    r"рассмотр\w*|сдела\w*|улож\w*|бюджет\w*|максимум)"
    r"(?:\s+\S+){0,4}\s*$"
)
_OFFER_RIGHT = re.compile(
    r"^\s*(?:[.,!?—-]\s*)?(?:\S+\s+){0,3}"
    r"(?:забер\w*|возьм\w*|куплю|беру|готов\w*|отдад\w*|"
    r"уступ\w*|продад\w*|соглас\w*|смож\w*|устро\w*|"
    r"пойдет|подойдет|реально|можно)"
)
_ASK_PRICE = re.compile(
    r"сколько|почем|какая\s+цен|стоимост|скольк\w*\s+стоит|"
    r"цен[ау]\s+(?:за|на)|расценк|прайс"
)
_EXPENSE = re.compile(
    r"залог|предоплат|комисси|аванс|доставк|пересылк|"
    r"рассрочк|платеж|ежемесяч|остаток|доплат"
)
_QUANTITY = re.compile(
    r"^\s*(?:штук\w*|шт\.?|чел\w*|кг|км|мм|см|м2|м²|"
    r"кв\.?\s*м|метр\w*|час\w*|дн\w*|день|сут\w*|"
    r"месяц\w*|минут\w*|раз\w*|этаж\w*|комнат\w*|"
    r"год\w*|лет|литр\w*|процент\w*|%)(?!\w)"
)
_CURRENCY = re.compile(
    r"руб\w*|₽|тыс\w*|млн|миллион\w*|лям\w*|"
    r"\d\s*(?:[кk]{1,2}|т\.?\s*р\.?|р\.?)(?!\w)"
)
_DISCOUNT_LEFT = re.compile(
    r"(?:скин\w*|сброс\w*|уступ\w*|скидк\w*|дешевле|"
    r"торг\w*|минус|убер\w*)(?:\s+\S+){0,2}\s*$"
)
_AMOUNT_LEFT = re.compile(
    r"(?:^|\s)(за|до|от|по|на|около|примерно|в|еще)\s*$"
)


def _number(value):
    if not isinstance(value, Real):
        return 0.0
    value = float(value)
    if not math.isfinite(value):
        return 0.0
    return max(-1e15, min(1e15, value))


def _clean(text):
    text = _RESERVED.sub(" ", str(text or ""))
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return _SPACE.sub(" ", text).strip()


def _context(text):
    text = _clean(text)
    return _LONG_NUMBER.sub("0000000000", text)


@dataclass
class _Candidate:
    chat: object
    raw: str
    vertical: str
    left: str
    right: str
    before: str
    after: str
    value: float
    features: dict


def _parse(record, index):
    legacy = isinstance(record, (str, np.str_))

    if legacy:
        text = str(record)
        raw = None
        chat = index
        value = 0.0
        basic = {}
        structured = {}
    else:
        if len(record) < 9:
            raise ValueError("Ожидаются записи examples(..., True)")
        text = str(record[8])
        raw = str(record[1])
        chat = record[0]
        value = max(0.0, _number(record[2]))
        basic = record[3] or {}
        structured = record[7] or {}

    header = _HEADER.match(text)
    vertical = str(basic.get("vertical", ""))
    if header:
        vertical = vertical or header.group(1).strip()
        text = text[header.end():]

    if not vertical:
        vertical = next(
            (v for v in _VERTICALS if structured.get(v)),
            "",
        )

    delimiter = " >>> " + raw + " <<< " if raw is not None else None
    if delimiter and delimiter in text:
        left, _, tail = text.partition(delimiter)
    else:
        match = _MARKED.search(text)
        if match is None:
            raise ValueError(
                f"В записи {index} отсутствуют маркеры цены"
            )
        extracted = match.group(1)
        if raw is not None and _clean(raw) != _clean(extracted):
            raise ValueError(
                f"В записи {index} выделен другой кандидат"
            )
        raw = extracted if raw is None else raw
        left = text[:match.start()]
        tail = text[match.end():]

    parts = re.split(r"\s*\[SEP\]\s*", tail, maxsplit=2)
    right = parts[0]
    before = parts[1] if len(parts) > 1 else ""
    after = parts[2] if len(parts) > 2 else ""
    before = re.sub(r"^\s*До:\s*", "", before, flags=re.I)
    after = re.sub(r"^\s*После:\s*", "", after, flags=re.I)

    if legacy:
        digits = re.sub(r"\D", "", raw)
        if digits and len(digits) <= 14:
            value = float(digits)
            if re.search(r"тыс|[кk]\b|т\.?\s*р", raw, re.I):
                value *= 1000.0

    features = {}
    for key, x in structured.items():
        if isinstance(x, (Real, np.bool_)):
            x = _number(x) if not isinstance(x, np.bool_) else float(x)
            if key in {
                "value", "nominal", "length", "index", "numbers",
                "candidate_count", "same_before", "same_after",
                "repeat_count",
            }:
                x = math.log1p(max(0.0, x))
            features["s_" + str(key)] = x

    for key, x in basic.items():
        if isinstance(x, (bool, np.bool_)):
            features["b_" + str(key)] = float(x)

    for name in _VERTICALS:
        features["vertical_" + name] = float(name == vertical)

    l = _clean(left).lower().replace("ё", "е")
    r = _clean(right).lower().replace("ё", "е")
    s = _clean(raw).lower().replace("ё", "е")
    local = l[-45:] + " " + s + " " + r[:45]
    digits = re.sub(r"\D", "", s)
    n_digits = len(digits)
    zeros = len(digits) - len(digits.rstrip("0"))
    prep = _AMOUNT_LEFT.search(l)

    features.update(
        log_amount=math.log1p(value),
        log_left=math.log1p(len(l)),
        log_right=math.log1p(len(r)),
        log_before=math.log1p(len(before)),
        log_after=math.log1p(len(after)),
        log_span=math.log1p(len(s)),
        digit_count=min(n_digits, 14),
        trailing_zeros=min(zeros, 7),
        zero_fraction=zeros / max(1, n_digits),
        spelled=float(not digits),
        decimal=float(bool(re.search(r"\d[,.]\d", s))),
        grouped=float(bool(re.search(r"\d[ '’]\d{3}", s))),
        explicit_currency=float(bool(_CURRENCY.search(s))),
        offer_left=float(bool(_OFFER_LEFT.search(l[-65:]))),
        offer_right=float(bool(_OFFER_RIGHT.search(r[:65]))),
        ask_price=float(bool(_ASK_PRICE.search(local))),
        expense=float(bool(_EXPENSE.search(local))),
        quantity_after=float(bool(_QUANTITY.search(r))),
        discount_left=float(bool(_DISCOUNT_LEFT.search(l[-50:]))),
        question_near=float("?" in r[:18]),
        left_empty=float(not l.strip(" .,!?-")),
        right_empty=float(not r.strip(" .,!?-")),
        left_number=float(bool(re.search(r"\d", l))),
        right_number=float(bool(re.search(r"\d", r))),
        starts_reply=float(
            after.lstrip().lower().startswith("продавец:")
        ),
        starts_followup=float(
            after.lstrip().lower().startswith("покупатель:")
        ),
        raw_before=float(bool(s and s in before.lower())),
        raw_after=float(bool(s and s in after.lower())),
        small_integer=float(0 < value <= 24 and value.is_integer()),
        round10=float(value > 0 and value % 10 == 0),
        round1000=float(value > 0 and value % 1000 == 0),
        nonzero=float(value > 0),
    )

    for word in ("за", "до", "от", "по", "на", "около", "в"):
        features["prep_" + word] = float(
            prep is not None and prep.group(1) == word
        )

    for k in (1, 2, 3, 4, 5, 6, 7):
        features[f"digits_{k}"] = float(min(n_digits, 7) == k)

    for k in range(2, 8):
        features[f"amount_ge_{k}"] = float(value >= 10 ** k)

    return _Candidate(
        chat=chat,
        raw=raw,
        vertical=vertical,
        left=_context(left),
        right=_context(right),
        before=_context(before),
        after=_context(after),
        value=value,
        features=features,
    )


def _prepare(records):
    rows = [_parse(r, i) for i, r in enumerate(records)]
    groups = defaultdict(list)

    for i, row in enumerate(rows):
        groups[row.chat].append(i)

    for indices in groups.values():
        values = [rows[i].value for i in indices]
        distinct = sorted(set(v for v in values if v > 0))
        ranks = {v: j for j, v in enumerate(distinct)}
        raw_counts = Counter(rows[i].raw for i in indices)
        value_counts = Counter(values)
        maximum = max(values, default=0.0)
        monetary = [
            rows[i].value for i in indices
            if rows[i].features["explicit_currency"]
            or rows[i].features.get("s_money", 0.0)
        ]
        offer_values = [
            rows[i].value for i in indices
            if rows[i].features["offer_left"]
            or rows[i].features["offer_right"]
            or rows[i].features.get("s_budget", 0.0)
        ]
        max_money = max(monetary, default=0.0)
        max_offer = max(offer_values, default=0.0)
        previous_max = 0.0

        for j, i in enumerate(indices):
            row = rows[i]
            v = row.value
            rank = ranks.get(v, 0)
            row.features.update(
                chat_position=j / max(1, len(indices) - 1),
                chat_log_count=math.log1p(len(indices)),
                chat_log_distinct=math.log1p(len(distinct)),
                chat_log_raw_count=math.log1p(raw_counts[row.raw]),
                chat_value_count=math.log1p(value_counts[v]),
                chat_value_rank=rank / max(1, len(distinct) - 1),
                chat_log_max=math.log1p(maximum),
                chat_log_gap=math.log1p(maximum) - math.log1p(v),
                chat_ratio=v / max(1.0, maximum),
                chat_minimum=float(bool(distinct) and v == distinct[0]),
                chat_maximum=float(v > 0 and v == maximum),
                chat_has_money=float(max_money > 0),
                chat_highest_money=float(v > 0 and v == max_money),
                chat_has_offer=float(max_offer > 0),
                chat_highest_offer=float(v > 0 and v == max_offer),
                chat_above_offer=float(max_offer > 0 and v > max_offer),
                chat_below_offer=float(0 < v < max_offer),
                chat_raise=float(previous_max > 0 and v > previous_max),
                chat_lower=float(0 < v < previous_max),
                chat_first=float(j == 0),
                chat_last=float(j + 1 == len(indices)),
            )
            previous_max = max(previous_max, v)

    return rows, list(groups.values())


def _numeric_features(train, target):
    names = sorted({k for row in train for k in row.features})

    def matrix(rows):
        result = np.empty((len(rows), len(names)), dtype=np.float32)
        for i, row in enumerate(rows):
            result[i] = [
                _number(row.features.get(k, 0.0)) for k in names
            ]
        return result

    a = matrix(train)
    b = matrix(target)

    mean = a.mean(axis=0, dtype=np.float64)
    std = a.std(axis=0, dtype=np.float64)
    keep = std > 1e-7

    if not keep.any():
        return np.zeros((len(train) + len(target), 1), dtype=np.float32)

    scale = np.maximum(std[keep], 0.20)
    x = np.concatenate((a[:, keep], b[:, keep]), axis=0)
    x = (x - mean[keep]) / scale
    return np.ascontiguousarray(np.clip(x, -4.0, 4.0), dtype=np.float32)


def _load_encoder(path):
    tokenizer = AutoTokenizer.from_pretrained(
        str(path),
        use_fast=True,
        local_files_only=True,
        trust_remote_code=False,
    )
    encoder = AutoModel.from_pretrained(
        str(path),
        local_files_only=True,
        trust_remote_code=False,
        add_pooling_layer=False,
    )

    old_vocab = tokenizer.get_vocab()
    old_size = encoder.get_input_embeddings().num_embeddings

    tokenizer.add_special_tokens(
        {"additional_special_tokens": list(_MARKERS)},
        replace_additional_special_tokens=False,
    )

    marker_ids = [
        tokenizer.convert_tokens_to_ids(token) for token in _MARKERS
    ]

    if (
        len(set(marker_ids)) != 2
        or any(i is None or i == tokenizer.unk_token_id for i in marker_ids)
    ):
        raise RuntimeError("Не удалось создать два маркера цены")

    if len(tokenizer) > old_size:
        encoder.resize_token_embeddings(len(tokenizer))

    embeddings = encoder.get_input_embeddings().weight

    with torch.no_grad():
        for marker, marker_id, anchor in zip(
            _MARKERS, marker_ids, ("«", "»")
        ):
            if marker in old_vocab and marker_id < old_size:
                continue
            anchor_ids = tokenizer.encode(
                anchor, add_special_tokens=False
            )
            anchor_ids = [
                i for i in anchor_ids
                if i < old_size and i != tokenizer.unk_token_id
            ]
            if not anchor_ids:
                anchor_ids = [tokenizer.sep_token_id]
            initial = embeddings[anchor_ids].mean(dim=0)
            embeddings[marker_id].copy_(
                initial + 0.002 * torch.randn_like(initial)
            )

    if any(
        x is None for x in (
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.pad_token_id,
        )
    ):
        raise ValueError("Ожидается токенизатор семейства BERT")

    limit = min(
        _MAX_LENGTH,
        int(getattr(encoder.config, "max_position_embeddings", _MAX_LENGTH)),
        int(tokenizer.model_max_length),
    )
    limit = limit // 8 * 8

    if limit < 64:
        raise ValueError("Слишком короткий контекст модели")

    return tokenizer, encoder, tuple(marker_ids), limit


def _allocate(left_size, right_size, budget, right_fraction=0.5):
    budget = max(0, min(budget, left_size + right_size))
    right = min(right_size, int(round(budget * right_fraction)))
    left = min(left_size, budget - right)
    right = min(right_size, budget - left)
    return left, right


def _tail(ids, size):
    return ids[-size:] if size else []


def _pack(parts, prefix, before_label, after_label,
          cls_id, sep_id, unk_id, marker_ids, limit):
    left, span, right, before, after = parts
    start_id, end_id = marker_ids

    if not span:
        span = [unk_id]

    span_limit = min(28, limit // 4)
    if len(span) > span_limit:
        first = (span_limit + 1) // 2
        span = span[:first] + span[-(span_limit - first):]

    before_label = before_label if before else []
    after_label = after_label if after else []

    fixed = (
        6 + len(prefix) + len(span)
        + len(before_label) + len(after_label)
    )
    room = limit - fixed
    if room < 0:
        raise ValueError("Недостаточно места для цены и маркеров")

    context_reserve = min(
        len(before) + len(after),
        int(room * 0.43),
    )
    local_room = min(
        len(left) + len(right),
        room - context_reserve,
    )
    left_n, right_n = _allocate(
        len(left), len(right), local_room, 0.52
    )
    before_n, after_n = _allocate(
        len(before),
        len(after),
        room - left_n - right_n,
        0.58,
    )

    tokens = [cls_id] + prefix + _tail(left, left_n)
    position_start = len(tokens)
    tokens.append(start_id)
    tokens.extend(span)
    position_end = len(tokens)
    tokens.append(end_id)
    tokens.extend(right[:right_n])
    tokens.append(sep_id)
    segment_start = len(tokens)

    tokens.extend(before_label)
    tokens.extend(_tail(before, before_n))
    tokens.append(sep_id)
    tokens.extend(after_label)
    tokens.extend(after[:after_n])
    tokens.append(sep_id)

    if (
        len(tokens) > limit
        or tokens.count(start_id) != 1
        or tokens.count(end_id) != 1
        or position_end <= position_start + 1
        or tokens[position_start] != start_id
        or tokens[position_end] != end_id
    ):
        raise RuntimeError("Нарушена разметка границ кандидата")

    return tokens, position_start, position_end, segment_start


def _encode(rows, tokenizer, marker_ids, limit):
    n = len(rows)
    ids = np.full(
        (n, limit), tokenizer.pad_token_id, dtype=np.int32
    )
    positions = np.empty((n, 2), dtype=np.int64)
    lengths = np.empty(n, dtype=np.int32)
    segments = np.empty(n, dtype=np.int32)

    def encode_literal(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prefixes = {
        key: encode_literal(value + ". Покупатель:")
        for key, value in _VERTICALS.items()
    }
    default_prefix = encode_literal("Покупатель:")
    before_label = encode_literal("До:")
    after_label = encode_literal("После:")
    forbidden = set(marker_ids)

    for begin in range(0, n, 512):
        block = rows[begin:begin + 512]
        texts = []
        for row in block:
            texts.extend((
                row.left,
                _clean(row.raw),
                row.right,
                row.before,
                row.after,
            ))

        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            verbose=False,
        )["input_ids"]

        for j, row in enumerate(block):
            parts = encoded[5 * j:5 * j + 5]
            parts = [
                [token for token in seq if token not in forbidden]
                for seq in parts
            ]
            tokens, p, q, segment = _pack(
                parts=parts,
                prefix=prefixes.get(row.vertical, default_prefix),
                before_label=before_label,
                after_label=after_label,
                cls_id=tokenizer.cls_token_id,
                sep_id=tokenizer.sep_token_id,
                unk_id=tokenizer.unk_token_id,
                marker_ids=marker_ids,
                limit=limit,
            )
            i = begin + j
            ids[i, :len(tokens)] = tokens
            positions[i] = (p, q)
            lengths[i] = len(tokens)
            segments[i] = segment

    return ids, positions, lengths, segments


class _Data:
    def __init__(
        self, encoded, numeric, tokenizer, vocab_size, device
    ):
        ids, positions, lengths, segments = encoded

        self.device = device
        self.lengths = lengths
        self.ids = torch.from_numpy(ids).to(device)
        self.pos = torch.from_numpy(positions).to(device)
        self.lens = torch.from_numpy(lengths).to(device)
        self.segments = torch.from_numpy(segments).to(device)
        self.numeric = torch.from_numpy(numeric).to(device)
        self.columns = torch.arange(ids.shape[1], device=device)
        self.mask_id = tokenizer.mask_token_id

        digit_lookup = np.zeros(vocab_size, dtype=np.bool_)
        for token, token_id in tokenizer.get_vocab().items():
            if token_id < vocab_size and _DIGIT_TOKEN.fullmatch(token):
                digit_lookup[token_id] = True
        self.digits = torch.from_numpy(digit_lookup).to(device)

    def batch(self, indices, training):
        width = (int(self.lengths[indices].max()) + 7) // 8 * 8
        ix = torch.as_tensor(
            indices, dtype=torch.long, device=self.device
        )
        ids = self.ids.index_select(0, ix)[:, :width].long()
        pos = self.pos.index_select(0, ix)
        lengths = self.lens.index_select(0, ix)
        segments = self.segments.index_select(0, ix)
        numeric = self.numeric.index_select(0, ix)
        columns = self.columns[:width].unsqueeze(0)
        attention = columns < lengths.unsqueeze(1)
        types = (columns >= segments.unsqueeze(1)) & attention

        if training and self.mask_id is not None:
            inside = (
                (columns > pos[:, 0:1])
                & (columns < pos[:, 1:2])
            )
            probability = torch.where(inside, 0.08, 0.16)
            mask = (
                self.digits[ids]
                & attention
                & (torch.rand(ids.shape, device=self.device) < probability)
            )
            ids = ids.masked_fill(mask, self.mask_id)

        return (
            ids,
            attention.long(),
            types.long(),
            pos,
            numeric,
            columns,
        )


class _Classifier(nn.Module):
    def __init__(self, encoder, feature_count):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.use_types = getattr(
            encoder.config, "type_vocab_size", 0
        ) >= 2

        self.cls_norm = nn.LayerNorm(hidden)
        self.marker_norm = nn.LayerNorm(hidden)
        self.span_norm = nn.LayerNorm(hidden)

        self.numeric = nn.Sequential(
            nn.Dropout(0.075),
            nn.Linear(feature_count, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(3 * hidden + 96, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(0.25)
        self.output = nn.Linear(192, 1)

        for module in (self.numeric, self.fusion, self.output):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def forward(
        self, ids, attention, types, pos, numeric, columns
    ):
        kwargs = dict(
            input_ids=ids,
            attention_mask=attention,
            return_dict=True,
        )
        if self.use_types:
            kwargs["token_type_ids"] = types

        hidden = self.encoder(**kwargs).last_hidden_state
        batch = torch.arange(hidden.size(0), device=hidden.device)

        cls = self.cls_norm(hidden[:, 0])
        left = hidden[batch, pos[:, 0]]
        right = hidden[batch, pos[:, 1]]
        markers = self.marker_norm((left + right) * 0.5)

        span_mask = (
            (columns > pos[:, 0:1])
            & (columns < pos[:, 1:2])
        )
        span_weights = span_mask.float()
        span_weights = span_weights / span_weights.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        span = torch.bmm(
            span_weights.to(hidden.dtype).unsqueeze(1),
            hidden,
        ).squeeze(1)
        span = self.span_norm(span)

        numeric = self.numeric(numeric)
        combined = torch.cat((cls, markers, span, numeric), dim=-1)
        representation = self.fusion(combined)

        if self.training:
            logits = torch.stack([
                self.output(self.dropout(representation))
                for _ in range(4)
            ]).mean(dim=0)
        else:
            logits = self.output(representation)

        return logits.squeeze(-1).float()


def _vertical_weights(rows, groups, labels):
    positives = Counter()
    counts = Counter()

    for group in groups:
        vertical = rows[group[0]].vertical
        counts[vertical] += 1
        positives[vertical] += int(labels[group].max() > 0)

    reference = (
        sum(positives.values()) + 32 * len(counts)
    ) / max(1, len(counts))

    weights = {
        vertical: float(np.clip(
            (reference / (positives[vertical] + 32)) ** 0.40,
            0.65,
            2.0,
        ))
        for vertical in counts
    }
    result = np.asarray(
        [weights[row.vertical] for row in rows],
        dtype=np.float32,
    )
    return result / result.mean()


def _training_batches(groups, lengths, rng, batch_size):
    units = []
    for group in groups:
        if len(group) <= batch_size:
            units.append(group)
        else:
            for start in range(0, len(group), batch_size):
                units.append(group[start:start + batch_size])

    rng.shuffle(units)
    batches = []

    for start in range(0, len(units), 384):
        block = units[start:start + 384]
        block.sort(
            key=lambda g: max(int(lengths[i]) for i in g)
        )

        current = []
        size = 0
        for group in block:
            if current and size + len(group) > batch_size:
                batches.append(current)
                current = []
                size = 0
            current.append(group)
            size += len(group)

        if current:
            batches.append(current)

    rng.shuffle(batches)
    return batches


def _pad_matrix(rows, padding):
    width = max(map(len, rows))
    result = np.full(
        (len(rows), width), padding, dtype=np.int64
    )
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return result


def _group_metadata(groups, rows, labels, device):
    """Объединяет одинаковые подстроки и добавляет вариант NONE."""
    flat = []
    repeated = []
    options = []
    correct = []
    first = []

    for group in groups:
        first.append(len(flat))
        by_raw = defaultdict(list)

        for i in group:
            by_raw[rows[i].raw].append(len(flat))
            flat.append(i)

        choices = [0]
        target = 0
        for positions in by_raw.values():
            repeated.append(positions)
            choices.append(len(repeated))
            if any(labels[flat[j]] > 0.5 for j in positions):
                target = len(choices) - 1

        options.append(choices)
        correct.append(target)

    def tensor(x):
        return torch.as_tensor(
            x, dtype=torch.long, device=device
        )

    duplicate_indices = tensor(_pad_matrix(repeated, len(flat)))
    choice_indices = tensor(_pad_matrix(options, len(repeated) + 1))

    return (
        flat,
        duplicate_indices,
        choice_indices,
        tensor(correct),
        tensor(first),
    )


def _loss(logits, labels, weights, duplicates, choices, correct, first):
    individual = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    )
    individual = (
        (individual * weights).sum()
        / weights.sum().clamp_min(1e-6)
    )

    invalid = logits.new_full((1,), -1e4)
    padded = torch.cat((logits, invalid))
    distinct_logits = padded[duplicates].amax(dim=1)

    all_logits = torch.cat((
        logits.new_zeros(1),
        distinct_logits,
        invalid,
    ))
    chat_logits = all_logits[choices]
    ranking = F.cross_entropy(
        chat_logits, correct, reduction="none"
    )
    chat_weights = weights[first]
    ranking = (
        (ranking * chat_weights).sum()
        / chat_weights.sum().clamp_min(1e-6)
    )

    return 0.72 * individual + 0.28 * ranking


def _optimizer(model, cuda):
    groups = defaultdict(list)

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        decay = 0.0 if (
            parameter.ndim == 1 or name.endswith(".bias")
        ) else 0.01

        if name.startswith("encoder.embeddings."):
            peak = 3.5e-5
        elif name.startswith("encoder.encoder.layer.0."):
            peak = 4.0e-5
        else:
            peak = _MAX_LR

        groups[(peak, decay)].append(parameter)

    parameters = [
        {
            "params": params,
            "lr": peak,
            "peak_lr": peak,
            "weight_decay": decay,
        }
        for (peak, decay), params in groups.items()
    ]

    kwargs = dict(
        betas=(0.9, 0.999),
        eps=1e-8,
        lr=_MAX_LR,
    )
    if cuda:
        kwargs["fused"] = True
    else:
        kwargs["foreach"] = False

    return torch.optim.AdamW(parameters, **kwargs)


def _lr_factor(step, total_steps):
    warmup = max(1, int(round(0.08 * total_steps)))
    if step < warmup:
        return (step + 1) / warmup

    progress = (step - warmup) / max(
        1, total_steps - warmup - 1
    )
    progress = min(1.0, max(0.0, progress))
    return 0.06 + 0.94 * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def _update_ema(average, model, updates):
    decay = min(0.96, updates / (updates + 5.0))
    for target, source in zip(
        average.parameters(), model.parameters()
    ):
        target.lerp_(source.detach(), 1.0 - decay)


@torch.inference_mode()
def _predict(model, data, n_train, n_target, batch_size, cuda):
    result = np.empty(n_target, dtype=np.float32)
    if not n_target:
        return result

    model.eval()
    order = np.argsort(
        data.lengths[n_train:n_train + n_target],
        kind="stable",
    )
    probabilities = []

    with torch.cuda.amp.autocast(
        enabled=cuda, dtype=torch.float16
    ):
        for start in range(0, n_target, batch_size):
            local = order[start:start + batch_size]
            indices = (local + n_train).tolist()
            inputs = data.batch(indices, training=False)
            logits = model(*inputs)
            probabilities.append(logits.sigmoid())

    result[order] = torch.cat(probabilities).cpu().numpy()

    if not np.isfinite(result).all():
        raise FloatingPointError("Получены некорректные вероятности")

    return result


def _fit(a, b, y, path, seed, epochs, batch_size):
    started = time.perf_counter()
    a = list(a)
    b = list(b)
    labels = np.asarray(y, dtype=np.float32)

    if not a or labels.shape != (len(a),):
        raise ValueError(
            "Нужна одна бинарная метка на каждого кандидата обучения"
        )
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("Допустимы только метки 0 и 1")
    if epochs < 1:
        raise ValueError("epochs должно быть положительным")
    if not 1 <= batch_size <= _BATCH:
        raise ValueError("Размер пакета должен быть от 1 до 32")

    seed = int(seed)
    epochs = int(epochs)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if cuda else "cpu")

    if cuda:
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    train, groups = _prepare(a)
    target, _ = _prepare(b)
    numeric = _numeric_features(train, target)
    vertical_weights = _vertical_weights(train, groups, labels)

    tokenizer, encoder, markers, limit = _load_encoder(path)
    encoded = _encode(
        train + target, tokenizer, markers, limit
    )

    data = _Data(
        encoded,
        numeric,
        tokenizer,
        encoder.get_input_embeddings().num_embeddings,
        device,
    )

    model = _Classifier(
        encoder, numeric.shape[1]
    ).to(device)
    average = copy.deepcopy(model).eval()
    average.requires_grad_(False)

    optimizer = _optimizer(model, cuda)
    scaler = torch.cuda.amp.GradScaler(
        enabled=cuda,
        init_scale=4096.0,
        growth_interval=500,
    )

    labels_gpu = torch.from_numpy(labels).to(device)
    weights_gpu = torch.from_numpy(vertical_weights).to(device)

    plans = [
        _training_batches(
            groups,
            data.lengths,
            rng,
            batch_size,
        )
        for _ in range(epochs)
    ]
    total_steps = sum(map(len, plans))
    predictions = np.empty(
        (epochs, len(target)), dtype=np.float32
    )

    setup_time = time.perf_counter() - started
    print(
        f"RuBERT-tiny2 | {device} | "
        f"обучение {len(train)} | прогноз {len(target)} | "
        f"признаков {numeric.shape[1]} | "
        f"средняя длина {data.lengths.mean():.1f} | "
        f"максимум {limit} | подготовка {setup_time:.1f} с",
        flush=True,
    )

    step = 0
    ema_updates = 0

    for epoch, batches in enumerate(plans):
        epoch_start = time.perf_counter()
        model.train()
        total_loss = torch.zeros(
            (), device=device, dtype=torch.float32
        )
        seen = 0

        for batch_index, batch_groups in enumerate(batches):
            (
                indices,
                duplicates,
                choices,
                correct,
                first,
            ) = _group_metadata(
                batch_groups, train, labels, device
            )

            ix = torch.as_tensor(
                indices, dtype=torch.long, device=device
            )
            targets = labels_gpu.index_select(0, ix)
            weights = weights_gpu.index_select(0, ix)
            inputs = data.batch(indices, training=True)

            factor = _lr_factor(step, total_steps)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = (
                    parameter_group["peak_lr"] * factor
                )

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                enabled=cuda, dtype=torch.float16
            ):
                logits = model(*inputs)

            loss = _loss(
                logits,
                targets,
                weights,
                duplicates,
                choices,
                correct,
                first,
            )

            total_loss += loss.detach() * len(indices)
            seen += len(indices)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()

            step += 1

            if (
                step % 4 == 0
                or batch_index + 1 == len(batches)
            ):
                _update_ema(average, model, ema_updates)
                ema_updates += 1

        optimizer.zero_grad(set_to_none=True)
        mean_loss = total_loss.item() / max(1, seen)

        if not math.isfinite(mean_loss):
            raise FloatingPointError(
                f"Некорректная функция потерь на эпохе {epoch + 1}"
            )

        train_time = time.perf_counter() - epoch_start

        predictions[epoch] = _predict(
            average,
            data,
            len(train),
            len(target),
            batch_size,
            cuda,
        )

        elapsed = time.perf_counter() - epoch_start
        memory = ""
        if cuda:
            peak = torch.cuda.max_memory_allocated(device) / 2**30
            memory = f" | пик GPU {peak:.2f} ГБ"

        print(
            f"Эпоха {epoch + 1}/{epochs} | "
            f"loss {mean_loss:.5f} | "
            f"обучение {train_time:.1f} с | "
            f"прогноз {elapsed - train_time:.1f} с"
            f"{memory}",
            flush=True,
        )

    return predictions


def fit(a, b, y, path, seed=42, epochs=4):
    """Обучает независимую модель на полных записях examples.

    Возвращает вероятности float32 размерности (epochs, len(b)).
    Порядок кандидатов совпадает с исходным порядком b.
    Преобразования числовых признаков обучаются исключительно на a.
    """
    return _fit(a, b, y, path, seed, epochs, _BATCH)


def fit_predict(
    train_texts,
    labels,
    texts,
    path,
    seed=42,
    epochs=4,
    batch=32,
):
    """Совместимость с прежним вызовом из pipeline.py.

    При передаче строк недоступны исходные структурные признаки
    и группировка кандидатов по диалогам. Для полноценной модели
    используйте fit(a, b, y, path, seed, epochs).
    """
    return _fit(
        train_texts,
        texts,
        labels,
        path,
        seed,
        epochs,
        min(_BATCH, int(batch)),
    )
