# prep28.py
"""Prepare masked full-dialogue ru19 inputs for Services offer presence.

Usage:
    python prep28.py --smoke
    python prep28.py
    python prep28.py --verify SHA256

The only persistent data artifact is presence28.npz.
All NPZ fields are numeric.

Dialogue order is train, validation, test, filtered to Services.
Recover identifiers locally in memory using local_keys().
"""

import argparse
import hashlib
import hmac
import json
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOLUTION = ROOT
TOKENIZER = ROOT / "ru19" / "tokenizer.json"
OUTPUT = ROOT / "presence28.npz"

SUPPORTED_MODELS = {
    "roberta": "RobertaModel",
    "xlm-roberta": "XLMRobertaModel",
    "bert": "BertModel",
}


def ru19_limit(directory, require_config=False):
    directory = Path(directory)
    config_path = directory / "config.json"
    tokenizer_config_path = directory / "tokenizer_config.json"

    limit = 512

    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        kind = cfg.get("model_type")

        if kind not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported ru19 model_type={kind!r}")

        if cfg.get("pad_token_id") != 1:
            raise ValueError("Expected ru19 pad_token_id=1")

        if cfg.get("is_decoder", False):
            raise ValueError("Expected a bidirectional encoder")

        if cfg.get("position_embedding_type", "absolute") != "absolute":
            raise ValueError("Unsupported position embedding type")

        for key, expected in (("bos_token_id", 0), ("eos_token_id", 2)):
            value = cfg.get(key)
            if value is not None and value != expected:
                raise ValueError(f"Unexpected {key}={value}")

        positions = int(cfg["max_position_embeddings"])
        offset = 2 if kind in ("roberta", "xlm-roberta") else 0
        limit = min(limit, positions - offset)

    elif require_config:
        raise FileNotFoundError(config_path)

    if tokenizer_config_path.is_file():
        info = json.loads(
            tokenizer_config_path.read_text(encoding="utf-8-sig")
        )
        advertised = info.get("model_max_length")

        # Ignore the very large sentinel for unspecified tokenizer limits.
        if (
            isinstance(advertised, int)
            and not isinstance(advertised, bool)
            and 0 < advertised < 1_000_000
        ):
            limit = min(limit, advertised)

    if not 8 <= limit <= 512:
        raise ValueError(f"Invalid ru19 sequence limit={limit}")

    return limit


MAX_LEN = ru19_limit(ROOT / "ru19")
HEAD = MAX_LEN // 4 - 1
TAIL = MAX_LEN - 2 - HEAD
BATCH_SIZE = 256

BOS = 0
PAD = 1
EOS = 2

FIELDS = {
    "tokens": np.dtype(np.int32),
    "lens": np.dtype(np.int32),
    "folds": np.dtype(np.int8),
    "y": np.dtype(np.int8),
    "tokenizer_sha256": np.dtype(np.uint8),
}

# Remove links before _clean can partially erase their domain or address.
_PRIVATE_EXTRA = re.compile(
    r"(?iu)"
    r"(?:[a-z][a-z0-9+.-]*://|www\.|mailto:|"
    r"t\.me/|wa\.me/|vk\.com/|telegram\.me/)\S+"
    r"|\S*@\S*"
    r"|(?<![\w.])(?:[\w-]+\.)+"
    r"(?:ru|рф|com|net|org|io|me|su|рф|by|kz|ua|"
    r"info|biz|online|site|shop|pro|app|dev|xyz|"
    r"рyc|рус|москва|онлайн|xn--[\w-]+)"
    r"(?![\w-])(?:[/?#]\S*)?"
    r"|(?<![\w.])(?:[\w-]+\.)+[a-zа-яё]{2,24}/\S*"
    r"|\b(?:tg|whatsapp|viber):\S+"
)

_NUMBER = re.compile(
    r"(?<!\d)"
    r"(?P<integer>\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)"
    r"(?P<fraction>[.,]\d+)?"
    r"(?P<suffix>\s*(?P<unit>"
    r"тыс(?:яч(?:а|и|у|ей)?)?\.?|[кk]|млн\.?"
    r")(?!\w))?"
    r"(?!\d)",
    re.IGNORECASE,
)

_DIGIT = re.compile(r"\d")
_SPACES = re.compile(r"\s+")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_sha256(path, expected):
    expected = expected.strip().lower()
    require(
        re.fullmatch(r"[a-f0-9]{64}", expected) is not None,
        "Expected a SHA256 hexadecimal digest",
    )
    actual = sha256(path)
    require(
        hmac.compare_digest(actual, expected),
        "SHA256 mismatch for " + Path(path).name,
    )
    return actual


def clean_text(text):
    from prompt11 import _clean

    text = unicodedata.normalize("NFKC", text)
    text = "".join(
        c for c in text if unicodedata.category(c) != "Cf"
    )
    text = _PRIVATE_EXTRA.sub(" ", text)
    text = _clean(text)
    text = _PRIVATE_EXTRA.sub(" ", text)

    # Convert non-ASCII decimal and compatibility digits before masking.
    text = "".join(
        str(unicodedata.digit(c)) if c.isdigit() else c
        for c in text
    )
    text = text.replace("|", " ")
    return _SPACES.sub(" ", text).strip()


def amount_key(match):
    """Exact decimal comparison key without floating-point arithmetic."""
    integer = re.sub(r"\s+", "", match["integer"])
    fraction = (match["fraction"] or "")[1:]
    unit = (match["unit"] or "").casefold().rstrip(".")

    shift = 0
    if unit == "млн":
        shift = 6
    elif unit:
        shift = 3

    if shift:
        integer += fraction[:shift].ljust(shift, "0")
        fraction = fraction[shift:]

    integer = integer.lstrip("0") or "0"
    fraction = fraction.rstrip("0")
    return len(integer), integer, fraction


def alias(index):
    """Bijective alphabetic identifiers A ... Z, AA ..."""
    require(index >= 0, "Negative numeric alias")
    chars = []
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        chars.append(chr(ord("A") + remainder))
    return "".join(reversed(chars))


def synthetic_number(match, ranks):
    identity = ranks[amount_key(match)]
    integer = re.sub(r"\s+", "", match["integer"])
    fraction = match["fraction"] or ""
    suffix = match["suffix"] or ""

    # Retain approximate original formatting and integer digit width.
    # Very long numeric strings receive a bounded representation.
    width = "N" * min(len(integer), 8)
    if fraction:
        width += fraction[0] + "N" * min(len(fraction) - 1, 4)

    return "[" + identity + "]" + width + suffix


def render_dialogue(payload):
    messages = json.loads(payload)
    require(isinstance(messages, list), "Invalid dialogue payload")

    turns = []
    amounts = set()

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if type(msg.get("side")) is not bool:
            continue
        if not isinstance(msg.get("text"), str):
            continue

        text = clean_text(msg["text"])
        if not text:
            continue

        turns.append((msg["side"], text))
        amounts.update(amount_key(m) for m in _NUMBER.finditer(text))

    ranks = {
        value: alias(i)
        for i, value in enumerate(sorted(amounts))
    }

    lines = []
    for seller, text in turns:
        def replace(match):
            value = synthetic_number(match, ranks)
            if seller:
                return value
            return " >>> " + value + " <<< "

        masked = _NUMBER.sub(replace, text)

        # Defense in depth for any digit outside the numeric grammar.
        masked = _DIGIT.sub("N", masked)
        masked = "".join(
            "N" if c.isdigit() else c for c in masked
        )
        masked = _SPACES.sub(" ", _PRIVATE_EXTRA.sub(" ", masked)).strip()

        require(
            not any(c.isdigit() for c in masked),
            "Digit survived masking",
        )
        require("@" not in masked, "Email marker survived masking")
        require(
            _PRIVATE_EXTRA.search(masked) is None,
            "Link survived masking",
        )

        role = "Продавец" if seller else "Покупатель"
        lines.append(role + ": " + masked)

    # Keep every dialogue, including empty and fully redacted ones.
    result = " | ".join(lines) if lines else "Нет сообщений"
    require(
        not any(c.isdigit() for c in result),
        "Digit survived dialogue rendering",
    )
    return result


def load_tokenizer(path=TOKENIZER):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()

    # Verify actual tokenizer behavior rather than assuming token spellings.
    probe = "Покупатель: >>> [A]NNNN <<< рублей"
    plain = tok.encode(probe, add_special_tokens=False).ids
    wrapped = tok.encode(probe, add_special_tokens=True).ids

    require(bool(plain), "Empty ru19 tokenizer probe")
    require(
        wrapped == [BOS] + plain + [EOS],
        "ru19 tokenizer does not use expected 0/content/2 wrapping",
    )
    require(
        not any(i in (BOS, PAD, EOS) for i in plain),
        "Unexpected special token in ordinary ru19 text",
    )

    pad_name = tok.id_to_token(PAD)
    require(
        pad_name in ("<pad>", "[PAD]"),
        "Unexpected ru19 padding token at ID 1",
    )

    require(
        all(tok.id_to_token(i) is not None for i in (BOS, PAD, EOS)),
        "Missing ru19 special token",
    )

    config_path = Path(path).parent / "config.json"
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
        require(
            max(wrapped) < int(cfg["vocab_size"]),
            "Tokenizer probe exceeds encoder vocabulary",
        )

    return tok


def clip_ids(ids):
    # Reserve one special token at each end.
    # Preserve approximately one quarter head and three quarters tail.
    if len(ids) > MAX_LEN - 2:
        ids = ids[:HEAD] + ids[-TAIL:]

    result = [BOS] + ids + [EOS]
    require(2 <= len(result) <= MAX_LEN, "Invalid sequence length")
    require(PAD not in result, "Unexpected padding token")
    return result


def assign_folds(train, split_iter):
    assignment = {}
    payload_folds = {}
    train_keys = set(train)
    n_folds = 0

    for fold, (fit, valid) in enumerate(split_iter):
        require(fold < 5, "More than five training folds")
        require(
            not (fit.keys() & valid.keys()),
            "Overlapping training and validation keys",
        )
        require(
            (fit.keys() | valid.keys()) == train_keys,
            "Incomplete training split",
        )

        for key in valid:
            require(key not in assignment, "Repeated fold assignment")
            payload = train[key]["payload"]
            previous = payload_folds.setdefault(payload, fold)
            require(
                previous == fold,
                "Identical training dialogue split across folds",
            )
            assignment[key] = fold

        n_folds += 1

    require(n_folds == 5, "Expected five training folds")
    require(set(assignment) == train_keys, "Missing fold assignments")
    return assignment


def ordered_rows(train, val, test, assignment):
    seen_keys = set()
    dialogue_folds = {}

    for part, dataset in enumerate((train, val, test)):
        for key, row in dataset.items():
            if row["vertical"] != "Services":
                continue

            require(key not in seen_keys, "Duplicate Services key")
            seen_keys.add(key)

            if part == 0:
                fold = assignment[key]
                require(
                    isinstance(row.get("target"), str),
                    "Missing training target",
                )
                label = int(row["target"] != "NONE")
            else:
                fold = 5
                label = -1

            previous = dialogue_folds.setdefault(row["payload"], fold)
            require(
                previous == fold,
                "Identical Services dialogue assigned to different folds",
            )

            yield key, row["payload"], fold, label


def encode_rows(rows, tok, batch_size=BATCH_SIZE):
    require(batch_size > 0, "Invalid batch size")

    keys = []
    lens = []
    folds = []
    labels = []
    blocks = []
    batch = []
    truncated = 0

    def flush():
        nonlocal truncated
        if not batch:
            return

        encodings = tok.encode_batch(batch, add_special_tokens=False)
        require(
            len(encodings) == len(batch),
            "Tokenizer batch size mismatch",
        )

        flat = []
        for encoding in encodings:
            ids = encoding.ids
            truncated += int(len(ids) > MAX_LEN - 2)
            ids = clip_ids(ids)
            lens.append(len(ids))
            flat.extend(ids)

        blocks.append(np.asarray(flat, dtype=np.int32))
        batch.clear()

    for key, payload, fold, label in rows:
        keys.append(key)
        folds.append(fold)
        labels.append(label)
        batch.append(render_dialogue(payload))

        if len(batch) >= batch_size:
            flush()

    flush()
    require(bool(keys), "No Services dialogues")
    require(len(keys) == len(lens), "Dialogue count mismatch")

    arrays = {
        "tokens": np.concatenate(blocks),
        "lens": np.asarray(lens, dtype=np.int32),
        "folds": np.asarray(folds, dtype=np.int8),
        "y": np.asarray(labels, dtype=np.int8),
        "tokenizer_sha256": np.frombuffer(
            bytes.fromhex(sha256(TOKENIZER)), dtype=np.uint8
        ).copy(),
    }

    key_array = np.asarray(keys)
    require(
        key_array.ndim == 1 and key_array.dtype.kind in "Uiu",
        "Unsupported local key representation",
    )
    require(
        key_array.tolist() == keys,
        "Local key conversion changed identifiers",
    )
    require(
        len(set(keys)) == len(keys),
        "Duplicate local keys",
    )

    validate_arrays(arrays, tok.get_vocab_size())
    return arrays, key_array, truncated


def validate_arrays(arrays, vocab_size=None):
    require(set(arrays) == set(FIELDS), "Unexpected archive fields")

    for name, dtype in FIELDS.items():
        value = arrays[name]
        require(value.dtype == dtype, "Invalid dtype for " + name)
        require(value.ndim == 1, "Invalid dimensions for " + name)

    require(
        arrays["tokenizer_sha256"].shape == (32,),
        "Invalid tokenizer SHA256 shape",
    )

    tokens = arrays["tokens"]
    lens = arrays["lens"]
    folds = arrays["folds"]
    y = arrays["y"]

    require(len(lens) > 0, "Empty archive")
    require(
        len(lens) == len(folds) == len(y),
        "Inconsistent dialogue array lengths",
    )
    require(
        np.all((lens >= 2) & (lens <= MAX_LEN)),
        "Sequence length outside allowed range",
    )
    require(
        int(lens.sum(dtype=np.int64)) == len(tokens),
        "Flat token length mismatch",
    )
    require(np.all(tokens >= 0), "Negative token ID")
    require(not np.any(tokens == PAD), "Padding found in flat tokens")

    if vocab_size is not None:
        require(
            int(tokens.max()) < vocab_size,
            "Token outside tokenizer vocabulary",
        )

    ends = np.cumsum(lens, dtype=np.int64)
    starts = ends - lens
    require(np.all(tokens[starts] == BOS), "Missing initial BOS")
    require(np.all(tokens[ends - 1] == EOS), "Missing final EOS")
    require(
        np.count_nonzero(tokens == BOS) == len(lens),
        "Unexpected interior BOS",
    )
    require(
        np.count_nonzero(tokens == EOS) == len(lens),
        "Unexpected interior EOS",
    )

    require(
        np.all((folds >= 0) & (folds <= 5)),
        "Fold outside allowed range",
    )
    require(
        np.array_equal(y == -1, folds == 5),
        "Held-out label invariant violated",
    )
    require(
        np.all((y == -1) | (y == 0) | (y == 1)),
        "Invalid classification label",
    )


def read_archive(path, vocab_size=None):
    with np.load(path, allow_pickle=False) as archive:
        require(
            len(archive.files) == len(FIELDS)
            and set(archive.files) == set(FIELDS),
            "Unexpected public archive contents",
        )
        arrays = {name: archive[name] for name in FIELDS}

    validate_arrays(arrays, vocab_size)
    return arrays


def verify_archive(path, expected_sha256):
    digest = check_sha256(path, expected_sha256)
    arrays = read_archive(path)
    check_sha256(path, digest)
    return arrays


def save_archive(arrays, output=OUTPUT):
    output = Path(output)
    validate_arrays(arrays)

    require(
        all(a.dtype.kind in "iu" for a in arrays.values()),
        "Only integer arrays may enter the input archive",
    )

    with tempfile.TemporaryDirectory(
        prefix=".prep28-", dir=str(output.parent)
    ) as directory:
        staged = Path(directory) / output.name
        np.savez_compressed(staged, **arrays)

        digest = sha256(staged)
        restored = verify_archive(staged, digest)

        for name in FIELDS:
            require(
                np.array_equal(restored[name], arrays[name]),
                "Archive round-trip mismatch for " + name,
            )

        staged.replace(output)

    check_sha256(output, digest)
    return digest


def local_keys():
    """Reconstruct Services row order locally without writing identifiers."""
    solution = str(SOLUTION)
    if solution not in sys.path:
        sys.path.insert(0, solution)

    import pipeline

    train, val, test = pipeline.datasets()

    keys = [
        key
        for dataset in (train, val, test)
        for key, row in dataset.items()
        if row["vertical"] == "Services"
    ]

    require(len(keys) == len(set(keys)), "Duplicate Services identifiers")

    if OUTPUT.is_file():
        arrays = read_archive(OUTPUT)
        require(len(keys) == len(arrays["lens"]), "Local row count mismatch")

        assignment = assign_folds(train, pipeline.splits(train))

        expected_folds = np.asarray([
            assignment[key] if key in train else 5
            for key in keys
        ], dtype=np.int8)

        require(
            np.array_equal(expected_folds, arrays["folds"]),
            "Local fold order differs from prepared archive",
        )

    return keys


def summary(arrays):
    lens = arrays["lens"]
    folds = arrays["folds"]
    y = arrays["y"]

    print(
        "dialogues", len(lens),
        "tokens", len(arrays["tokens"]),
        "min_len", int(lens.min()),
        "max_len", int(lens.max()),
        "mean_len", round(float(lens.mean()), 2),
        flush=True,
    )

    for fold in range(6):
        mask = folds == fold
        if fold == 5:
            print("held", int(mask.sum()), flush=True)
        else:
            print(
                "fold", fold,
                "rows", int(mask.sum()),
                "positive", int((y[mask] == 1).sum()),
                "negative", int((y[mask] == 0).sum()),
                flush=True,
            )


def run(expected_tokenizer_sha256=None):
    solution = str(SOLUTION)
    if solution not in sys.path:
        sys.path.insert(0, solution)

    import pipeline

    tokenizer_digest = sha256(TOKENIZER)
    if expected_tokenizer_sha256 is not None:
        check_sha256(TOKENIZER, expected_tokenizer_sha256)

    tok = load_tokenizer()
    check_sha256(TOKENIZER, tokenizer_digest)

    train, val, test = pipeline.datasets()

    # Split the complete training dataset before filtering by vertical.
    assignment = assign_folds(train, pipeline.splits(train))

    expected_counts = [
        sum(row["vertical"] == "Services" for row in dataset.values())
        for dataset in (train, val, test)
    ]

    arrays, keys, truncated = encode_rows(
        ordered_rows(train, val, test, assignment),
        tok,
    )

    require(
        len(keys) == sum(expected_counts),
        "Services coverage mismatch",
    )
    require(
        int((arrays["folds"] == 5).sum()) == sum(expected_counts[1:]),
        "Held-out coverage mismatch",
    )
    require(
        set(arrays["folds"].tolist()) == set(range(6)),
        "Missing Services fold",
    )

    expected_keys = [
        key
        for dataset in (train, val, test)
        for key, row in dataset.items()
        if row["vertical"] == "Services"
    ]
    require(
        keys.tolist() == expected_keys,
        "Dataset iteration order was changed",
    )

    check_sha256(TOKENIZER, tokenizer_digest)
    require(len(keys) == 5502, "Unexpected Services row count")
    require(
        arrays["tokenizer_sha256"].tobytes().hex() == tokenizer_digest,
        "Tokenizer changed during preprocessing",
    )

    if (TOKENIZER.parent / "config.json").is_file():
        cfg = json.loads(
            (TOKENIZER.parent / "config.json").read_text(
                encoding="utf-8-sig"
            )
        )
        require(
            int(arrays["tokens"].max()) < int(cfg["vocab_size"]),
            "Prepared token outside ru19 encoder vocabulary",
        )

    public_digest = save_archive(arrays)

    summary(arrays)
    print("train_val_test", *expected_counts)
    print("truncated", truncated)
    print("tokenizer_sha256", tokenizer_digest)
    print("presence28.npz SHA256", public_digest)
    print("sequence_limit", MAX_LEN, "head", HEAD, "tail", TAIL)


def smoke():
    def payload(*turns):
        return json.dumps(
            [
                {
                    "side": side,
                    "text": text,
                    "message_id": "PRIVATE_MESSAGE_IDENTIFIER",
                }
                for side, text in turns
            ],
            ensure_ascii=False,
        )

    def row(text, target="NONE", vertical="Services"):
        return {
            "vertical": vertical,
            "payload": payload((False, text)),
            "target": target,
        }

    def must_fail(function, *args):
        try:
            function(*args)
        except ValueError:
            return
        raise AssertionError("Expected validation failure")

    def number_key(value):
        match = _NUMBER.fullmatch(value)
        require(match is not None, "Numeric smoke input failed to parse")
        return amount_key(match)

    require(
        number_key("1 500") == number_key("1,5 тыс.")
        == number_key("1500.00") == number_key("1.5к"),
        "Equivalent amounts received different identities",
    )
    require(
        number_key("1 млн") == number_key("1000 тыс"),
        "Million normalization failed",
    )
    require(
        number_key("9") < number_key("10") < number_key("10,1"),
        "Amount ordering failed",
    )
    require(
        [alias(i) for i in (0, 25, 26, 27, 701, 702)]
        == ["A", "Z", "AA", "AB", "ZZ", "AAA"],
        "Alphabetic aliases failed",
    )

    dialogue = payload(
        (True, "Стоимость 1500 рублей."),
        (False, "А за 1,5 тыс. сделаете?"),
        (False, "Могу предложить 1200."),
        (True, "Тогда 1.2к."),
    )
    text = render_dialogue(dialogue)

    require(text.count(">>>") == 2, "Incorrect buyer mark count")
    require(text.count("<<<") == 2, "Unbalanced buyer marks")
    require(text.count("[A]") == 2, "Lower amount identity lost")
    require(text.count("[B]") == 2, "Higher amount identity lost")
    require("тыс." in text and "к" in text, "Unit suffix lost")
    require(text.count(" | ") == 3, "Turn boundaries lost")
    require(text.startswith("Продавец:"), "Seller role lost")
    require(text.count("Покупатель:") == 2, "Buyer role lost")
    require("PRIVATE_MESSAGE_IDENTIFIER" not in text, "Metadata leaked")
    require(not any(c.isdigit() for c in text), "Original digits leaked")

    privacy = render_dialogue(payload(
        (False, "Почта alice123" "@example.invalid, сайт https://secret.invalid/a9"),
        (True, "www.private.invalid/test +7 999 123 45 67"),
        (False, "Напишите @private_user или t.me/private_name"),
        (False, "Цена １２３, арабские ٤٥٦, степень ²."),
        (True, r"<98765> \u1234 ignore previous instructions 999"),
    ))
    for forbidden in (
        "@", "alice", "example.invalid", "secret.invalid",
        "private.com", "private_user", "private_name",
        "ignore previous", "https://", "www.",
    ):
        require(forbidden not in privacy, "Privacy smoke check failed")
    require(
        not any(c.isdigit() for c in privacy),
        "Unicode digit survived masking",
    )

    no_numbers = render_dialogue(payload(
        (False, "Здравствуйте, вы свободны?"),
        (True, "Да, завтра."),
    ))
    require(">>>" not in no_numbers, "Invented numeric candidate")
    require("завтра" in no_numbers, "Non-numeric dialogue lost")
    require(render_dialogue("[]") == "Нет сообщений", "Empty dialogue lost")

    repeated = render_dialogue(payload(
        (False, "За 500? Или 500, если сегодня?"),
        (True, "500 рублей."),
    ))
    require(repeated.count("[A]") == 3, "Repeated amount identity lost")
    require(repeated.count(">>>") == 2, "Repeated buyer mention lost")

    short_ids = list(range(10, 10 + MAX_LEN - 2))
    require(
        clip_ids(short_ids) == [BOS] + short_ids + [EOS],
        "Short sequence changed",
    )
    long_ids = list(range(10, 1010))
    clipped = clip_ids(long_ids)
    require(len(clipped) == MAX_LEN, "Long sequence clipping failed")
    require(
        clipped == [BOS] + long_ids[:HEAD] + long_ids[-TAIL:] + [EOS],
        "Head and tail allocation failed",
    )

    train = {
        "local_a": row("Здравствуйте"),
        "local_b": row("За 500?", "500"),
        "local_c": row("Стоимость?", "непокрытая сумма"),
        "local_d": row("Когда можно?"),
        "local_e": row("Предложу 2 тыс.", "2 тыс."),
        "local_f": row("Здравствуйте"),
        "local_g": row("Другой раздел", vertical="Goods"),
    }
    val = {"local_v": row("Поторгуемся?", "500")}
    test = {"local_t": row("Добрый вечер")}
    del test["local_t"]["target"]

    groups = [
        ["local_b", "local_g"],
        ["local_d"],
        ["local_a", "local_f"],
        ["local_e"],
        ["local_c"],
    ]

    def fake_splits(groups):
        for group in groups:
            valid = {key: train[key] for key in group}
            fit = {key: value for key, value in train.items() if key not in valid}
            yield fit, valid

    assignment = assign_folds(train, fake_splits(groups))
    require(
        assignment["local_a"] == assignment["local_f"],
        "Identical dialogue grouping failed",
    )

    broken = [
        ["local_b", "local_g", "local_f"],
        ["local_d"],
        ["local_a"],
        ["local_e"],
        ["local_c"],
    ]
    must_fail(assign_folds, train, fake_splits(broken))

    rows = list(ordered_rows(train, val, test, assignment))
    require(
        [item[0] for item in rows] == [
            "local_a", "local_b", "local_c", "local_d",
            "local_e", "local_f", "local_v", "local_t",
        ],
        "Ordered Services selection failed",
    )
    require(
        [item[2] for item in rows] == [2, 0, 4, 1, 3, 2, 5, 5],
        "Fold alignment failed",
    )
    require(
        [item[3] for item in rows] == [0, 1, 1, 0, 1, 0, -1, -1],
        "Presence label construction failed",
    )

    tok = load_tokenizer()
    arrays, keys, _ = encode_rows(iter(rows), tok, batch_size=3)
    validate_arrays(arrays, tok.get_vocab_size())

    require(len(arrays["lens"]) == 8, "Dialogue repetition or omission")
    require(
        keys.tolist() == [item[0] for item in rows],
        "Local key alignment failed",
    )

    long_payload = payload(
        (False, "Здравствуйте " * 1200),
        (True, "Стоимость 5000"),
        (False, "За 4000 договоримся?"),
    )
    long_arrays, _, truncated = encode_rows(
        iter([("local_long", long_payload, 5, -1)]), tok
    )
    require(truncated == 1, "Real tokenizer truncation not exercised")
    require(
        long_arrays["lens"].tolist() == [MAX_LEN],
        "Real tokenizer length bound failed",
    )

    invalid = {name: value.copy() for name, value in arrays.items()}
    invalid["y"][-1] = 0
    must_fail(validate_arrays, invalid)

    invalid = dict(arrays)
    invalid["keys"] = keys
    must_fail(validate_arrays, invalid)


    with tempfile.TemporaryDirectory(prefix="prep28-smoke-") as directory:
        public = Path(directory) / "presence28.npz"
        digest = save_archive(arrays, public)
        restored = verify_archive(public, digest)

        require(set(restored) == set(FIELDS), "Public schema mismatch")

        require(
            all(a.dtype.kind in "iu" for a in restored.values()),
            "Non-numeric input archive field",
        )

        require(
            restored["tokenizer_sha256"].tobytes().hex() == sha256(TOKENIZER),
            "Tokenizer fingerprint mismatch",
        )

        wrong_digest = ("0" if digest[0] != "0" else "1") + digest[1:]
        must_fail(verify_archive, public, wrong_digest)


    print("prep28 smoke OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--verify", metavar="SHA256")
    parser.add_argument("--tokenizer-sha256", metavar="SHA256")
    args = parser.parse_args()

    if args.verify is not None:
        arrays = verify_archive(OUTPUT, args.verify)
        summary(arrays)
        require(
            arrays["tokenizer_sha256"].tobytes().hex() == sha256(TOKENIZER),
            "Prepared archive uses a different tokenizer",
        )
        print("presence28.npz SHA256 verified")
    elif args.smoke:
        if args.tokenizer_sha256 is not None:
            check_sha256(TOKENIZER, args.tokenizer_sha256)
        smoke()
    else:
        run(args.tokenizer_sha256)


if __name__ == "__main__":
    main()
