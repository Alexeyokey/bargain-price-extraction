import csv
import json
import re
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile

from amounts import amount
from words import WORDS
from signals import signals
from score import read_csv

DATA = Path(__file__).resolve().parent.parent
FIELDS = ["chat_id", "vertical", "payload"]
NUM = r"\d+(?:(?:[.,]\d+)|(?:[ ’'\u00a0\u202f]\d{3}(?!\d)))*"
RUB = r"(?:руб(?:лей|ля|ль)?|р|₽)"
UNIT = r"(?:миллион(?:а|ов)?|мил|млн|мл|лям(?:а|ов)?|тыщ|тыс(?:яч[аиу]?)?|[кk]{1,2}|т)"
PRICE = NUM + rf"(?:[^\S\n]*(?:т\. *р\.|{UNIT}(?:\.?[^\S\n]*{RUB})?|{RUB})(?![а-яa-z]))?"


def pattern(train):
    words = {r["target"] for r in train.values()
             if r["target"] != "NONE" and not re.search(r"\d", r["target"])}
    alternatives = "|".join(map(re.escape, sorted(words, key=lambda x: (-len(x), x))))
    alternatives = r"|\b(?:" + alternatives + r")(?!\w)" if alternatives else ""
    return re.compile(PRICE + "|" + WORDS + alternatives, re.I)


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", text.lower()))


def examples(rows, regex, extended=False):
    for key, row in rows.items():
        messages = json.loads(row["payload"])
        found = []
        previous = ""
        for i, message in enumerate(messages):
            text = message["text"] or ""
            if not message["side"]:
                for match in regex.finditer(re.sub(r"<[^>]*>", lambda m: "#" * len(m[0]), text)):
                    found.append((i, text, match, previous, amount(match.group())))
            previous = text
        maximum = max((x[-1] for x in found), default=0)
        for j, (i, text, match, prev, value) in enumerate(found):
            raw = match.group()
            left = normalize(text[:match.start()])[-65:]
            right = normalize(text[match.end():])[:55]
            shape = re.sub(r"\d+", "N", raw.lower())
            n = len(re.findall(r"\d", raw))
            vertical = row["vertical"]
            features = dict(vertical=vertical, digits=str(n), shape=shape,
                            size=vertical + str(n), unit=bool(re.search("[а-я₽k]", shape)),
                            first=j == 0, last=j == len(found)-1, high=value == maximum,
                            single=len(found) == 1, initial=i == 0, final=i == len(messages)-1,
                            alone=not (left+right).strip(" .?!"), short=len(text)<22,
                            question="?" in right, round=bool(re.search(r"00\D*$", raw)),
                            prefix=left.split()[-1] if left.split() else "",
                            suffix=right.split()[0] if right.split() else "",
                            repeated=raw in prev, attached=bool(re.match("[а-яa-z]", right)))
            context = left + "@" + right
            reply = messages[i+1]["text"] if i+1 < len(messages) else ""
            record = key, raw, value, features, context, normalize(prev)[-60:], normalize(reply or "")[:65]
            if not extended:
                yield record
                continue
            structured = signals(messages, i, match.start(), match.end(), vertical)
            structured.update(highest=value == maximum, last_in_chat=j == len(found)-1,
                              single_candidate=len(found)==1, candidate_count=len(found),
                              nominal=value, relative=value / max(1, maximum))
            for name in ("Goods", "Realty", "Services", "Transport"):
                structured[name] = name == vertical
            def role(m):
                return ("Продавец: " if m["side"] else "Покупатель: ") + (m["text"] or "")
            before = " ".join(map(role,messages[max(i-3,0):i]))[-140:]
            after = " ".join(map(role,messages[i+1:i+4]))[:170]
            marked = text[:match.start()][-120:] + " >>> " + raw + " <<< " + text[match.end():][:120]
            sequence = f"{vertical}. Покупатель: {marked} [SEP] До: {before} [SEP] После: {after}"
            yield (*record, structured, re.sub(r"<[A-Z_]+-#\d+>", "_", sequence))


def save(name, predictions):
    path = DATA / name
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", newline="",
                                dir=path.parent, suffix=".csv", delete=False) as out:
            temp = Path(out.name)
            writer = csv.writer(out)
            writer.writerow(["chat_id", "target_price"])
            writer.writerows((k, v["target_price"]) for k, v in predictions.items())
        checked = read_csv(temp, ["chat_id", "target_price"])
        if list(checked) != list(predictions):
            raise ValueError("ID order changed during output")
        if any(checked[k]["target_price"] != v["target_price"]
               for k, v in predictions.items()):
            raise ValueError("Prediction changed during output")
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def training_rows():
    rows = {}
    conflicts = set()
    with (DATA / "train.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = row["chat_id"]
            if rows.setdefault(key, row) != row:
                conflicts.add(key)
    return {k: v for k, v in rows.items() if k not in conflicts}


def _train(train, target, models, epochs):
    from pipeline import run
    if "nn" in models or "marker" in models:
        from prepare_model import main as prepare
        prepare()
    if "large" in models:
        from prepare_large import main as prepare_large
        prepare_large()
    groups = {}
    default = next(iter(epochs.values()), 2)
    for model in models:
        groups.setdefault(epochs.get(model, default), []).append(model)
    for count, group in groups.items():
        group.sort(key=lambda model: model == "expert")
        run(train, target, "final", group, seed=42, epochs=count)


def main():
    import argparse
    from zipfile import BadZipFile

    import numpy as np
    import config
    from config import MODELS, WEIGHTS, THRESHOLDS
    from pipeline import datasets
    from selection import load
    from blend import predict
    from evaluate import report
    from guard import stamp, verify

    parser = argparse.ArgumentParser(description="Buyer price extraction")
    parser.add_argument("--mode", choices=["all", "train", "predict", "evaluate"], default="all")
    args = parser.parse_args()

    if not MODELS or len(set(MODELS)) != len(MODELS):
        parser.error("Список MODELS должен быть непустым и без повторов.")
    if len(WEIGHTS) != len(MODELS):
        parser.error("Количество весов WEIGHTS должно совпадать с количеством моделей.")
    if not np.isfinite(WEIGHTS).all() or min(WEIGHTS)<0 or not np.isclose(sum(WEIGHTS),1):
        parser.error("Требуются неотрицательные веса с суммой 1.")

    configured = getattr(config, "EPOCHS", {"nn": 2, "marker": 3, "large": 2})
    epochs = {}
    for model in MODELS:
        if model in ("nn", "marker", "large"):
            count = configured.get(model)
            if type(count) is not int or count < 1:
                parser.error(f"Укажите положительное целое число в EPOCHS[{model!r}].")
            epochs[model] = count

    train, val, test = datasets()
    target = {**val, **test}

    if args.mode in ("all", "train"):
        _train(train, target, MODELS, epochs)
        stamp(MODELS)
    if args.mode == "train":
        return

    names = [f"{m}42:{epochs[m]}" if m in epochs else f"{m}42" for m in MODELS]
    try:
        verify(MODELS)
        data = load(["final"], names)
        keys, raw, values, probs = data
        if not (len(keys) == len(raw) == len(values)):
            raise ValueError("Не совпадают размеры массивов кандидатов.")
        if probs.shape != (len(keys), len(MODELS)) or not np.isfinite(probs).all():
            raise ValueError("Некорректная матрица вероятностей.")
    except (OSError, EOFError, BadZipFile, ValueError, KeyError,
            IndexError, TypeError, AssertionError) as exc:
        parser.error(
            f"Не удалось проверить или загрузить кэш моделей {names}: "
            f"{exc or type(exc).__name__}. Запустите --mode train."
        )

    # Проверяем порядок кандидатов без дополнительных списков в памяти.
    pairs = (r[:3] for r in examples(target, pattern(train)))
    if any(a != b for a, b in zip_longest(pairs, zip(keys, raw, values))):
        parser.error("Кэш кандидатов не соответствует данным. Запустите --mode train.")

    for rows, name in [(val, "validation.csv"), (test, "answer.csv")]:
        if args.mode == "evaluate" and rows is test:
            continue
        if args.mode == "predict" and rows is val:
            continue
        predictions = predict(rows, data, WEIGHTS, THRESHOLDS)
        if rows is val:
            report(rows, predictions)
        save(name, {k: {"target_price": p} for k, p in predictions.items()})
        print(name, len(predictions), sum(v != "NONE" for v in predictions.values()))


if __name__ == "__main__":
    main()
