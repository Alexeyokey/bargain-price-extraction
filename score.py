import csv
import sys
from collections import defaultdict


def read_csv(path, expected_columns):
    rows = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"{path}: empty CSV")
        if header != expected_columns:
            raise ValueError(
                f"{path}: expected header {','.join(expected_columns)}"
            )

        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"{path}:{reader.line_num}: expected {len(header)} columns"
                )
            record = dict(zip(header, row))
            chat_id = record["chat_id"]
            if not chat_id.strip():
                raise ValueError(f"{path}:{reader.line_num}: empty chat_id")
            if chat_id in rows:
                raise ValueError(
                    f"{path}:{reader.line_num}: duplicate chat_id {chat_id!r}"
                )
            for field in ("vertical", "target", "target_price"):
                if field in record and not record[field].strip():
                    raise ValueError(
                        f"{path}:{reader.line_num}: empty {field}"
                    )
            rows[chat_id] = record

    if not rows:
        raise ValueError(f"{path}: no data rows")
    return rows


def score(validation, predictions):
    missing = validation.keys() - predictions.keys()
    extra = predictions.keys() - validation.keys()
    if missing or extra:
        errors = []
        if missing:
            errors.append(f"missing chat_id values: {sorted(missing)!r}")
        if extra:
            errors.append(f"unexpected chat_id values: {sorted(extra)!r}")
        raise ValueError("; ".join(errors))

    counts = defaultdict(lambda: [0, 0, 0])
    for chat_id, record in validation.items():
        vertical = record["vertical"]
        gold = record["target"]
        predicted = predictions[chat_id]["target_price"]

        stats = counts[vertical]
        stats[0] += int(predicted != "NONE" and predicted == gold)
        stats[1] += int(predicted != "NONE")
        stats[2] += int(gold != "NONE")

    scores = {}
    for vertical in sorted(counts):
        correct, predicted, gold = counts[vertical]
        denominator = predicted + gold
        scores[vertical] = 2 * correct / denominator if denominator else 0.0

    for vertical, f1 in scores.items():
        print(f"{vertical}: F1={f1:.6f}")
    print(f"macro: F1={sum(scores.values()) / len(scores):.6f}")


def main():
    if len(sys.argv) != 3:
        print("Usage: python score.py val.csv predictions.csv", file=sys.stderr)
        return 2

    try:
        validation = read_csv(
            sys.argv[1], ["chat_id", "vertical", "payload", "target"]
        )
        predictions = read_csv(sys.argv[2], ["chat_id", "target_price"])
        score(validation, predictions)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
