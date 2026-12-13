import csv
import json
import sys
from collections import Counter
from itertools import zip_longest


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def read_rows(path, headers, label, errors):
    rows = []
    seen = set()
    try:
        with open(path, encoding="utf-8", newline="") as file:
            reader = csv.reader(file, strict=True)
            header = next(reader, None)
            if header not in headers:
                errors[f"{label}_header"] += 1
                return rows
            for row in reader:
                if len(row) != len(header):
                    errors[f"{label}_columns"] += 1
                    continue
                chat_id = row[0]
                if not nonblank(chat_id):
                    errors[f"{label}_blank_id"] += 1
                if chat_id in seen:
                    errors[f"{label}_duplicates"] += 1
                seen.add(chat_id)
                rows.append(row)
    except (OSError, UnicodeError, csv.Error):
        errors[f"{label}_read"] += 1
    return rows


def buyer_texts(payload, errors):
    try:
        messages = json.loads(payload)
    except (ValueError, RecursionError):
        errors["invalid_json"] += 1
        return []
    if not isinstance(messages, list):
        errors["invalid_payload"] += 1
        return []
    texts = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or not isinstance(message.get("side"), bool)
            or not nonblank(message.get("text"))
        ):
            errors["invalid_message"] += 1
        elif message["side"] is False:
            texts.append(message["text"])
    return texts


def main():
    args = sys.argv[1:]
    if len(args) not in (0, 2):
        print("Usage: check_answer.py [data.csv answer.csv]", file=sys.stderr)
        return 2

    data_path, answer_path = args or ("../test.csv", "../answer.csv")
    csv.field_size_limit(2**31 - 1)
    errors = Counter()
    base = ["chat_id", "vertical", "payload"]
    data = read_rows(
        data_path,
        [base, base + ["target"], base + ["target_price"]],
        "data",
        errors,
    )
    answers = read_rows(
        answer_path, [["chat_id", "target_price"]], "answer", errors
    )

    none_count = matched = 0
    for source, answer in zip_longest(data, answers):
        texts = []
        if source is not None:
            if not nonblank(source[1]):
                errors["blank_vertical"] += 1
            texts = buyer_texts(source[2], errors)

        if answer is None:
            errors["missing_answers"] += 1
            continue

        chat_id, target = answer
        if not nonblank(target):
            errors["blank_target"] += 1
        elif target == "NONE":
            none_count += 1

        if source is None:
            errors["extra_answers"] += 1
        elif chat_id != source[0]:
            errors["id_or_order_mismatch"] += 1
        elif nonblank(target) and target != "NONE":
            if any(target in text for text in texts):
                matched += 1
            else:
                errors["not_buyer_substring"] += 1

    print(
        f"data={len(data)} answers={len(answers)} "
        f"NONE={none_count} matched={matched} errors={sum(errors.values())}"
    )
    for name, count in sorted(errors.items()):
        print(f"{name}={count}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())