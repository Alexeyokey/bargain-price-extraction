import json
from collections import defaultdict


def audit(rows, candidates, pred):
    """Return and print aggregate price extraction metrics per vertical."""
    grouped = defaultdict(list)
    for chat_id, raw, value, *_ in candidates:
        grouped[chat_id].append((str(raw), value))

    result = {}
    for chat_id, row in rows.items():
        vertical = row["vertical"]
        gold = str(row["target"])
        guess = str(pred.get(chat_id, "NONE"))
        options = grouped[chat_id]

        stats = result.setdefault(vertical, {
            "total": 0,
            "gold_price": 0,
            "gold_none": 0,
            "covered": 0,
            "correct": 0,
            "false_positive": 0,
            "missing_exact_candidate": 0,
            "abstained_despite_exact": 0,
            "misranking": 0,
            "max_correct": 0,
            "last_correct": 0,
        })

        stats["total"] += 1
        has_price = gold != "NONE"
        covered = has_price and any(raw == gold for raw, _ in options)

        stats["gold_price" if has_price else "gold_none"] += 1
        stats["covered"] += int(covered)

        if guess == gold:
            stats["correct"] += 1
        elif not has_price:
            stats["false_positive"] += 1
        elif not covered:
            stats["missing_exact_candidate"] += 1
        elif guess == "NONE":
            stats["abstained_despite_exact"] += 1
        else:
            stats["misranking"] += 1

        maximum = max(options, key=lambda x: x[1])[0] if options else "NONE"
        last = options[-1][0] if options else "NONE"
        stats["max_correct"] += int(maximum == gold)
        stats["last_correct"] += int(last == gold)

    for stats in result.values():
        stats["coverage"] = stats["covered"] / stats["gold_price"] if stats["gold_price"] else None
        stats["accuracy"] = stats["correct"] / stats["total"]
        stats["max_accuracy"] = stats["max_correct"] / stats["total"]
        stats["last_accuracy"] = stats["last_correct"] / stats["total"]

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result