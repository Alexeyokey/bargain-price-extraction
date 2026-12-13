import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

CODE = Path(__file__).resolve().parent
DATA = CODE.parent
CACHE = DATA / "experiments"
MANIFEST = CACHE / "final_manifest.json"
MODULES = ("solve", "pipeline", "signals", "neural", "words", "amounts", "expert",
           "intent", "boundary", "blend", "marker", "selection", "negotiation")
MODELS = ("lr", "cat", "nn", "expert", "marker", "large")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprints(models):
    models = list(models)
    if not models or any(m not in MODELS for m in models):
        raise ValueError("Недопустимый список моделей")
    if len(models) != len(set(models)):
        raise ValueError("Повторяющиеся модели")
    paths = [DATA / f"{name}.csv" for name in ("train", "val", "test")]
    paths.extend(CODE / f"{name}.py" for name in MODULES)
    paths.extend(CACHE / f"final_{m}42.npz" for m in sorted(models))
    result = {}
    for path in paths:
        try:
            result[path.relative_to(DATA).as_posix()] = _sha256(path)
        except OSError as exc:
            raise ValueError(f"Не удалось прочитать файл {path}") from exc
    return result


def stamp(models):
    fingerprints = _fingerprints(models)
    CACHE.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=CACHE, delete=False) as file:
        json.dump(fingerprints, file, indent=2, sort_keys=True)
        file.write("\n")
    Path(file.name).replace(MANIFEST)


def verify(models):
    try:
        saved = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(
            "Отсутствует final_manifest.json. Запустите --mode train."
        ) from exc
    except (OSError, ValueError) as exc:
        raise ValueError("Не удалось прочитать final_manifest.json") from exc
    if not isinstance(saved, dict):
        raise ValueError("Некорректный формат final_manifest.json")
    current = _fingerprints(models)
    changed = sorted(k for k in saved.keys() | current.keys()
                     if k not in current or saved.get(k) != current[k])
    if changed:
        raise ValueError(
            f"Изменились файлы или набор моделей: {', '.join(changed)}. "
            "Запустите --mode train."
        )


def check_rows(rows, predictions):
    if not isinstance(predictions, dict) or list(rows) != list(predictions):
        raise ValueError("Состав или порядок идентификаторов не совпадает")
    for key, answer in predictions.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Пустой или некорректный идентификатор")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Пустой или некорректный ответ для {key!r}")
        if answer == "NONE":
            continue
        messages = json.loads(rows[key]["payload"])
        if not isinstance(messages, list) or not any(
            isinstance(m, dict) and m.get("side") is False
            and isinstance(m.get("text"), str) and answer in m["text"]
            for m in messages
        ):
            raise ValueError(f"Ответ отсутствует в сообщениях покупателя для {key!r}")
    return predictions
