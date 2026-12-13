import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests

BASE_URL = "https://huggingface.co/cointegrated/rubert-tiny2/resolve/e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae/"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_SHA256 = "26EBB6DB2A68593C54C74902D7A74F332DA66297693F965CC9F1B0AF4ABF3894"
FILES = (
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def valid(path: Path, name: str, expected=MODEL_SHA256) -> bool:
    try:
        if not path.is_file() or not path.stat().st_size:
            return False
        if name.endswith(".json"):
            return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        if name == "model.safetensors":
            digest = hashlib.sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest().upper() == expected
        return bool(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False


def main(folder=MODEL_DIR, url=BASE_URL, files=FILES, expected=MODEL_SHA256) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for name in files:
            target = folder / name
            if valid(target, name, expected):
                continue

            temp = None
            try:
                with session.get(url + name, stream=True, timeout=(10, 180)) as response:
                    response.raise_for_status()
                    with NamedTemporaryFile(dir=folder, delete=False) as f:
                        temp = Path(f.name)
                        for chunk in response.iter_content(1024 * 1024):
                            f.write(chunk)
                        f.flush()
                        os.fsync(f.fileno())

                if not valid(temp, name, expected):
                    raise ValueError(f"Validation failed for {name}")
                os.replace(temp, target)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
