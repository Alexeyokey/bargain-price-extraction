"""Reproduce the v19 pipeline from the extracted solution package."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.pop("PYTHONOPTIMIZE", None)

import numpy as np
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent
START = time.perf_counter()

MODELS = {
    "ru19": {
        "repo": "deepvk/USER-bge-m3",
        "rev": "0cc6cfe48e260fb0474c753087a69369e88709ae",
        "size": 1436151696,
        "sha": "e6aa9c8e51a60ff383186a2f28f658305ba4ad23d2fa24296607885458ef2733",
    },
    "xlm19": {
        "repo": "FacebookAI/xlm-roberta-large",
        "rev": "c23d21b0620b635a76227c604d44e43a9f0ee389",
        "size": 2244817354,
        "sha": "2dfa19f172412917cab174da04b46e2134811b723666965fd0aabd97caa6e23b",
    },
}

MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors")

STAGES = (
    ("data27.py", ("ru19.npz", "bags17.npz")),
    ("order20.py", ("order20.npz",)),
    ("train17.py", ("joint17.npz",)),
    ("joint20.py", ("joint20.npz",)),
    ("control21.py", ("control21.npz",)),
)

BACKBONES = (
    ("ru19", "ru19.npz", "ru19result.npz"),
    ("xlm19", "chron15.npz", "xlm19result.npz"),
)


def log(message):
    elapsed = time.perf_counter() - START
    print(f"[run17 {elapsed:8.1f}s] {message}", flush=True)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require_file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty file: {path}")


def check_npz(name):
    path = ROOT / name
    require_file(path)

    with zipfile.ZipFile(path, "r") as archive:
        members = archive.infolist()
        if not members or not any(
            item.filename.endswith(".npy") for item in members
        ):
            raise RuntimeError(f"Invalid NPZ archive: {name}")

        damaged = archive.testzip()
        if damaged is not None:
            raise RuntimeError(f"Damaged NPZ member: {name}/{damaged}")

    log(f"Verified {name} ({path.stat().st_size:,} bytes)")


def verify_weight(path, spec):
    require_file(path)

    size = path.stat().st_size
    if size != spec["size"]:
        raise RuntimeError(
            f"Weight size mismatch for {path}: "
            f"expected {spec['size']}, got {size}"
        )

    digest = sha256(path)
    if digest != spec["sha"]:
        raise RuntimeError(
            f"Weight SHA-256 mismatch for {path}: "
            f"expected {spec['sha']}, got {digest}"
        )


def verify_json(path):
    require_file(path)
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict) or not obj:
        raise RuntimeError(f"Invalid JSON document: {path}")


def prepare_model(name):
    spec = MODELS[name]
    target = ROOT / name
    target.mkdir(parents=True, exist_ok=True)

    metadata = target / "weights.json"
    if metadata.exists():
        with metadata.open("r", encoding="utf-8") as f:
            recorded = json.load(f)
        if recorded != spec:
            raise RuntimeError(f"Unexpected model metadata: {metadata}")

    log(f"Preparing {name} from {spec['repo']} @ {spec['rev']}")

    # Stage files on the same filesystem as the destination.
    # No downstream script starts until every file passes verification.
    with tempfile.TemporaryDirectory(
        prefix=".run17-", dir=target
    ) as tmp:
        stage = Path(tmp)

        for filename in MODEL_FILES:
            log(f"Downloading {name}/{filename}")

            cached = Path(
                hf_hub_download(
                    repo_id=spec["repo"],
                    revision=spec["rev"],
                    filename=filename,
                )
            )

            require_file(cached)
            destination = stage / filename
            shutil.copyfile(cached, destination)

            if filename == "model.safetensors":
                verify_weight(destination, spec)
            else:
                verify_json(destination)

        # Publish only verified files, replacing individual files atomically.
        for filename in MODEL_FILES:
            os.replace(stage / filename, target / filename)

    log(f"Verified {name} weights SHA-256 {spec['sha']}")


def run_script(script, outputs=(), **variables):
    path = ROOT / script
    require_file(path)

    env = os.environ.copy()
    for key in ("ENCODER", "PACK", "RESULT"):
        env.pop(key, None)

    env.update(variables)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    if script != "run16.py":
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"

    description = " ".join(
        f"{key}={value}" for key, value in variables.items()
    )
    label = f"{script} {description}".rstrip()

    log(f"START {label}")
    started = time.perf_counter()

    subprocess.run(
        [sys.executable, "-B", "-u", str(path)],
        cwd=ROOT,
        env=env,
        check=True,
        shell=False,
    )

    for output in outputs:
        check_npz(output)

    log(f"DONE {label} ({time.perf_counter() - started:.1f}s)")


def check_backbone(pack, result):
    source = ROOT / pack
    destination = ROOT / result

    digest = sha256(source)

    with np.load(source, allow_pickle=False) as z:
        n = len(z["lens"])

    with np.load(destination, allow_pickle=False) as z:
        if z["digest"].item() != digest:
            raise RuntimeError(f"Input digest mismatch: {result}")

        p = z["p"]

        if p.shape != (2, n):
            raise RuntimeError(
                f"Unexpected prediction shape in {result}: {p.shape}"
            )

        if p.dtype != np.float32:
            raise RuntimeError(
                f"Unexpected prediction dtype in {result}: {p.dtype}"
            )

        if not np.isfinite(p).all():
            raise RuntimeError(f"Incomplete predictions: {result}")

        if np.any((p < 0) | (p > 1)):
            raise RuntimeError(f"Invalid probabilities: {result}")

    log(f"Verified complete backbone predictions {result}, N={n}")


def main():
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required")

    log(f"Solution directory: {ROOT}")
    log(f"Python: {sys.executable}")

    # 1. Reproduce v16, including its E5 and Focus training stages.
    run_script("run16.py", ("chron15.npz", "focus15.npz"))

    # 2. Fetch exactly the pinned model assets.
    prepare_model("ru19")
    prepare_model("xlm19")

    # 3. Build feature packs and train the additional models.
    for script, outputs in STAGES:
        run_script(script, outputs)

    # 4. Train both backbones sequentially on the same GPU.
    for encoder, pack, result in BACKBONES:
        run_script(
            "backbone19.py",
            (result,),
            ENCODER=encoder,
            PACK=pack,
            RESULT=result,
        )
        check_backbone(pack, result)

    # 5. Deploy only after every preceding stage succeeds.
    run_script("compat18.py")
    run_script("react23.py")
    run_script("order23.py")
    run_script("prep28.py")
    run_script("hard23.py")
    run_script("clean23.py")
    run_script("train28.py")
    run_script("deploy19.py")

    log("v19 pipeline completed successfully")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted by user")
        sys.exit(130)
    except Exception as exc:
        log(f"FAILED {type(exc).__name__}: {exc}")
        raise
