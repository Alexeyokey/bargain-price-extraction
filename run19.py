"""Launch the training and prediction pipeline from the repository root."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    missing = [name for name in ("train.csv", "val.csv", "test.csv") if not (root / name).is_file()]
    if missing:
        sys.exit("Поместите в корень репозитория файлы " + ", ".join(missing))
    subprocess.run([sys.executable, "-B", "run19.py"], cwd=root / "solution", check=True)
