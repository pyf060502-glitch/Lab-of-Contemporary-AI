import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen


RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
BASE_URL = f"{ENDPOINT}/datasets/bentrevett/multi30k/resolve/main"
# Keep the original Hugging Face filenames and split boundaries.
SPLITS = {"train": 29000, "val": 1014, "test": 1000}


def is_valid(path, expected):
    if not path.is_file():
        return False
    count = 0
    try:
        with path.open(encoding="utf-8") as source:
            for count, line in enumerate(source, 1):
                pair = json.loads(line)
                if not isinstance(pair, dict) or not all(
                    isinstance(pair.get(lang), str) and pair[lang].strip()
                    for lang in ("de", "en")
                ):
                    return False
    except (UnicodeError, json.JSONDecodeError):
        return False
    return count == expected


def download_data():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split, expected in SPLITS.items():
        target = RAW_DIR / f"{split}.jsonl"
        if is_valid(target, expected):
            print(f"Verified {target.name}: {expected} pairs, skipping.")
            continue

        print(f"Downloading {target.name}...", flush=True)
        temporary = target.with_suffix(".jsonl.part")
        with urlopen(f"{BASE_URL}/{target.name}", timeout=60) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)

        if not is_valid(temporary, expected):
            raise ValueError(f"Invalid {temporary.name}: expected {expected} de/en pairs.")
        temporary.replace(target)
        print(f"Saved {target.name}: {expected} pairs.")
    print(f"Multi30k ready in {RAW_DIR}")


if __name__ == "__main__":
    download_data()
