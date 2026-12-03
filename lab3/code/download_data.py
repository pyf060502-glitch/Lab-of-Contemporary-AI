"""Download and verify the CIFAR-10 Python archive into lab3/data.

Run from lab3 with: python code/download_data.py
Uses only Python's standard library; the extracted data works with torchvision.
"""

import hashlib
from pathlib import Path
import tarfile
import urllib.request


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
ARCHIVE_MD5 = "c58f30108f718f92721af3b95e74349a"
EXPECTED_FILES = [
    "batches.meta",
    "data_batch_1", "data_batch_2", "data_batch_3",
    "data_batch_4", "data_batch_5", "test_batch",
]


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "cifar-10-python.tar.gz"
    if not archive.is_file() or md5(archive) != ARCHIVE_MD5:
        # Keep an interrupted transfer separate from the verified archive.
        temporary = archive.with_suffix(archive.suffix + ".part")
        print("Downloading CIFAR-10 (about 163 MB)...", flush=True)
        print("Source:", URL, flush=True)
        offset = temporary.stat().st_size if temporary.is_file() else 0
        headers = {"User-Agent": "CIFAR10-Lab3"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        request = urllib.request.Request(URL, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            resuming = response.status == 206 and offset > 0
            if resuming:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise RuntimeError("Server returned an unexpected resume offset.")
                print(f"Resuming from {offset / 1024**2:.1f} MiB", flush=True)
            else:
                offset = 0
                print("Server returned a full download; starting from the beginning.", flush=True)
            remaining = int(response.headers.get("Content-Length", 0))
            total = offset + remaining if remaining else 0
            received = offset
            next_report = received + 10 * 1024 * 1024
            with temporary.open("ab" if resuming else "wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    received += len(chunk)
                    if received >= next_report:
                        suffix = f" / {total / 1024**2:.1f} MiB" if total else " MiB"
                        print(f"Downloaded {received / 1024**2:.1f}" + suffix, flush=True)
                        next_report += 10 * 1024 * 1024
        if total and received != total:
            raise RuntimeError(
                f"Download interrupted: received {received} of {total} bytes. "
                "Run the script again to resume."
            )
        if md5(temporary) != ARCHIVE_MD5:
            raise RuntimeError("Archive checksum mismatch; the downloaded data is not valid.")
        temporary.replace(archive)
    else:
        print("Verified existing archive; skipping download.", flush=True)

    # Verify destination paths before extracting any archive member.
    target = (DATA_DIR / "cifar-10-batches-py").resolve()
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        for member in members:
            destination = (DATA_DIR / member.name).resolve()
            if destination != target and target not in destination.parents:
                raise RuntimeError(f"Unexpected archive path: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise RuntimeError(f"Unsupported archive member: {member.name}")
        print("Extracting verified archive...", flush=True)
        source.extractall(DATA_DIR, members=members)

    for name in EXPECTED_FILES:
        path = target / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty dataset file: {path}")
    print("CIFAR-10 is ready:", target, flush=True)
    print("Training images: 50000; test images: 10000; classes: 10")
    print("Use torchvision.datasets.CIFAR10(root=str(DATA_DIR), download=False)")


if __name__ == "__main__":
    download_data()
