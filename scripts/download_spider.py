"""Download and SHA256-verify the official Spider SQLite archive (CC-BY-SA-4.0)."""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile

SPIDER_URL = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"
EXPECTED_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out_root = "data/raw"
    target_dir = os.path.join(out_root, "spider_data")
    if os.path.exists(os.path.join(target_dir, "dev.json")):
        print(f"Spider already extracted at {target_dir}")
        return
    os.makedirs(out_root, exist_ok=True)
    zip_path = os.path.join(out_root, "spider_data.zip")
    print(f"Downloading {SPIDER_URL} ...")
    urllib.request.urlretrieve(SPIDER_URL, zip_path)
    digest = sha256_file(zip_path)
    if digest != EXPECTED_SHA256:
        os.remove(zip_path)
        raise RuntimeError(f"SHA256 mismatch: got {digest}, expected {EXPECTED_SHA256}")
    print(f"SHA256 verified: {digest}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_root)
    os.remove(zip_path)
    print(f"Extracted to {target_dir}")


if __name__ == "__main__":
    main()
