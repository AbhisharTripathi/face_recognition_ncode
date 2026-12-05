"""Install-time copy of the two ONNX models from cvfr_dataset (read-only source).

Usage: python client_side/scripts/copy_models.py [--source PATH] [--target PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

DEFAULT_SOURCE = Path(r"C:\Users\dell\Desktop\cvfr_dataset")
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = REPO_ROOT / "client_side" / "models"
MODEL_FILES = ("det_500m.onnx", "w600k_r50.onnx")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:  # source is opened read-only
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    explicit = os.environ.get("CVFR_DATASET_PATH")
    parser.add_argument("--source", default=explicit or str(DEFAULT_SOURCE))
    parser.add_argument("--target", default=str(DEFAULT_TARGET))
    args = parser.parse_args()

    source = Path(args.source).resolve()
    target = Path(args.target).resolve()
    if not source.is_dir():
        raise SystemExit(
            f"reference project not found at {source}; set CVFR_DATASET_PATH or "
            "download the ONNX models from InsightFace releases."
        )
    target.mkdir(parents=True, exist_ok=True)
    for name in MODEL_FILES:
        src = source / "weights" / name
        if not src.is_file():
            raise SystemExit(f"missing source model: {src}")
        dst = target / name
        source_hash = sha256(src)
        if dst.is_file() and sha256(dst) == source_hash:
            print(f"unchanged: {dst} ({dst.stat().st_size} bytes, sha256={source_hash})")
            continue
        shutil.copy2(src, dst)
        copied_hash = sha256(dst)
        if copied_hash != source_hash:
            raise SystemExit(f"copy verification failed for {dst}")
        print(f"copied: {dst} ({dst.stat().st_size} bytes, sha256={copied_hash})")


if __name__ == "__main__":
    main()
