"""Optional, strictly read-only bridge to the ``cvfr_dataset`` benchmark project.

Only a fixed allowlist of text artefacts may be read, for offline calibration and
reporting. Runtime recognition never calls this module, and nothing here imports or
executes code from the reference tree.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_SOURCE = Path(r"C:\Users\dell\Desktop\cvfr_dataset")
EXACT_FILES = {
    "manifests/scface.csv",
    "archive/SCface_database/all.txt",
    "src/models/spec.py",
    "src/models/registry.py",
}
RESULT_SUFFIXES = {".csv", ".md", ".json"}


class SourceRefError(Exception):
    """Reference root missing, or requested artefact outside the read-only allowlist."""


def source_root() -> Path | None:
    """Return the configured root, or None when the default root is absent."""
    explicit = os.environ.get("CVFR_DATASET_PATH")
    root = Path(explicit) if explicit else DEFAULT_SOURCE
    if not root.is_dir():
        if explicit:
            raise SourceRefError(f"CVFR_DATASET_PATH does not exist: {root}")
        return None
    return root.resolve()


def _check(relative: str) -> str:
    relative = relative.replace("\\", "/").lstrip("/")
    if not relative:
        raise SourceRefError("empty artefact path")
    allowed = relative in EXACT_FILES or (
        relative.startswith("results/") and Path(relative).suffix.lower() in RESULT_SUFFIXES
    )
    if not allowed:
        raise SourceRefError(f"artefact is not on the read-only allowlist: {relative}")
    return relative


def read_text(relative: str) -> str:
    """Open an allowlisted text artefact in read-only mode and return its contents."""
    root = source_root()
    if root is None:
        raise SourceRefError("cvfr_dataset is not present; falling back to documented constants")
    relative = _check(relative)
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise SourceRefError(f"artefact is missing or escapes the reference root: {relative}")
    with open(path, "r", encoding="utf-8") as handle:  # deliberately text-only, read-only
        return handle.read()


def list_results() -> list[str]:
    root = source_root()
    if root is None:
        return []
    results = root / "results"
    if not results.is_dir():
        return []
    names: list[str] = []
    for path in sorted(results.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_file() and _allowed_relative(relative):
            names.append(relative)
    return names


def _allowed_relative(relative: str) -> bool:
    return relative.startswith("results/") and Path(relative).suffix.lower() in RESULT_SUFFIXES


def _main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the optional read-only reference bridge")
    parser.add_argument("--artifact", help="print one allowlisted text artefact")
    args = parser.parse_args()
    try:
        root = source_root()
    except SourceRefError as exc:
        print(f"source_ref error: {exc}")
        return
    if root is None:
        print("cvfr_dataset not present; AGENTS.md constants are authoritative")
        return
    print(f"reference root: {root}")
    if args.artifact:
        print(read_text(args.artifact)[:8000])
        return
    print(f"allowlisted result artefacts: {len(list_results())}")
    for name in list_results()[:20]:
        print(f"  {name}")


if __name__ == "__main__":
    _main()