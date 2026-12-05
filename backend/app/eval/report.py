"""Offline verification summary from the read-only reference results.

This is not on the request path. It prints the inherited baseline and, when the
reference project is present, averages its generated CSV metrics by distance.
"""
from __future__ import annotations

import argparse
import csv
import io
from collections import defaultdict

from app import source_ref
from app.config import load_settings

# Snapshot from AGENTS.md §5.1; used when the reference project is absent.
FALLBACK = {
    "arcface_buffalo_l": (0.9768, 0.078, 0.622),
    "adaface_ir101": (0.9842, 0.066, 0.650),
    "arcface_w600k_mbf": (0.9572, 0.112, 0.435),
    "magface_ir101": (0.9197, 0.161, 0.371),
}


def chance_level() -> tuple[str, float]:
    """Return (label, base rate) from the SCFace manifest, or the documented fallback."""
    try:
        text = source_ref.read_text("manifests/scface.csv")
    except source_ref.SourceRefError:
        return "1/130", 1.0 / 130.0
    rows = csv.DictReader(io.StringIO(text))
    subjects = {row["subject"] for row in rows if row.get("subject")}
    if not subjects:
        return "1/130", 1.0 / 130.0
    return f"1/{len(subjects)}", 1.0 / len(subjects)


def verification_summary(embedder: str) -> None:
    label, rate = chance_level()
    settings = load_settings()
    print(f"SCface verification summary for {embedder}")
    print(f"chance level: {label} ({rate:.2%})")
    print("open-set decision in this service: calibrated top-1 reject (not DIR@FAR)")
    print(f"production threshold: {settings.cosine_threshold} (placeholder; recalibrate on tenant data)")
    try:
        text = source_ref.read_text("results/scface_verification.csv")
    except source_ref.SourceRefError as exc:
        auc, eer, tar = FALLBACK.get(embedder, FALLBACK["arcface_buffalo_l"])
        print(f"reference unavailable ({exc}); inherited d1 snapshot:")
        print(f"  AUC={auc:.4f}  EER={eer:.1%}  TAR@FAR=0.1%={tar:.1%}")
        return

    grouped: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for row in csv.DictReader(io.StringIO(text)):
        if row.get("model") != embedder:
            continue
        grouped[str(row.get("distance", "?"))].append(
            (float(row["auc"]), float(row["eer"]), float(row["tar@far0.001"]))
        )
    if not grouped:
        print(f"no verification rows for {embedder} in the reference results")
        return
    print("distance | mean AUC | mean EER | mean TAR@FAR=0.1%")
    for distance in sorted(grouped, key=lambda value: (len(value), value)):
        values = grouped[distance]
        auc = sum(item[0] for item in values) / len(values)
        eer = sum(item[1] for item in values) / len(values)
        tar = sum(item[2] for item in values) / len(values)
        print(f"  {distance:>3}    |  {auc:.4f}  |  {eer:6.2%}  |  {tar:.2%}")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default=load_settings().active_embedder)
    args = parser.parse_args()
    verification_summary(args.embedder)


if __name__ == "__main__":
    _main()
