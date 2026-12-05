"""Smoke gate before switching detectors/embedders (channel order is a silent failure).

Usage: python client_side/scripts/verify_model.py --image path/to/frame.jpg
Checks that the local pipeline produces the configured dim/signature and a unit vector.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.config import load_client_settings  # noqa: E402
from app.pipeline import Pipeline  # noqa: E402
from app.vision.registry import get_embedder_spec  # noqa: E402

DEFAULT_IMAGE = Path(
    r"C:\Users\dell\Desktop\cvfr_dataset\archive\SCface_database"
    r"\mugshot_frontal_cropped_all\001_frontal.JPG"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--detector", default=None)
    parser.add_argument("--embedder", default=None)
    args = parser.parse_args()

    settings = load_client_settings()
    path = Path(args.image)
    if not path.is_file():
        raise SystemExit(f"--image not found: {path}; supply a real face frame")
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"could not read frame: {path}")

    pipeline = Pipeline(settings)
    try:
        result = pipeline.infer_frame(
            frame, detector_id=args.detector, embedder_id=args.embedder
        )
    finally:
        pipeline.close()

    spec = get_embedder_spec(result.model_id)
    norm = float(np.linalg.norm(result.embedding))
    print(f"detector:  {result.detector_id} (score={result.detection.score:.3f})")
    print(f"embedder:  {result.model_id} ({spec.kind})")
    print(f"colour:    {spec.colour_order}  training set: {spec.training_set}")
    print(f"dim:       {result.dim} (expected {settings.expected_dim})")
    print(f"signature: {result.preprocess_signature}")
    print(f"norm:      {norm:.6f}")
    print(f"latency:   {result.latency_ms:.1f} ms (this kiosk, not the benchmark CPU)")
    print(f"crop:      {result.aligned_crop_bgr.shape}")

    problems = []
    if result.dim != settings.expected_dim:
        problems.append(f"dim mismatch: {result.dim} != {settings.expected_dim}")
    if result.preprocess_signature != settings.preprocess_signature:
        problems.append(
            f"signature mismatch: {result.preprocess_signature} != {settings.preprocess_signature}"
        )
    if not np.isclose(norm, 1.0):
        problems.append(f"embedding is not L2-normalized: {norm}")
    if problems:
        raise SystemExit("verify-model FAILED: " + "; ".join(problems))
    print("verify-model gate passed")


if __name__ == "__main__":
    main()
