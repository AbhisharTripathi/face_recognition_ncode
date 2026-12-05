"""ONNX Runtime embedding adapters. Input is the aligned crop in the spec's colour order."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.vision.spec import ModelSpec
from app.vision.detector import ModelFileMissingError, UnsupportedModelError


class EmbedderError(RuntimeError):
    """Model output is unusable (wrong dim, non-finite, etc.)."""


class Embedder(Protocol):
    name: str
    input_size: int
    dim: int

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray: ...  # L2-normalized float32


class OnnxEmbedder:
    """Any single-input ONNX embedding network with an NCHW float blob."""

    def __init__(self, spec: ModelSpec, model_dir: Path, threads: int = 4) -> None:
        import onnxruntime as ort

        self.spec = spec
        self.name = spec.name
        self.input_size = spec.input_size
        self.dim = spec.dim
        self.colour_order = spec.colour_order
        self.model_path = Path(model_dir) / spec.weights_file
        if not self.model_path.is_file():
            raise ModelFileMissingError(
                f"{spec.name}: model file not found at {self.model_path}. "
                "Run client_side/scripts/copy_models.py first."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._output_name = self._session.get_outputs()[0].name

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]

    def embed(self, aligned_rgb: np.ndarray) -> np.ndarray:
        if not isinstance(aligned_rgb, np.ndarray) or aligned_rgb.ndim != 3 or aligned_rgb.shape[2] != 3:
            raise EmbedderError("aligned crop must be a 3-channel image")
        image = aligned_rgb
        if image.shape[:2] != (self.input_size, self.input_size):
            image = cv2.resize(image, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        blob = (image.astype(np.float32) - self.spec.mean) / self.spec.std
        # HWC -> CHW is a transposed view; ONNX needs a real contiguous buffer.
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        output = self._session.run([self._output_name], {self._input_name: blob})[0]
        vector = np.asarray(output, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            raise EmbedderError(f"{self.name}: expected {self.dim} dims, got {vector.shape[0]}")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise EmbedderError(f"{self.name}: embedding has invalid norm {norm}")
        vector = vector / norm  # cosine similarity is then a plain dot product
        if not np.all(np.isfinite(vector)) or not np.isclose(float(np.linalg.norm(vector)), 1.0):
            raise EmbedderError(f"{self.name}: embedding is not unit length after normalization")
        return np.ascontiguousarray(vector, dtype=np.float32)


def get_embedder(spec: ModelSpec, model_dir: Path, threads: int = 4) -> Embedder:
    from app.vision.registry import SUPPORTED_EMBEDDERS

    if spec.name not in SUPPORTED_EMBEDDERS:
        raise UnsupportedModelError(
            f"embedder {spec.name} ({spec.kind}) has no adapter; "
            f"supported: {', '.join(sorted(SUPPORTED_EMBEDDERS))}"
        )
    return OnnxEmbedder(spec, model_dir, threads=threads)
