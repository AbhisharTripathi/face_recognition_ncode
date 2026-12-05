"""In-process inference: frame in, embedding + aligned crop out.

Stateless with respect to identity: no gallery, tenant or JWT lives here.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

import cv2
import numpy as np

from app.config import ClientSettings
from app.vision.align import align_face
from app.vision.detector import Detection, FaceDetector
from app.vision.embedder import Embedder
from app.vision.registry import get_detector_spec, get_embedder_spec


class PipelineError(Exception):
    status_code = 422


class FrameError(PipelineError):
    """Unreadable or malformed frame."""


class NoFaceError(PipelineError):
    """Detector found no face. Never fall back to a gallery identity."""


class ModelNotReadyError(PipelineError):
    status_code = 503


@dataclass
class InferResult:
    model_id: str
    dim: int
    preprocess_signature: str
    embedding: np.ndarray
    embedding_sha256: str
    aligned_crop_bgr: np.ndarray
    detection: Detection
    detector_id: str
    latency_ms: float


class Pipeline:
    def __init__(
        self,
        settings: ClientSettings,
        detector: FaceDetector | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self.settings = settings
        self._detector = detector
        self._embedder = embedder
        self._detector_id = detector.name if detector is not None else None
        self._embedder_id = embedder.name if embedder is not None else None

    @property
    def is_loaded(self) -> bool:
        return self._detector is not None and self._embedder is not None

    def close(self) -> None:
        for model in (self._detector, self._embedder):
            close = getattr(model, "close", None)
            if close is not None:
                close()
        self._detector = None
        self._embedder = None
        self._detector_id = None
        self._embedder_id = None

    def infer_frame(
        self,
        bgr: np.ndarray,
        detector_id: str | None = None,
        embedder_id: str | None = None,
        short_side: int | None = None,
    ) -> InferResult:
        started = time.perf_counter()
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise FrameError("frame must be a BGR numpy array with 3 channels")
        if bgr.shape[0] == 0 or bgr.shape[1] == 0:
            raise FrameError("empty frame")
        detector_key = detector_id or self.settings.detector_id
        embedder_key = embedder_id or self.settings.embedder_id
        detector, embedder = self._models(detector_key, embedder_key)

        detections = detector.detect(bgr, short_side or self.settings.short_side)
        if not detections:
            raise NoFaceError("no face detected in frame")
        top = max(detections, key=lambda item: item.score)  # top-1 by detector confidence

        crop_bgr = align_face(bgr, top.landmarks, embedder.input_size)
        if getattr(embedder, "colour_order", "RGB") == "RGB":
            crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        else:
            crop = crop_bgr  # AdaFace / MagFace expect BGR
        vector = embedder.embed(crop)
        if vector.dtype != np.float32 or vector.shape != (embedder.dim,):
            raise ModelNotReadyError(
                f"embedder returned {vector.dtype} with shape {vector.shape}"
            )
        digest = hashlib.sha256(np.ascontiguousarray(vector, dtype="<f4").tobytes()).hexdigest()
        spec = get_embedder_spec(embedder_key)
        return InferResult(
            model_id=embedder_key,
            dim=spec.dim,
            preprocess_signature=spec.preprocess_signature,
            embedding=vector,
            embedding_sha256=digest,
            aligned_crop_bgr=crop_bgr,
            detection=top,
            detector_id=detector_key,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )

    def _models(self, detector_id: str, embedder_id: str) -> tuple[FaceDetector, Embedder]:
        from app.vision.detector import get_detector
        from app.vision.embedder import get_embedder

        if self._detector is None or self._detector_id != detector_id:
            try:
                self._detector = get_detector(
                    get_detector_spec(detector_id), self.settings.model_dir, self.settings.onnx_threads
                )
                self._detector_id = detector_id
            except Exception as exc:
                raise ModelNotReadyError(str(exc)) from exc
        if self._embedder is None or self._embedder_id != embedder_id:
            try:
                self._embedder = get_embedder(
                    get_embedder_spec(embedder_id), self.settings.model_dir, self.settings.onnx_threads
                )
                self._embedder_id = embedder_id
            except Exception as exc:
                raise ModelNotReadyError(str(exc)) from exc
        return self._detector, self._embedder
