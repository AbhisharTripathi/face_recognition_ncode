"""SCRFD detection via ONNX Runtime CPU, decoded without the insightface package."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from app.vision.spec import DetectorSpec

STRIDES = (8, 16, 32)
ANCHORS_PER_LOCATION = 2


class ModelFileMissingError(Exception):
    """The required ONNX file is not installed on this kiosk."""


class UnsupportedModelError(Exception):
    """Registry entry has no adapter in this client build."""


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original image coords
    landmarks: np.ndarray                    # 5 points: left eye, right eye, nose, mouth corners
    score: float


class FaceDetector(Protocol):
    name: str

    def detect(self, bgr: np.ndarray, short_side: int = 320) -> list[Detection]: ...


def resize_image(
    image_bgr: np.ndarray, short_side: int, multiple: int = 32
) -> tuple[np.ndarray, float, float]:
    height, width = image_bgr.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("empty image")
    scale = float(short_side) / float(min(height, width))
    new_w = max(multiple, int(np.ceil(width * scale / multiple)) * multiple)
    new_h = max(multiple, int(np.ceil(height * scale / multiple)) * multiple)
    if (new_w, new_h) == (width, height):
        return image_bgr, 1.0, 1.0
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=interpolation), new_w / width, new_h / height


def _anchor_centres(feature_w: int, feature_h: int, stride: int) -> np.ndarray:
    ys, xs = np.mgrid[0:feature_h, 0:feature_w]
    centres = np.stack([xs, ys], axis=-1).astype(np.float64).reshape(-1, 2) * stride
    return np.repeat(centres, ANCHORS_PER_LOCATION, axis=0)


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    return np.stack(
        [
            points[:, 0] - distance[:, 0],
            points[:, 1] - distance[:, 1],
            points[:, 0] + distance[:, 2],
            points[:, 1] + distance[:, 3],
        ],
        axis=1,
    )


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    stacked = []
    for index in range(0, distance.shape[1], 2):
        stacked.append(points[:, 0] + distance[:, index])
        stacked.append(points[:, 1] + distance[:, index + 1])
    return np.stack(stacked, axis=1).reshape(-1, 5, 2)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Standard IoU NMS with a deterministic score-descending order."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        rest = order[1:]
        current = boxes[index]
        other = boxes[rest]
        x1 = np.maximum(current[0], other[:, 0])
        y1 = np.maximum(current[1], other[:, 1])
        x2 = np.minimum(current[2], other[:, 2])
        y2 = np.minimum(current[3], other[:, 3])
        intersection = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        area_current = max(0.0, current[2] - current[0]) * max(0.0, current[3] - current[1])
        area_other = np.maximum(0.0, other[:, 2] - other[:, 0]) * np.maximum(
            0.0, other[:, 3] - other[:, 1]
        )
        union = area_current + area_other - intersection
        iou = np.where(union > 0, intersection / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= threshold]
    return keep


class ScrfdDetector:
    """InsightFace det_500m / det_10g on ONNX Runtime, CPU only."""

    def __init__(
        self,
        spec: DetectorSpec,
        model_dir: Path,
        threads: int = 4,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        max_faces: int = 32,
    ) -> None:
        import onnxruntime as ort

        self.name = spec.name
        self.spec = spec
        self.model_path = Path(model_dir) / spec.weights_file
        if not self.model_path.is_file():
            raise ModelFileMissingError(
                f"{spec.name}: model file not found at {self.model_path}. "
                "Run client_side/scripts/copy_models.py first."
            )
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_faces = max_faces
        ort.set_default_logger_severity(3)  # dynamic shapes produce harmless warnings
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        outputs = self._session.get_outputs()
        if len(outputs) != 9:
            raise RuntimeError(f"{self.model_path.name}: expected 9 outputs, got {len(outputs)}")
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [output.name for output in outputs]

    def close(self) -> None:
        self._session = None  # type: ignore[assignment]

    def detect(self, bgr: np.ndarray, short_side: int = 320) -> list[Detection]:
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError("frame must be a BGR image with 3 channels")
        if bgr.shape[0] == 0 or bgr.shape[1] == 0:
            raise ValueError("empty frame")
        resized, sx, sy = resize_image(bgr, short_side, multiple=self.spec.multiple)
        height, width = resized.shape[:2]
        blob = (resized[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        outputs = self._session.run(self._output_names, {self._input_name: blob})
        detections = self._decode(outputs, width, height)

        scale = np.array([sx, sy, sx, sy], dtype=np.float64)
        for detection in detections:
            detection.box = tuple(np.asarray(detection.box) / scale)  # type: ignore[assignment]
            detection.landmarks = detection.landmarks / np.array([sx, sy], dtype=np.float64)
        return self._finalise(detections, bgr.shape)

    def _decode(self, outputs: list[np.ndarray], width: int, height: int) -> list[Detection]:
        boxes: list[np.ndarray] = []
        scores: list[np.ndarray] = []
        landmarks: list[np.ndarray] = []
        for index, stride in enumerate(STRIDES):
            feature_h, feature_w = height // stride, width // stride
            expected = feature_h * feature_w * ANCHORS_PER_LOCATION
            score = np.asarray(outputs[index], dtype=np.float64).reshape(-1)
            if score.shape[0] != expected:
                raise RuntimeError(
                    f"{self.name}: score tensor {index} has {score.shape[0]} rows, "
                    f"expected {expected} for {feature_w}x{feature_h} at stride {stride}"
                )
            if score.size and float(score.max()) > 1.0:  # guard raw-logit exports
                score = 1.0 / (1.0 + np.exp(-score))
            keep = np.where(score >= self.score_threshold)[0]
            if keep.size == 0:
                continue
            centres = _anchor_centres(feature_w, feature_h, stride)
            box = np.asarray(outputs[3 + index], dtype=np.float64).reshape(-1, 4) * stride
            kps = np.asarray(outputs[6 + index], dtype=np.float64).reshape(-1, 10) * stride
            boxes.append(_distance2bbox(centres[keep], box[keep]))
            scores.append(score[keep])
            landmarks.append(_distance2kps(centres[keep], kps[keep]))
        if not boxes:
            return []
        all_boxes = np.concatenate(boxes, axis=0)
        all_scores = np.concatenate(scores, axis=0)
        all_kps = np.concatenate(landmarks, axis=0)
        return [
            Detection(
                box=tuple(float(value) for value in all_boxes[index]),  # type: ignore[arg-type]
                landmarks=all_kps[index],
                score=float(all_scores[index]),
            )
            for index in nms(all_boxes, all_scores, self.nms_threshold)
        ]

    def _finalise(self, detections: list[Detection], image_shape: tuple[int, ...]) -> list[Detection]:
        height, width = image_shape[:2]
        kept: list[Detection] = []
        for detection in detections:
            x1, y1, x2, y2 = (float(value) for value in detection.box)
            x1, x2 = float(np.clip(x1, 0, width - 1)), float(np.clip(x2, 0, width - 1))
            y1, y2 = float(np.clip(y1, 0, height - 1)), float(np.clip(y2, 0, height - 1))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            detection.box = (x1, y1, x2, y2)
            kept.append(detection)
        kept.sort(key=lambda item: -item.score)  # top-1 by detector confidence
        return kept[: self.max_faces]


def get_detector(spec: DetectorSpec, model_dir: Path, threads: int = 4) -> FaceDetector:
    from app.vision.registry import SUPPORTED_DETECTORS

    if spec.name not in SUPPORTED_DETECTORS:
        raise UnsupportedModelError(
            f"detector {spec.name} ({spec.kind}) has no adapter; "
            f"supported: {', '.join(sorted(SUPPORTED_DETECTORS))}"
        )
    return ScrfdDetector(spec, model_dir, threads=threads)
