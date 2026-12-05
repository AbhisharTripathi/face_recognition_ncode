"""Registry keys for the client-side local inference service.

Only the SCRFD ONNX detectors and the two InsightFace ONNX embedders have adapters
today; the remaining rows are declared so the API can report them as unsupported
instead of silently falling back.
"""
from __future__ import annotations

from pathlib import Path

from app.vision.spec import DetectorSpec, ModelSpec


class UnknownModelError(Exception):
    """Requested registry key does not exist."""


DETECTORS: dict[str, DetectorSpec] = {
    "scrfd_500m": DetectorSpec(
        name="scrfd_500m", kind="scrfd", weights_file="det_500m.onnx",
        source="InsightFace buffalo_s / det_500m.onnx",
        licence="InsightFace (non-commercial research)",
        notes="default; 5-point landmarks, ~11 ms on the reference CPU",
    ),
    "scrfd_10g": DetectorSpec(
        name="scrfd_10g", kind="scrfd", weights_file="det_10g.onnx",
        source="InsightFace buffalo_l / det_10g.onnx",
        licence="InsightFace (non-commercial research)",
        notes="heavier variant, best d1 coverage",
    ),
    "blazeface": DetectorSpec(
        name="blazeface", kind="mediapipe", weights_file="blaze_face_short_range.tflite",
        source="MediaPipe Tasks BlazeFace short-range", licence="Apache-2.0",
        notes="fast but poor landmarks (NME 16.9%)", multiple=1,
    ),
    "yunet": DetectorSpec(
        name="yunet", kind="opencv_zoo", weights_file="face_detection_yunet_2023mar.onnx",
        source="OpenCV Zoo YuNet 2023mar", licence="Apache-2.0",
        notes="lower d1 coverage", multiple=1,
    ),
    "mtcnn": DetectorSpec(
        name="mtcnn", kind="torch", weights_file="facenet-pytorch P/R/O-Net",
        source="facenet-pytorch", licence="MIT", notes="slow on client CPU", multiple=1,
    ),
}

EMBEDDERS: dict[str, ModelSpec] = {
    "arcface_buffalo_l": ModelSpec(
        name="arcface_buffalo_l", kind="onnx", input_size=112, dim=512,
        colour_order="RGB", mean=127.5, std=127.5, weights_file="w600k_r50.onnx",
        training_set="WebFace600K", licence="InsightFace (non-commercial research)",
        preprocess_signature="arcface_112_rgb_mean127.5_std127.5_v1",
        notes="ResNet-50 default; do not feed BGR",
    ),
    "arcface_w600k_mbf": ModelSpec(
        name="arcface_w600k_mbf", kind="onnx", input_size=112, dim=512,
        colour_order="RGB", mean=127.5, std=127.5, weights_file="w600k_mbf.onnx",
        training_set="WebFace600K", licence="InsightFace (non-commercial research)",
        preprocess_signature="arcface_mbf_112_rgb_mean127.5_std127.5_v1",
        notes="MobileFaceNet, fast",
    ),
    "adaface_ir101": ModelSpec(
        name="adaface_ir101", kind="torchscript", input_size=112, dim=512,
        colour_order="BGR", mean=127.5, std=127.5, weights_file="facetorch_adaface_ir101.pt",
        training_set="WebFace12M", licence="see source project",
        preprocess_signature="adaface_112_bgr_mean127.5_std127.5_v1",
        notes="best d1 AUC; BGR channel order",
    ),
    "magface_ir101": ModelSpec(
        name="magface_ir101", kind="torchscript", input_size=112, dim=512,
        colour_order="BGR", mean=127.5, std=127.5, weights_file="facetorch_magface_ir101.pt",
        training_set="MS1MV2", licence="see source project",
        preprocess_signature="magface_112_bgr_mean127.5_std127.5_v1",
        notes="feature norm degrades at d1; BGR channel order",
    ),
    "facenet_vggface2": ModelSpec(
        name="facenet_vggface2", kind="torch", input_size=160, dim=512,
        colour_order="RGB", mean=127.5, std=127.5, weights_file="facenet_vggface2.pt",
        training_set="VGGFace2", licence="see source project",
        preprocess_signature="facenet_160_rgb_mean127.5_std127.5_v1",
    ),
    "facenet_casia": ModelSpec(
        name="facenet_casia", kind="torch", input_size=160, dim=512,
        colour_order="RGB", mean=127.5, std=127.5, weights_file="facenet_casia.pt",
        training_set="CASIA-WebFace", licence="see source project",
        preprocess_signature="facenet_casia_160_rgb_mean127.5_std127.5_v1",
    ),
}

SUPPORTED_DETECTORS = {"scrfd_500m", "scrfd_10g"}
SUPPORTED_EMBEDDERS = {"arcface_buffalo_l", "arcface_w600k_mbf"}


def get_detector_spec(key: str) -> DetectorSpec:
    try:
        return DETECTORS[key]
    except KeyError as exc:
        raise UnknownModelError(f"unknown detector: {key}") from exc


def get_embedder_spec(key: str) -> ModelSpec:
    try:
        return EMBEDDERS[key]
    except KeyError as exc:
        raise UnknownModelError(f"unknown embedder: {key}") from exc


def models_payload(
    model_dir: Path,
    *,
    threshold: float = 0.42,
    short_side: int = 320,
    detector_id: str = "scrfd_500m",
    embedder_id: str = "arcface_buffalo_l",
) -> dict[str, object]:
    """Informational model catalogue for the loopback API (backend is authoritative)."""
    embedder = get_embedder_spec(embedder_id)
    return {
        "detectors": [
            {
                **spec.__dict__,
                "supported": spec.name in SUPPORTED_DETECTORS,
                "weights_present": (model_dir / spec.weights_file).is_file(),
            }
            for spec in DETECTORS.values()
        ],
        "embedders": [
            {
                **spec.as_dict(),
                "supported": spec.name in SUPPORTED_EMBEDDERS,
                "weights_present": (model_dir / spec.weights_file).is_file(),
            }
            for spec in EMBEDDERS.values()
        ],
        "dim": embedder.dim,
        "preprocess_signature": embedder.preprocess_signature,
        "short_side": short_side,
        "threshold": threshold,
    }
