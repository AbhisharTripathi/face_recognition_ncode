"""5-point similarity alignment to the canonical ArcFace template.

Alignment lives outside the model: every embedder receives the same deterministic
112x112 (or scaled) crop, derived only from detector landmarks.
"""
from __future__ import annotations

import cv2
import numpy as np

ARCFACE_5PT = np.array(
    [
        [38.2946, 51.6963],  # image-left eye
        [73.5318, 51.5014],  # image-right eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float64,
)


class AlignmentError(ValueError):
    """Landmarks cannot define a stable similarity transform."""


def template(size: int = 112) -> np.ndarray:
    return ARCFACE_5PT * (float(size) / 112.0)


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama 2-D similarity transform (no reflection); returns a 2x3 affine matrix."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise AlignmentError(f"bad point arrays: {src.shape} vs {dst.shape}")
    n = src.shape[0]
    if n < 2:
        raise AlignmentError("at least two landmarks are required")
    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    sigma_src = float((src_c**2).sum()) / n
    if sigma_src <= 1e-12:
        raise AlignmentError("degenerate landmarks: all source points coincide")
    cov = (dst_c.T @ src_c) / n
    u, s, vt = np.linalg.svd(cov)
    if np.linalg.det(u @ vt) < 0:  # no reflections
        u[:, -1] *= -1
    rot = u @ vt
    scale = float(s.sum()) / sigma_src
    trans = mu_dst - scale * (rot @ mu_src)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rot
    matrix[:, 2] = trans
    return matrix


def align_face(bgr: np.ndarray, landmarks5: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp ``bgr`` so five detector landmarks land on the canonical template."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise AlignmentError("frame must be a BGR image with 3 channels")
    points = np.asarray(landmarks5, dtype=np.float64)
    if points.shape != (5, 2) or not np.all(np.isfinite(points)):
        raise AlignmentError(f"expected 5 finite landmarks, got shape {points.shape}")
    interocular = float(np.linalg.norm(points[1] - points[0]))
    if interocular < 2.0:
        raise AlignmentError(f"interocular distance too small: {interocular:.2f}")
    matrix = estimate_similarity(points, template(size))
    return cv2.warpAffine(
        bgr, matrix, (int(size), int(size)),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
