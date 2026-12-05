"""Pure helpers for the live webcam overlay (no Tk dependency, easy to test)."""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

KNOWN_COLOUR = (0, 180, 0)     # BGR green
UNKNOWN_COLOUR = (0, 0, 220)   # BGR red


def format_overlay_label(
    decision: str,
    *,
    name: str | None = None,
    student_id: str | None = None,
    similarity: float | None = None,
) -> str:
    """UNKNOWN for rejects; student id + name + similarity for accepted identities."""
    if str(decision).lower() != "known":
        return "UNKNOWN"
    parts = [value for value in (student_id, name) if value]
    label = " ".join(str(part) for part in parts) if parts else "KNOWN"
    if similarity is not None:
        label += f" ({float(similarity):.2f})"
    return label


def draw_top1_overlay(
    frame_bgr: np.ndarray,
    box: Sequence[float] | None,
    label: str,
    *,
    known: bool,
) -> np.ndarray:
    """Draw the top-1 rectangle and a readable name label onto ``frame_bgr`` in place."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise ValueError("frame must be a BGR numpy array")
    if box is None or len(box) != 4:
        return frame_bgr
    height, width = frame_bgr.shape[:2]
    if height == 0 or width == 0:
        return frame_bgr

    x1, y1, x2, y2 = (int(round(float(value))) for value in box)
    x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
    y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
    colour = KNOWN_COLOUR if known else UNKNOWN_COLOUR
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), colour, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    top = y1 - text_height - baseline - 6
    if top < 0:
        top = min(height - text_height - baseline - 6, y2 + 4)
    top = max(0, top)
    right = min(width - 1, x1 + text_width + 6)
    bottom = min(height - 1, top + text_height + baseline + 4)
    cv2.rectangle(frame_bgr, (x1, top), (right, bottom), colour, -1)
    cv2.putText(
        frame_bgr, label, (x1 + 3, top + text_height + 2),
        font, scale, (255, 255, 255), thickness, cv2.LINE_AA,
    )
    return frame_bgr


def fit_frame_to_box(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox the *entire* frame into ``width x height`` without cropping or stretching.

    The returned BGR array is exactly ``(height, width, 3)``; black bars pad the shorter axis.
    """
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise ValueError("frame must be a BGR numpy array")
    if frame_bgr.shape[0] == 0 or frame_bgr.shape[1] == 0:
        raise ValueError("empty frame")
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid target size: {width}x{height}")

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    fitted = ImageOps.contain(image, (width, height), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
