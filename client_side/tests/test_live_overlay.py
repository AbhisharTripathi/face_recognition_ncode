"""Tests for the pure webcam overlay helpers (no Tk or camera required)."""
from __future__ import annotations

import numpy as np

from ui.live_overlay import (
    KNOWN_COLOUR,
    UNKNOWN_COLOUR,
    draw_top1_overlay,
    fit_frame_to_box,
    format_overlay_label,
)


def test_format_overlay_label():
    assert format_overlay_label("unknown", name="Aarav") == "UNKNOWN"
    assert (
        format_overlay_label("known", student_id="SUTRAM-001", name="Aarav", similarity=0.834)
        == "SUTRAM-001 Aarav (0.83)"
    )
    assert format_overlay_label("known") == "KNOWN"


def test_draw_unknown_box_is_red():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    draw_top1_overlay(frame, (10, 20, 80, 90), "UNKNOWN", known=False)
    assert tuple(int(value) for value in frame[20, 10]) == UNKNOWN_COLOUR
    assert np.any(np.all(frame == UNKNOWN_COLOUR, axis=2))


def test_draw_known_box_is_green_and_label_is_present():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    draw_top1_overlay(frame, (30, 40, 100, 100), "SUTRAM-001 Aarav (0.95)", known=True)
    assert tuple(int(value) for value in frame[40, 30]) == KNOWN_COLOUR
    assert np.any(np.all(frame == (255, 255, 255), axis=2))  # anti-aliased text pixels


def test_no_box_leaves_frame_untouched():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    result = draw_top1_overlay(frame, None, "UNKNOWN", known=False)
    assert result is frame
    assert not np.any(frame)


def test_out_of_bounds_box_is_clamped():
    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    draw_top1_overlay(frame, (-20, -20, 999, 999), "UNKNOWN", known=False)
    assert tuple(int(value) for value in frame[0, 0]) == UNKNOWN_COLOUR


def test_fit_frame_to_box_letterboxes_wide_frame():
    frame = np.full((60, 120, 3), 255, dtype=np.uint8)  # 2:1 white frame
    fitted = fit_frame_to_box(frame, 100, 100)
    assert fitted.shape == (100, 100, 3)
    # Scaled to 100x50 and centred: black bars above/below, full width preserved.
    assert np.all(fitted[:20] == 0)
    assert np.all(fitted[80:] == 0)
    assert np.all(fitted[35:65] == 255)


def test_fit_frame_to_box_pillarboxes_tall_frame():
    frame = np.full((120, 60, 3), 255, dtype=np.uint8)  # 1:2 white frame
    fitted = fit_frame_to_box(frame, 100, 100)
    assert fitted.shape == (100, 100, 3)
    assert np.all(fitted[:, :20] == 0)
    assert np.all(fitted[:, 80:] == 0)
    assert np.all(fitted[:, 35:65] == 255)


def test_fit_frame_to_box_rejects_invalid_sizes():
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    try:
        fit_frame_to_box(frame, 0, 100)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for zero-width target")
