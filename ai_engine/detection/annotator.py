"""
Frame annotation.

Pure drawing logic: takes a frame and a list of detections, returns an
annotated copy. Deliberately has minimal knowledge of YOLO, video I/O,
or settings beyond simple visual constants — keeping detection logic
and rendering logic separate.

Two independent, composable pieces of drawing live here:

- `draw_detections()` — boxes plus a compact "Class #ID / confidence"
  label. When a detection carries a `track_id` (tracking enabled),
  each track gets a stable, distinct color and a two-line label
  (e.g. "Person #12" / "91%"); otherwise it falls back to the
  simpler detection-only look (no ID line) from before tracking
  existed.
- `draw_trajectories()` — an optional, lightweight fading motion
  trail behind each currently-active track, built entirely from
  positions already recorded by the existing `TrajectoryStore` (see
  `ai_engine/tracking/trajectory_store.py`) — no new bookkeeping is
  introduced here, this module only reads it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ai_engine.detection.schemas import Detection
from config.settings import settings

if TYPE_CHECKING:
    from ai_engine.tracking.schemas import Trajectory

_DEFAULT_BOX_COLOR = (86, 191, 86)  # BGR soft green, used when there is no track_id
_TEXT_COLOR = (255, 255, 255)
_FONT = cv2.FONT_HERSHEY_DUPLEX  # cleaner and more legible than SIMPLEX at small sizes
_LABEL_PADDING_X = 6
_LABEL_PADDING_Y = 4
_LABEL_LINE_GAP = 3
_TRAIL_THICKNESS = 2
_TRAIL_MIN_INTENSITY = 0.25  # oldest trail segment is drawn at 25% color intensity

# A refined, muted 10-color palette — visually distinct without being
# neon, so overlays stay legible over real camera footage. The same
# track_id always maps to the same color for the whole run, and
# `draw_trajectories()` reuses the exact same mapping so a track's box
# and its trail always match.
_TRACK_COLOR_PALETTE: list[tuple[int, int, int]] = [
    (219, 152, 52),   # steel blue
    (66, 84, 235),    # coral red
    (100, 191, 92),   # leaf green
    (196, 138, 227),  # orchid
    (66, 173, 244),   # amber
    (196, 114, 68),   # denim
    (110, 214, 214),  # sand teal
    (167, 121, 249),  # violet
    (92, 179, 179),   # olive teal
    (144, 98, 227),   # magenta-violet
]


def _color_for_track(track_id: int) -> tuple[int, int, int]:
    return _TRACK_COLOR_PALETTE[track_id % len(_TRACK_COLOR_PALETTE)]


def _label_lines(detection: Detection) -> list[str]:
    class_label = detection.class_name.capitalize()
    confidence_pct = f"{detection.confidence * 100:.0f}%"

    if detection.track_id is not None:
        return [f"{class_label} #{detection.track_id}", confidence_pct]
    return [f"{class_label} {confidence_pct}"]


def _draw_label(
    frame: np.ndarray,
    anchor: tuple[int, int],
    lines: list[str],
    color: tuple[int, int, int],
    font_scale: float,
) -> None:
    """Draws a compact filled label block anchored above `anchor` (a box's top-left corner)."""
    sizes = [cv2.getTextSize(line, _FONT, font_scale, 1)[0] for line in lines]
    text_width = max(width for width, _ in sizes)
    line_height = max(height for _, height in sizes)
    block_width = text_width + _LABEL_PADDING_X * 2
    block_height = (
        line_height * len(lines) + _LABEL_LINE_GAP * (len(lines) - 1) + _LABEL_PADDING_Y * 2
    )

    x, y = anchor
    top = max(y - block_height, 0)

    cv2.rectangle(
        frame, (x, top), (x + block_width, top + block_height), color, thickness=-1, lineType=cv2.LINE_AA
    )

    text_y = top + _LABEL_PADDING_Y + line_height
    for line in lines:
        cv2.putText(frame, line, (x + _LABEL_PADDING_X, text_y), _FONT, font_scale, _TEXT_COLOR, 1, cv2.LINE_AA)
        text_y += line_height + _LABEL_LINE_GAP


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Returns a copy of `frame` with clean bounding boxes and ID/confidence labels drawn."""
    annotated = frame.copy()
    thickness = settings.annotation.box_thickness
    font_scale = settings.annotation.font_scale

    for detection in detections:
        bbox = detection.bbox
        top_left = (int(bbox.x1), int(bbox.y1))
        bottom_right = (int(bbox.x2), int(bbox.y2))

        color = (
            _color_for_track(detection.track_id)
            if detection.track_id is not None
            else _DEFAULT_BOX_COLOR
        )

        cv2.rectangle(annotated, top_left, bottom_right, color, thickness, lineType=cv2.LINE_AA)
        _draw_label(annotated, top_left, _label_lines(detection), color, font_scale)

    return annotated


def _fade_color(color: tuple[int, int, int], intensity: float) -> tuple[int, int, int]:
    return tuple(int(channel * intensity) for channel in color)


def draw_trajectories(
    frame: np.ndarray,
    trajectories: dict[int, "Trajectory"],
    active_track_ids: set[int],
    trail_length: int,
) -> np.ndarray:
    """
    Draws a short, fading motion trail behind each currently-active
    track, reading straight from whatever history `TrajectoryStore`
    has already accumulated.

    Kept extremely lightweight on purpose: a handful of `cv2.line`
    calls per active track (bounded by `trail_length`), no per-pixel
    alpha blending and no extra full-frame copy — the "fade" is a
    cheap per-segment color intensity interpolation instead, which is
    why this is close to zero additional FPS cost even with many
    simultaneous tracks.

    Mutates and returns `frame` in place (does not copy) — callers
    that need the original frame preserved should pass a copy, or
    rely on `draw_detections()` (which does copy) running afterwards
    in the usual detect -> trails -> boxes pipeline order.
    """
    if trail_length <= 0 or not active_track_ids:
        return frame

    for track_id in active_track_ids:
        trajectory = trajectories.get(track_id)
        if trajectory is None or len(trajectory.points) < 2:
            continue

        points = trajectory.points[-trail_length:]
        color = _color_for_track(track_id)
        segment_count = len(points) - 1

        for i in range(segment_count):
            # 0 at the oldest segment, 1 at the newest -> older segments
            # fade toward _TRAIL_MIN_INTENSITY instead of disappearing outright.
            progress = (i + 1) / segment_count
            intensity = _TRAIL_MIN_INTENSITY + (1 - _TRAIL_MIN_INTENSITY) * progress
            faded_color = _fade_color(color, intensity)

            start = (int(points[i].x), int(points[i].y))
            end = (int(points[i + 1].x), int(points[i + 1].y))
            cv2.line(frame, start, end, faded_color, thickness=_TRAIL_THICKNESS, lineType=cv2.LINE_AA)

    return frame
