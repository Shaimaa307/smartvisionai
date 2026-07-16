"""
Detection result schemas.

Plain, serializable data structures returned by every detector and by
the video processor. Using Pydantic models (not raw dicts/tuples)
means these can be logged, unit-tested, and later returned directly
from a FastAPI endpoint in Phase 9 without any translation layer.

Nothing in this module imports OpenCV, Ultralytics, or FastAPI — it is
pure data.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Pixel-space bounding box, top-left/bottom-right convention."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2


class Detection(BaseModel):
    """A single detected object in a single frame."""

    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = None  # populated starting Phase 4 (tracking)


class FrameDetectionResult(BaseModel):
    """All detections found in a single video frame."""

    frame_index: int
    timestamp_seconds: float
    detections: list[Detection]

    @property
    def detection_count(self) -> int:
        return len(self.detections)


class VideoProcessingResult(BaseModel):
    """Aggregate result of processing an entire video source."""

    source: str
    output_video_path: str | None
    total_frames_processed: int
    frames_with_detections: int
    total_detections: int
    average_confidence: float
    processing_time_seconds: float
    average_fps: float
    frame_results: list[FrameDetectionResult]
