"""
Tests for VideoProcessor with an AnalyticsEngine wired in.

Reuses the same MovingPersonDetector/synthetic-video approach as
test_video_processor_tracking.py, adding an AnalyticsEngine on top to
prove the analytics layer receives tracked detections end-to-end
without affecting the existing detection/tracking behavior.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker
from ai_engine.video_processor import VideoProcessor
from analytics.engine import AnalyticsEngine
from analytics.schemas import CountingLine, Zone

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
FRAME_COUNT = 10


class MovingPersonDetector(BaseDetector):
    """Reports one 'person' detection per frame, moving steadily rightward."""

    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        step = int(frame.mean() // 10)
        x = 10 + step * 8
        return [
            Detection(
                class_name="person",
                confidence=0.85,
                bbox=BoundingBox(x1=x, y1=20, x2=x + 30, y2=140),
            )
        ]


@pytest.fixture()
def synthetic_moving_video(tmp_path: Path) -> Path:
    video_path = tmp_path / "moving_person.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    for i in range(FRAME_COUNT):
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), fill_value=i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path


def test_processing_without_analytics_does_not_require_one(
    tmp_path: Path, synthetic_moving_video: Path
) -> None:
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        output_dir=tmp_path / "outputs",
    )

    result = processor.process(synthetic_moving_video, output_filename="tracked.mp4")

    assert processor.analytics is None
    assert result.total_frames_processed == FRAME_COUNT


def test_analytics_engine_receives_tracked_detections(
    tmp_path: Path, synthetic_moving_video: Path
) -> None:
    zone = Zone(id="full_frame", name="Full Frame", polygon=[(0, 0), (320, 0), (320, 240), (0, 240)])
    engine = AnalyticsEngine(zones=[zone])
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )

    processor.process(synthetic_moving_video, output_filename="tracked.mp4")

    snapshot = engine.snapshot()
    assert snapshot.total_unique_visitors >= 1
    assert snapshot.zone_occupancy["full_frame"] >= 0  # zone existed and was evaluated


def test_line_crossing_counted_as_person_moves_across_frame(
    tmp_path: Path, synthetic_moving_video: Path
) -> None:
    # person moves from x=10 to x=10+9*8=82, so a line at x=50 should be crossed once
    line = CountingLine(id="mid", name="Midline", start=(50, 0), end=(50, 240))
    engine = AnalyticsEngine(lines=[line])
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )

    processor.process(synthetic_moving_video, output_filename="tracked.mp4")

    assert engine.line_counts()["mid"].total == 1


def test_analytics_without_tracker_never_receives_track_ids(
    tmp_path: Path, synthetic_moving_video: Path
) -> None:
    engine = AnalyticsEngine()
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )

    processor.process(synthetic_moving_video, output_filename="untracked.mp4")

    # no tracker => analytics.update() is never called (nothing has a track_id)
    assert engine.snapshot().total_unique_visitors == 0


def test_heatmap_overlay_does_not_break_output_video(tmp_path: Path, synthetic_moving_video: Path) -> None:
    engine = AnalyticsEngine(heatmap_enabled=True)
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )

    result = processor.process(synthetic_moving_video, output_filename="heatmap.mp4")

    assert result.output_video_path is not None
    assert Path(result.output_video_path).exists()


def test_analytics_state_resets_between_process_calls(tmp_path: Path, synthetic_moving_video: Path) -> None:
    zone = Zone(id="full_frame", name="Full Frame", polygon=[(0, 0), (320, 0), (320, 240), (0, 240)])
    engine = AnalyticsEngine(zones=[zone])
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )

    processor.process(synthetic_moving_video, output_filename="run1.mp4")
    first_run_visitors = engine.snapshot().total_unique_visitors

    processor.process(synthetic_moving_video, output_filename="run2.mp4")
    second_run_visitors = engine.snapshot().total_unique_visitors

    assert first_run_visitors == second_run_visitors
