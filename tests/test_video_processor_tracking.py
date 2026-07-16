"""
Tests for VideoProcessor with tracking enabled (Phase 4).

Uses the real ByteTrackTracker (fast, no model weights) end-to-end
with a synthetic video, proving that detection + tracking + trajectory
recording + annotated output all work together, on top of the
detection-only behavior already covered in test_video_processor.py.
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

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
FRAME_COUNT = 10


class MovingPersonDetector(BaseDetector):
    """Reports one 'person' detection per frame, moving steadily rightward."""

    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        # frame content encodes the step index in its mean pixel value
        # (see synthetic_moving_video fixture) so we can derive position.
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


def test_tracking_assigns_track_ids_to_detections(tmp_path: Path, synthetic_moving_video: Path) -> None:
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        output_dir=tmp_path / "outputs",
    )

    result = processor.process(synthetic_moving_video, output_filename="tracked.mp4")

    all_detections = [d for frame_result in result.frame_results for d in frame_result.detections]
    assert len(all_detections) == FRAME_COUNT
    assert all(d.track_id is not None for d in all_detections)


def test_tracking_records_trajectory_for_moving_person(tmp_path: Path, synthetic_moving_video: Path) -> None:
    processor = VideoProcessor(
        detector=MovingPersonDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        output_dir=tmp_path / "outputs",
    )

    processor.process(synthetic_moving_video, output_filename="tracked.mp4")

    assert processor.trajectory_store.unique_track_count >= 1
    trajectory = next(iter(processor.trajectory_store.all_trajectories().values()))
    assert len(trajectory.points) > 1
    # person moves rightward -> x should increase over the trajectory
    assert trajectory.points[-1].x > trajectory.points[0].x


def test_without_tracker_no_track_ids_are_assigned(tmp_path: Path, synthetic_moving_video: Path) -> None:
    processor = VideoProcessor(detector=MovingPersonDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_moving_video, output_filename="untracked.mp4")

    all_detections = [d for frame_result in result.frame_results for d in frame_result.detections]
    assert all(d.track_id is None for d in all_detections)
    assert processor.trajectory_store.unique_track_count == 0


def test_tracker_state_resets_between_process_calls(tmp_path: Path, synthetic_moving_video: Path) -> None:
    tracker = ByteTrackTracker(frame_rate=10)
    processor = VideoProcessor(
        detector=MovingPersonDetector(), tracker=tracker, output_dir=tmp_path / "outputs"
    )

    processor.process(synthetic_moving_video, output_filename="run1.mp4")
    first_run_track_count = processor.trajectory_store.unique_track_count

    processor.process(synthetic_moving_video, output_filename="run2.mp4")
    second_run_track_count = processor.trajectory_store.unique_track_count

    # trajectory store is reset each run, so both independent runs on
    # the same video should discover the same number of tracks
    assert first_run_track_count == second_run_track_count
