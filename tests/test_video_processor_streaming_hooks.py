"""
Tests for VideoProcessor's `on_frame` and `stop_flag` hooks.

These are additive, backward-compatible extension points (both default
to `None`, which preserves the exact pre-existing behavior — see
test_video_processor.py for the unmodified baseline) added so the
Streamlit dashboard's live view can observe the same annotated frames
`process()` already produces, and stop a long-running/webcam session
cleanly, without re-implementing or duplicating any of the
detection/tracking/annotation pipeline.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.video_processor import VideoProcessor

FRAME_WIDTH = 64
FRAME_HEIGHT = 48
FRAME_COUNT = 8


class FakeDetector(BaseDetector):
    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [Detection(class_name="person", confidence=0.8, bbox=BoundingBox(x1=5, y1=5, x2=20, y2=40))]


@pytest.fixture()
def synthetic_video(tmp_path: Path) -> Path:
    video_path = tmp_path / "synthetic_input.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    for i in range(FRAME_COUNT):
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), fill_value=i * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return video_path


def test_on_frame_is_called_once_per_processed_frame(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    seen_frames: list[int] = []

    def callback(frame_index, annotated_frame, detections):
        seen_frames.append(frame_index)
        assert annotated_frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
        assert len(detections) == 1

    result = processor.process(synthetic_video, output_filename="out.mp4", on_frame=callback)

    assert seen_frames == list(range(FRAME_COUNT))
    assert result.total_frames_processed == FRAME_COUNT


def test_on_frame_provides_annotated_frame_even_without_writer_or_display(
    tmp_path: Path, synthetic_video: Path
) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    received = []

    processor.process(
        synthetic_video,
        save_output_video=False,
        on_frame=lambda idx, frame, dets: received.append(frame),
    )

    assert len(received) == FRAME_COUNT
    assert all(frame is not None for frame in received)


def test_on_frame_exception_does_not_stop_processing(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    def broken_callback(frame_index, annotated_frame, detections):
        raise RuntimeError("boom")

    result = processor.process(synthetic_video, output_filename="out.mp4", on_frame=broken_callback)

    assert result.total_frames_processed == FRAME_COUNT


def test_stop_flag_ends_processing_early(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(
        synthetic_video, output_filename="out.mp4", stop_flag=lambda: True
    )

    assert result.total_frames_processed == 1


def test_stop_flag_false_processes_all_frames_normally(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(
        synthetic_video, output_filename="out.mp4", stop_flag=lambda: False
    )

    assert result.total_frames_processed == FRAME_COUNT


def test_omitting_hooks_preserves_original_behavior(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_video, output_filename="out.mp4")

    assert result.total_frames_processed == FRAME_COUNT
    assert len(result.frame_results) == FRAME_COUNT
