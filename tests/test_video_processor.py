"""
Tests for VideoProcessor.

Uses a synthetic video (generated with OpenCV, not a real dataset) and
a lightweight fake detector injected via the BaseDetector interface —
this proves the processing pipeline (read -> detect -> annotate ->
write -> aggregate) end-to-end without depending on real YOLO weights
or network access.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.video_processor import VideoProcessor, VideoSourceError

FRAME_WIDTH = 64
FRAME_HEIGHT = 48
FRAME_COUNT = 5


class FakeDetector(BaseDetector):
    """Always reports exactly one 'person' detection per frame."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return [
            Detection(
                class_name="person",
                confidence=0.8,
                bbox=BoundingBox(x1=5, y1=5, x2=20, y2=40),
            )
        ]


class NoOpDetector(BaseDetector):
    """Always reports zero detections."""

    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return []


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


def test_process_returns_one_result_per_frame(tmp_path: Path, synthetic_video: Path) -> None:
    detector = FakeDetector()
    processor = VideoProcessor(detector=detector, output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_video, output_filename="out.mp4")

    assert result.total_frames_processed == FRAME_COUNT
    assert len(result.frame_results) == FRAME_COUNT
    assert detector.calls == FRAME_COUNT


def test_process_aggregates_detection_statistics(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_video, output_filename="out.mp4")

    assert result.frames_with_detections == FRAME_COUNT
    assert result.total_detections == FRAME_COUNT  # 1 per frame
    assert result.average_confidence == pytest.approx(0.8)


def test_process_writes_annotated_output_video(tmp_path: Path, synthetic_video: Path) -> None:
    output_dir = tmp_path / "outputs"
    processor = VideoProcessor(detector=FakeDetector(), output_dir=output_dir)

    result = processor.process(synthetic_video, output_filename="out.mp4")

    assert result.output_video_path is not None
    output_path = Path(result.output_video_path)
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_process_handles_zero_detections_gracefully(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=NoOpDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_video, output_filename="out.mp4")

    assert result.total_detections == 0
    assert result.frames_with_detections == 0
    assert result.average_confidence == 0.0


def test_process_respects_max_frames(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")

    result = processor.process(synthetic_video, output_filename="out.mp4", max_frames=2)

    assert result.total_frames_processed == 2


def test_missing_video_file_raises_video_source_error(tmp_path: Path) -> None:
    processor = VideoProcessor(detector=NoOpDetector(), output_dir=tmp_path / "outputs")

    with pytest.raises(VideoSourceError):
        processor.process(tmp_path / "does_not_exist.mp4")


def test_corrupted_video_file_raises_video_source_error(tmp_path: Path) -> None:
    corrupted = tmp_path / "corrupted.mp4"
    corrupted.write_bytes(b"this is not a real video file")
    processor = VideoProcessor(detector=NoOpDetector(), output_dir=tmp_path / "outputs")

    with pytest.raises(VideoSourceError):
        processor.process(corrupted)
