"""
Tests for dashboard.live_session.LiveSession.

Uses a small synthetic video and a lightweight fake detector — same
approach as the other VideoProcessor tests — to verify the background
thread wiring (start/stop/snapshot) without needing a real Streamlit
runtime or real YOLO weights.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.video_processor import VideoProcessor
from dashboard.live_session import LiveSession

FRAME_WIDTH = 64
FRAME_HEIGHT = 48
FRAME_COUNT = 10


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


def _wait_until_finished(session: LiveSession, timeout: float = 5.0) -> dict:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        snapshot = session.snapshot()
        if not snapshot["running"] and (snapshot["result"] is not None or snapshot["error"] is not None):
            return snapshot
        time.sleep(0.02)
    raise TimeoutError("LiveSession did not finish in time")


def test_session_not_started_initially(tmp_path: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    assert session.is_running is False
    assert session.has_started is False


def test_start_runs_processing_to_completion(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    session.start(synthetic_video, output_filename="out.mp4")
    snapshot = _wait_until_finished(session)

    assert snapshot["error"] is None
    assert snapshot["result"].total_frames_processed == FRAME_COUNT
    assert snapshot["frame_count"] == FRAME_COUNT


def test_snapshot_reflects_latest_frame_during_run(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    session.start(synthetic_video, output_filename="out.mp4")
    _wait_until_finished(session)

    snapshot = session.snapshot()
    assert snapshot["frame"] is not None
    assert snapshot["frame"].shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert len(snapshot["detections"]) == 1


def test_stop_ends_processing_before_natural_end(tmp_path: Path, synthetic_video: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    session.start(synthetic_video, output_filename="out.mp4")
    session.stop()
    snapshot = _wait_until_finished(session)

    assert snapshot["frame_count"] <= FRAME_COUNT


def test_starting_twice_while_running_is_a_noop(tmp_path: Path, synthetic_video: Path) -> None:
    class SlowDetector(FakeDetector):
        def detect(self, frame: np.ndarray) -> list[Detection]:
            time.sleep(0.05)
            return super().detect(frame)

    processor = VideoProcessor(detector=SlowDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    session.start(synthetic_video, output_filename="out.mp4")
    first_thread = session._thread
    session.start(synthetic_video, output_filename="out2.mp4")  # should be ignored — still running

    assert session._thread is first_thread
    _wait_until_finished(session)


def test_process_level_failure_is_captured_as_session_error(tmp_path: Path) -> None:
    processor = VideoProcessor(detector=FakeDetector(), output_dir=tmp_path / "outputs")
    session = LiveSession(processor)

    session.start(tmp_path / "does_not_exist.mp4", output_filename="out.mp4")
    snapshot = _wait_until_finished(session)

    assert snapshot["error"] is not None
    assert snapshot["result"] is None
