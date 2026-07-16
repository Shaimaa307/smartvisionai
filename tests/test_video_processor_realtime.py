"""
Tests for the Task 4 real-time additions to VideoProcessor:

- Source normalization: webcam device indices vs. file paths vs. RTSP.
- Live display (`display=True`): frames get shown via cv2.imshow, the
  'q' key stops processing early, and a missing GUI backend degrades
  gracefully instead of crashing (important for CI/headless servers,
  since the real webcam/GUI path can't be exercised in this sandbox).

cv2.VideoCapture/cv2.imshow/cv2.waitKey are mocked here rather than
touching a real camera — there is no webcam attached to a CI runner or
this sandbox, so these tests verify VideoProcessor's *logic* (which
index it asks OpenCV to open, how it reacts to the read/display
results) rather than real hardware I/O. The real hardware path is
exercised via `scripts/run_live_detection.py` on the user's own
machine.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.video_processor import VideoProcessor


class OneDetectionPerFrame(BaseDetector):
    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return [
            Detection(
                class_name="person",
                confidence=0.9,
                bbox=BoundingBox(x1=5, y1=5, x2=20, y2=40),
            )
        ]


def _make_fake_capture(frame_count: int, width: int = 64, height: int = 48, fps: float = 15.0) -> MagicMock:
    """A MagicMock standing in for cv2.VideoCapture, yielding `frame_count` frames then EOF."""
    frames_remaining = [frame_count]

    def fake_read():
        if frames_remaining[0] <= 0:
            return False, None
        frames_remaining[0] -= 1
        return True, np.zeros((height, width, 3), dtype=np.uint8)

    import cv2

    capture = MagicMock()
    capture.isOpened.return_value = True
    capture.read.side_effect = fake_read

    def fake_get(prop):
        if prop == cv2.CAP_PROP_FPS:
            return fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return height
        return 0

    capture.get.side_effect = fake_get
    return capture


@pytest.mark.parametrize(
    "source, expected_capture_arg",
    [
        (0, 0),
        ("0", 0),
        ("2", 2),
        ("webcam", 0),
        ("WEBCAM", 0),
    ],
)
def test_normalize_source_recognizes_webcam_indices(source, expected_capture_arg) -> None:
    source_str, source_for_capture, is_rtsp, is_webcam = VideoProcessor._normalize_source(source)

    assert is_webcam is True
    assert is_rtsp is False
    assert source_for_capture == expected_capture_arg


def test_normalize_source_recognizes_rtsp() -> None:
    source_str, source_for_capture, is_rtsp, is_webcam = VideoProcessor._normalize_source(
        "rtsp://example.com/stream"
    )

    assert is_rtsp is True
    assert is_webcam is False
    assert source_for_capture == "rtsp://example.com/stream"


def test_normalize_source_treats_other_strings_as_file_paths() -> None:
    source_str, source_for_capture, is_rtsp, is_webcam = VideoProcessor._normalize_source(
        "datasets/custom_videos/store.mp4"
    )

    assert is_rtsp is False
    assert is_webcam is False
    assert source_for_capture == "datasets/custom_videos/store.mp4"


def test_process_opens_webcam_by_device_index(tmp_path: Path) -> None:
    """process(0, ...) should hand cv2.VideoCapture the int 0, not try to open a file named '0'."""
    fake_capture = _make_fake_capture(frame_count=3)
    processor = VideoProcessor(detector=OneDetectionPerFrame(), output_dir=tmp_path / "outputs")

    with patch("ai_engine.video_processor.cv2.VideoCapture", return_value=fake_capture) as mock_ctor:
        result = processor.process(0, output_filename="webcam_out.avi", save_output_video=False)

    mock_ctor.assert_called_once_with(0)
    assert result.total_frames_processed == 3
    assert result.source == "webcam:0"


def test_display_shows_every_frame_and_stops_at_eof(tmp_path: Path) -> None:
    fake_capture = _make_fake_capture(frame_count=4)
    processor = VideoProcessor(detector=OneDetectionPerFrame(), output_dir=tmp_path / "outputs")

    with (
        patch("ai_engine.video_processor.cv2.VideoCapture", return_value=fake_capture),
        patch("ai_engine.video_processor.cv2.imshow") as mock_imshow,
        patch("ai_engine.video_processor.cv2.waitKey", return_value=-1) as mock_wait_key,
        patch("ai_engine.video_processor.cv2.destroyWindow") as mock_destroy,
    ):
        result = processor.process(
            0, output_filename="live_out.avi", save_output_video=False, display=True
        )

    assert mock_imshow.call_count == 4
    assert mock_wait_key.call_count == 4
    mock_destroy.assert_called_once()
    assert result.total_frames_processed == 4


def test_display_stops_early_when_user_presses_q(tmp_path: Path) -> None:
    fake_capture = _make_fake_capture(frame_count=10)
    processor = VideoProcessor(detector=OneDetectionPerFrame(), output_dir=tmp_path / "outputs")

    with (
        patch("ai_engine.video_processor.cv2.VideoCapture", return_value=fake_capture),
        patch("ai_engine.video_processor.cv2.imshow"),
        # 'q' pressed on the 3rd frame — should stop well before EOF (frame 10)
        patch("ai_engine.video_processor.cv2.waitKey", side_effect=[-1, -1, ord("q")] + [-1] * 20),
        patch("ai_engine.video_processor.cv2.destroyWindow"),
    ):
        result = processor.process(
            0, output_filename="live_out.avi", save_output_video=False, display=True
        )

    assert result.total_frames_processed == 3


def test_display_degrades_gracefully_without_a_gui_backend(tmp_path: Path) -> None:
    """A headless environment (no GUI backend) should not crash the whole run."""
    import cv2

    fake_capture = _make_fake_capture(frame_count=3)
    processor = VideoProcessor(detector=OneDetectionPerFrame(), output_dir=tmp_path / "outputs")

    with (
        patch("ai_engine.video_processor.cv2.VideoCapture", return_value=fake_capture),
        patch(
            "ai_engine.video_processor.cv2.imshow",
            side_effect=cv2.error("headless: no display available"),
        ),
        patch("ai_engine.video_processor.cv2.destroyWindow"),
    ):
        result = processor.process(
            0, output_filename="live_out.avi", save_output_video=False, display=True
        )

    # processing completes normally even though the window could never open
    assert result.total_frames_processed == 3
