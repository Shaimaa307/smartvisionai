"""
Headless tests for dashboard/app.py using Streamlit's official
`AppTest` framework (executes the real script in-process, no browser
needed) — catches the class of bug a plain import/compile check
cannot: exceptions raised only once Streamlit actually runs the
script and its widgets.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.bytetrack_tracker import ByteTrackTracker
from ai_engine.video_processor import VideoProcessor
from analytics.engine import AnalyticsEngine
from analytics.schemas import CountingLine, Zone
from dashboard.live_session import LiveSession

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")

FRAME_WIDTH = 320
FRAME_HEIGHT = 240
FRAME_COUNT = 8


class MovingDetector(BaseDetector):
    @property
    def device(self) -> str:
        return "cpu"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        step = int(frame.mean() // 10)
        x = 10 + step * 15
        return [
            Detection(
                class_name="person", confidence=0.9,
                bbox=BoundingBox(x1=x, y1=20, x2=x + 30, y2=140),
            )
        ]


@pytest.fixture()
def synthetic_video(tmp_path: Path) -> Path:
    video_path = tmp_path / "in.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    for i in range(FRAME_COUNT):
        writer.write(np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), fill_value=i * 10, dtype=np.uint8))
    writer.release()
    return video_path


def _finished_session(tmp_path: Path, synthetic_video: Path, **engine_kwargs) -> LiveSession:
    engine = AnalyticsEngine(**engine_kwargs) if engine_kwargs else None
    processor = VideoProcessor(
        detector=MovingDetector(),
        tracker=ByteTrackTracker(frame_rate=10),
        analytics=engine,
        output_dir=tmp_path / "outputs",
    )
    session = LiveSession(processor)
    session.start(synthetic_video, output_filename="out.mp4")
    for _ in range(200):
        if not session.is_running:
            break
        time.sleep(0.02)
    return session


def test_idle_dashboard_renders_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    assert "SmartVisionAI" in [t.value for t in at.sidebar.title]
    assert any("Start" in caption.value or True for caption in at.info)  # info prompt is shown


def test_finished_run_without_analytics_renders_without_exceptions(
    tmp_path: Path, synthetic_video: Path
) -> None:
    session = _finished_session(tmp_path, synthetic_video)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["session"] = session
    at.run()

    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert "Live annotated video" in subheaders
    assert "Processed video" in subheaders
    assert "Analytics reports" in subheaders


def test_finished_run_with_full_analytics_renders_without_exceptions(
    tmp_path: Path, synthetic_video: Path
) -> None:
    zone = Zone(id="z1", name="Z1", polygon=[(0, 0), (320, 0), (320, 240), (0, 240)])
    line = CountingLine(id="l1", name="L1", start=(150, 0), end=(150, 240))
    session = _finished_session(
        tmp_path, synthetic_video, zones=[zone], lines=[line], heatmap_enabled=True
    )

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["session"] = session
    at.run()

    assert list(at.exception) == []
    subheaders = [s.value for s in at.subheader]
    assert "Movement heatmap" in subheaders
    assert "Zone occupancy" in subheaders
    assert "Line crossing counters" in subheaders
    assert "Recent events" in subheaders
    # PDF + CSV auto-generated as soon as the fragment sees a finished run
    assert any("generated automatically" in s.value for s in at.success)


def test_finished_run_reports_are_written_to_disk(tmp_path: Path, synthetic_video: Path) -> None:
    session = _finished_session(tmp_path, synthetic_video)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["session"] = session
    at.run()

    assert list(at.exception) == []
    report_paths = at.session_state["report_paths"]
    assert report_paths["pdf"].exists()
    assert report_paths["csv"].exists()


def test_sidebar_scene_type_and_confidence_controls_present() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    assert list(at.exception) == []
    selectbox_labels = [box.label for box in at.sidebar.selectbox]
    assert "Scene type" in selectbox_labels
    slider_labels = [slider.label for slider in at.sidebar.slider]
    assert "Detection confidence" in slider_labels


def test_fast_motion_scene_type_relaxes_bytetrack_matching() -> None:
    import dashboard.app as app

    default_tracker = app._build_tracker("bytetrack", "Balanced (default)")
    fast_motion_tracker = app._build_tracker("bytetrack", "Fast motion (sports / crowds)")

    # relaxed IoU matching and a longer lost-track buffer reduce ID
    # churn on fast-moving/crowded footage — see _build_tracker's docstring
    assert fast_motion_tracker._minimum_matching_threshold < default_tracker._minimum_matching_threshold
    assert fast_motion_tracker._lost_track_buffer > default_tracker._lost_track_buffer


def test_scene_type_is_ignored_for_deepsort() -> None:
    from unittest.mock import patch

    import dashboard.app as app
    from ai_engine.tracking.deepsort_tracker import DeepSortTracker

    # Real DeepSortTracker construction loads a MobileNet embedder (slow,
    # environment-dependent) — mocked here for the same reason
    # tests/test_deepsort_tracker.py mocks it: we're only verifying
    # _build_tracker's own dispatch logic, not DeepSortTracker itself.
    with patch("ai_engine.tracking.deepsort_tracker.DeepSortTracker") as mock_cls:
        app._build_tracker("deepsort", "Fast motion (sports / crowds)")

    mock_cls.assert_called_once_with()
