"""Tests for reports.report_builder.build_report()."""

from __future__ import annotations

from ai_engine.detection.schemas import VideoProcessingResult
from ai_engine.tracking.trajectory_store import TrajectoryStore
from analytics.engine import AnalyticsEngine
from analytics.schemas import CountingLine, Zone
from reports.report_builder import build_report


def _result(total_frames: int = 10) -> VideoProcessingResult:
    return VideoProcessingResult(
        source="test.mp4",
        output_video_path=None,
        total_frames_processed=total_frames,
        frames_with_detections=total_frames,
        total_detections=total_frames,
        average_confidence=0.9,
        processing_time_seconds=1.0,
        average_fps=10.0,
        frame_results=[],
    )


def test_report_without_analytics_uses_trajectory_store_for_unique_people() -> None:
    store = TrajectoryStore()
    for i in range(5):
        store.record(track_id=1, frame_index=i, timestamp_seconds=i * 0.1, x=10 + i, y=10)
    for i in range(5):
        store.record(track_id=2, frame_index=i, timestamp_seconds=i * 0.1, x=50, y=50)

    report = build_report(_result(total_frames=5), store, analytics=None)

    assert report.unique_people == 2
    assert report.occupancy is None
    assert report.line_crossings == {}
    assert report.events == []
    assert len(report.track_summaries) == 2


def test_report_active_tracks_at_end_without_analytics() -> None:
    store = TrajectoryStore()
    # track 1 present through the final frame, track 2 disappears earlier
    for i in range(5):
        store.record(track_id=1, frame_index=i, timestamp_seconds=i * 0.1, x=10, y=10)
    for i in range(2):
        store.record(track_id=2, frame_index=i, timestamp_seconds=i * 0.1, x=50, y=50)

    report = build_report(_result(total_frames=5), store, analytics=None)

    assert report.active_tracks_at_end == 1  # only track 1 was seen at frame_index=4


def test_report_with_analytics_reuses_engine_snapshot() -> None:
    zone = Zone(id="a", name="A", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    line = CountingLine(id="l", name="L", start=(50, 0), end=(50, 100))
    engine = AnalyticsEngine(zones=[zone], lines=[line])
    engine.reset(frame_width=200, frame_height=200)

    from ai_engine.detection.schemas import BoundingBox, Detection

    store = TrajectoryStore()
    for i in range(5):
        x = 30 + i * 10
        detection = Detection(
            class_name="person",
            confidence=0.9,
            bbox=BoundingBox(x1=x - 5, y1=25, x2=x + 5, y2=35),
            track_id=1,
        )
        engine.update([detection], frame_index=i, timestamp=i * 0.1)
        cx, cy = detection.bbox.center
        store.record(track_id=1, frame_index=i, timestamp_seconds=i * 0.1, x=cx, y=cy)

    report = build_report(_result(total_frames=5), store, analytics=engine)

    assert report.occupancy is not None
    assert report.occupancy.total_unique_visitors == 1
    assert report.unique_people == 1
    assert len(report.track_summaries) == 1
    assert report.track_summaries[0].visited_zones == ["a"]


def test_report_excludes_tracks_with_fewer_than_two_points() -> None:
    store = TrajectoryStore()
    store.record(track_id=1, frame_index=0, timestamp_seconds=0.0, x=10, y=10)

    report = build_report(_result(total_frames=1), store, analytics=None)

    assert report.track_summaries == []


def test_report_metrics_are_copied_directly_from_processing_result() -> None:
    store = TrajectoryStore()
    result = _result(total_frames=42)

    report = build_report(result, store, analytics=None)

    assert report.total_frames_processed == 42
    assert report.total_detections == result.total_detections
    assert report.average_confidence == result.average_confidence
    assert report.processing_time_seconds == result.processing_time_seconds
    assert report.average_fps == result.average_fps
    assert report.source == "test.mp4"
