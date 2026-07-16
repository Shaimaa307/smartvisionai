"""Tests for AnalyticsEngine (orchestration of zone/line/occupancy/event/heatmap analytics)."""

from __future__ import annotations

from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.tracking.trajectory_store import TrajectoryStore
from analytics.engine import AnalyticsEngine
from analytics.schemas import CountingLine, Zone


def _detection(track_id: int, x: float, y: float) -> Detection:
    return Detection(
        class_name="person",
        confidence=0.9,
        bbox=BoundingBox(x1=x - 5, y1=y - 5, x2=x + 5, y2=y + 5),
        track_id=track_id,
    )


def test_update_ignores_detections_without_track_id() -> None:
    engine = AnalyticsEngine()
    engine.reset(frame_width=200, frame_height=200)

    detection = Detection(
        class_name="person", confidence=0.9, bbox=BoundingBox(x1=0, y1=0, x2=10, y2=10)
    )
    events = engine.update([detection], frame_index=0, timestamp=0.0)

    assert events == []
    assert engine.snapshot().current_count == 0


def test_new_track_emits_created_event_and_updates_occupancy() -> None:
    engine = AnalyticsEngine()
    engine.reset(frame_width=200, frame_height=200)

    events = engine.update([_detection(1, 50, 50)], frame_index=0, timestamp=0.0)

    event_types = {e.event_type for e in events}
    assert "track_created" in event_types
    assert engine.snapshot().current_count == 1


def test_zone_entry_emits_zone_entered_event() -> None:
    zone = Zone(id="a", name="A", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    engine = AnalyticsEngine(zones=[zone])
    engine.reset(frame_width=200, frame_height=200)

    events = engine.update([_detection(1, 50, 50)], frame_index=0, timestamp=0.0)

    zone_events = [e for e in events if e.event_type == "zone_entered"]
    assert len(zone_events) == 1
    assert zone_events[0].zone_id == "a"
    assert engine.snapshot().zone_occupancy == {"a": 1}


def test_line_crossing_emits_line_crossed_event() -> None:
    line = CountingLine(id="gate", name="Gate", start=(100, 0), end=(100, 200))
    engine = AnalyticsEngine(lines=[line])
    engine.reset(frame_width=200, frame_height=200)

    engine.update([_detection(1, 50, 100)], frame_index=0, timestamp=0.0)
    events = engine.update([_detection(1, 150, 100)], frame_index=1, timestamp=0.1)

    line_events = [e for e in events if e.event_type == "line_crossed"]
    assert len(line_events) == 1
    assert line_events[0].line_id == "gate"
    assert engine.line_counts()["gate"].total == 1


def test_track_lost_event_and_bounded_memory_cleanup() -> None:
    zone = Zone(id="a", name="A", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    engine = AnalyticsEngine(zones=[zone])
    engine.reset(frame_width=200, frame_height=200)

    engine.update([_detection(1, 50, 50)], frame_index=0, timestamp=0.0)
    events = engine.update([], frame_index=1, timestamp=0.1)

    lost_events = [e for e in events if e.event_type == "track_lost"]
    assert len(lost_events) == 1
    # zone report history is preserved even after the track is lost (needed for export)
    assert len(engine.zone_reports(track_id=1)) == 1


def test_heatmap_disabled_by_default_overlay_is_noop() -> None:
    engine = AnalyticsEngine()
    engine.reset(frame_width=50, frame_height=50)

    import numpy as np

    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    result = engine.overlay_heatmap(frame)
    assert result is frame  # no-op returns the same object when disabled


def test_heatmap_enabled_records_points_and_overlays() -> None:
    engine = AnalyticsEngine(heatmap_enabled=True)
    engine.reset(frame_width=50, frame_height=50)

    for _ in range(10):
        engine.update([_detection(1, 25, 25)], frame_index=0, timestamp=0.0)

    import numpy as np

    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    result = engine.overlay_heatmap(frame)
    assert result.sum() > 0


def test_export_track_history_reflects_visited_zones() -> None:
    zone = Zone(id="a", name="A", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    engine = AnalyticsEngine(zones=[zone])
    engine.reset(frame_width=200, frame_height=200)

    store = TrajectoryStore()
    for frame_index in range(5):
        detection_list = [_detection(1, 50 + frame_index, 50)]
        engine.update(detection_list, frame_index=frame_index, timestamp=frame_index * 0.1)
        cx, cy = detection_list[0].bbox.center
        store.record(track_id=1, frame_index=frame_index, timestamp_seconds=frame_index * 0.1, x=cx, y=cy)

    import json

    payload = json.loads(engine.export_track_history(store))
    assert len(payload["tracks"]) == 1
    assert payload["tracks"][0]["visited_zones"] == ["a"]


def test_render_heatmap_image_none_when_disabled() -> None:
    engine = AnalyticsEngine()
    engine.reset(frame_width=50, frame_height=50)

    assert engine.render_heatmap_image() is None


def test_render_heatmap_image_none_when_no_points_recorded() -> None:
    engine = AnalyticsEngine(heatmap_enabled=True)
    engine.reset(frame_width=50, frame_height=50)

    assert engine.render_heatmap_image() is None


def test_render_heatmap_image_returns_frame_sized_array_once_recorded() -> None:
    engine = AnalyticsEngine(heatmap_enabled=True)
    engine.reset(frame_width=50, frame_height=40)
    engine.update([_detection(1, 25, 20)], frame_index=0, timestamp=0.0)

    image = engine.render_heatmap_image()

    assert image is not None
    assert image.shape == (40, 50, 3)


def test_reset_clears_all_engine_state() -> None:
    engine = AnalyticsEngine()
    engine.reset(frame_width=200, frame_height=200)
    engine.update([_detection(1, 50, 50)], frame_index=0, timestamp=0.0)

    engine.reset(frame_width=200, frame_height=200)

    assert engine.snapshot().current_count == 0
    assert engine.snapshot().total_unique_visitors == 0
    assert engine.events == []
