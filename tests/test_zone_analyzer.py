"""Tests for ZoneAnalyzer."""

from __future__ import annotations

from analytics.schemas import Zone
from analytics.zones import ZoneAnalyzer


def _square_zone(zone_id: str = "a") -> Zone:
    return Zone(id=zone_id, name=zone_id.upper(), polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])


def test_track_outside_zone_produces_no_report() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=500, y=500, timestamp=0.0)

    assert analyzer.track_reports(track_id=1) == []


def test_entering_zone_emits_entered_event_and_increments_visit_count() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    events = analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)

    assert events == [("zone_entered", "a")]
    report = analyzer.track_reports(track_id=1)[0]
    assert report.visit_count == 1
    assert report.currently_inside is True


def test_staying_inside_zone_accumulates_dwell_time() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)
    analyzer.update(track_id=1, x=51, y=51, timestamp=1.0)
    analyzer.update(track_id=1, x=52, y=52, timestamp=2.5)

    report = analyzer.track_reports(track_id=1)[0]
    assert report.total_time_seconds == 2.5


def test_leaving_zone_emits_exited_event() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)
    events = analyzer.update(track_id=1, x=500, y=500, timestamp=1.0)

    assert events == [("zone_exited", "a")]
    report = analyzer.track_reports(track_id=1)[0]
    assert report.currently_inside is False
    assert report.exit_time == 1.0


def test_reentering_zone_increments_visit_count_again() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)
    analyzer.update(track_id=1, x=500, y=500, timestamp=1.0)
    analyzer.update(track_id=1, x=50, y=50, timestamp=2.0)

    report = analyzer.track_reports(track_id=1)[0]
    assert report.visit_count == 2


def test_overlapping_zones_are_tracked_independently() -> None:
    inner = Zone(id="inner", name="Inner", polygon=[(0, 0), (50, 0), (50, 50), (0, 50)])
    outer = Zone(id="outer", name="Outer", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    analyzer = ZoneAnalyzer([inner, outer])

    events = analyzer.update(track_id=1, x=25, y=25, timestamp=0.0)

    zone_ids = {zone_id for _, zone_id in events}
    assert zone_ids == {"inner", "outer"}
    assert len(analyzer.track_reports(track_id=1)) == 2


def test_zone_occupancy_counts_current_tracks_inside() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)
    analyzer.update(track_id=2, x=50, y=50, timestamp=0.0)
    analyzer.update(track_id=3, x=500, y=500, timestamp=0.0)

    assert analyzer.zone_occupancy() == {"a": 2}


def test_current_zones_reflects_only_zones_track_is_inside() -> None:
    analyzer = ZoneAnalyzer([_square_zone("a"), _square_zone("b")])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)

    assert set(analyzer.current_zones(track_id=1)) == {"a", "b"}


def test_reset_clears_all_state() -> None:
    analyzer = ZoneAnalyzer([_square_zone()])
    analyzer.update(track_id=1, x=50, y=50, timestamp=0.0)
    analyzer.reset()

    assert analyzer.track_reports(track_id=1) == []
    assert analyzer.zone_occupancy() == {"a": 0}
