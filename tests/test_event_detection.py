"""Tests for TrackLifecycleDetector."""

from __future__ import annotations

from analytics.events import TrackLifecycleDetector


def test_first_seen_track_emits_created_event() -> None:
    detector = TrackLifecycleDetector()
    events = detector.update({1}, frame_index=0, timestamp=0.0)

    assert len(events) == 1
    assert events[0].event_type == "track_created"
    assert events[0].track_id == 1


def test_track_present_again_emits_no_new_event() -> None:
    detector = TrackLifecycleDetector()
    detector.update({1}, frame_index=0, timestamp=0.0)
    events = detector.update({1}, frame_index=1, timestamp=0.1)

    assert events == []


def test_track_disappearing_emits_lost_event() -> None:
    detector = TrackLifecycleDetector()
    detector.update({1}, frame_index=0, timestamp=0.0)
    events = detector.update(set(), frame_index=1, timestamp=0.1)

    assert len(events) == 1
    assert events[0].event_type == "track_lost"
    assert events[0].track_id == 1


def test_track_reappearing_after_lost_emits_reidentified_not_created() -> None:
    detector = TrackLifecycleDetector()
    detector.update({1}, frame_index=0, timestamp=0.0)
    detector.update(set(), frame_index=1, timestamp=0.1)
    events = detector.update({1}, frame_index=2, timestamp=0.2)

    assert len(events) == 1
    assert events[0].event_type == "track_reidentified"


def test_multiple_simultaneous_new_tracks_each_emit_created() -> None:
    detector = TrackLifecycleDetector()
    events = detector.update({1, 2, 3}, frame_index=0, timestamp=0.0)

    event_types = {event.event_type for event in events}
    track_ids = {event.track_id for event in events}
    assert event_types == {"track_created"}
    assert track_ids == {1, 2, 3}


def test_reset_clears_all_known_state() -> None:
    detector = TrackLifecycleDetector()
    detector.update({1}, frame_index=0, timestamp=0.0)
    detector.reset()

    events = detector.update({1}, frame_index=0, timestamp=0.0)
    assert len(events) == 1
    assert events[0].event_type == "track_created"
