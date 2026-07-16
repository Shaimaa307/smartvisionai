"""Tests for LineCrossingCounter."""

from __future__ import annotations

from analytics.line_counter import LineCrossingCounter
from analytics.schemas import CountingLine


def _vertical_line() -> CountingLine:
    # A vertical line at x=100, spanning y=0..200.
    return CountingLine(id="gate", name="Gate", start=(100, 0), end=(100, 200))


def test_no_crossing_when_track_stays_on_one_side() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=1, x=60, y=100)

    counts = counter.counts()["gate"]
    assert counts.entering == 0
    assert counts.exiting == 0


def test_crossing_left_to_right_counts_as_one_direction() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    crossed = counter.update(track_id=1, x=150, y=100)

    assert crossed == ["gate"]
    counts = counter.counts()["gate"]
    assert counts.entering + counts.exiting == 1


def test_crossing_back_and_forth_counts_both_directions() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=1, x=150, y=100)  # cross one way
    counter.update(track_id=1, x=50, y=100)  # cross back

    counts = counter.counts()["gate"]
    assert counts.entering == 1
    assert counts.exiting == 1


def test_no_double_counting_on_repeated_updates_same_side() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=1, x=150, y=100)
    counter.update(track_id=1, x=160, y=100)
    counter.update(track_id=1, x=170, y=100)

    counts = counter.counts()["gate"]
    assert counts.total == 1


def test_multiple_tracks_are_independent() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=2, x=50, y=100)
    counter.update(track_id=1, x=150, y=100)
    counter.update(track_id=2, x=150, y=100)

    counts = counter.counts()["gate"]
    assert counts.total == 2


def test_multiple_lines_configured_independently() -> None:
    line_a = CountingLine(id="a", name="A", start=(100, 0), end=(100, 200))
    line_b = CountingLine(id="b", name="B", start=(300, 0), end=(300, 200))
    counter = LineCrossingCounter([line_a, line_b])

    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=1, x=150, y=100)  # only crosses line a

    assert counter.counts()["a"].total == 1
    assert counter.counts()["b"].total == 0


def test_reset_clears_counts_and_state() -> None:
    counter = LineCrossingCounter([_vertical_line()])
    counter.update(track_id=1, x=50, y=100)
    counter.update(track_id=1, x=150, y=100)
    counter.reset()

    assert counter.counts()["gate"].total == 0
    # after reset, a fresh track history means no "previous side" exists yet
    crossed = counter.update(track_id=1, x=150, y=100)
    assert crossed == []
