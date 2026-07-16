"""
Line-crossing counter.

Detects when a tracked point crosses a configured virtual line segment
by watching for a sign change in which side of the (infinite) line the
point is on, between consecutive position samples of the *same*
track_id. Counting only happens on an actual sign flip — since each
track's side is only ever re-evaluated once per frame and updated
every time regardless of whether it crossed, a single crossing can
never be counted twice for the same track.
"""

from __future__ import annotations

from analytics.schemas import CountingLine, LineCrossingCounts


def _side(line: CountingLine, x: float, y: float) -> float:
    """Signed value: >0 on one side of the line, <0 on the other, 0 exactly on it."""
    (ax, ay), (bx, by) = line.start, line.end
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax)


class LineCrossingCounter:
    """Maintains per-line entering/exiting counts across any number of configured lines."""

    def __init__(self, lines: list[CountingLine]) -> None:
        self._lines = lines
        self._counts = {
            line.id: LineCrossingCounts(line_id=line.id, line_name=line.name) for line in lines
        }
        # (track_id, line_id) -> last known signed side (None until first sample)
        self._last_side: dict[tuple[int, str], float] = {}

    @property
    def lines(self) -> list[CountingLine]:
        return self._lines

    def reset(self) -> None:
        for counts in self._counts.values():
            counts.entering = 0
            counts.exiting = 0
        self._last_side.clear()

    def update(self, track_id: int, x: float, y: float) -> list[str]:
        """Advances line-crossing state for one track by one position sample. Returns crossed line IDs."""
        crossed: list[str] = []

        for line in self._lines:
            key = (track_id, line.id)
            current_side = _side(line, x, y)
            previous_side = self._last_side.get(key)

            if previous_side is not None and previous_side != 0 and current_side != 0:
                if (previous_side > 0) != (current_side > 0):
                    counts = self._counts[line.id]
                    if previous_side > 0:
                        counts.exiting += 1
                    else:
                        counts.entering += 1
                    crossed.append(line.id)

            if current_side != 0:
                self._last_side[key] = current_side

        return crossed

    def remove_track(self, track_id: int) -> None:
        """Call when a track is permanently lost, to bound memory growth."""
        for line in self._lines:
            self._last_side.pop((track_id, line.id), None)

    def counts(self) -> dict[str, LineCrossingCounts]:
        return dict(self._counts)
