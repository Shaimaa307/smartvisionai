"""
Tracker interface.

Defines the contract every multi-object tracker must satisfy. The
video processor depends only on this interface, never on a specific
tracking library — swapping ByteTrack for DeepSORT (or something else
entirely) later means writing one new class, not touching any caller.

A tracker consumes one frame's detections (already produced by a
`BaseDetector`) plus the raw frame, and returns the same detections
annotated with a persistent `track_id`. Trackers are stateful across
calls (they remember previous frames), so each `VideoProcessor.process()`
run must use a fresh tracker instance or call `reset()` first.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ai_engine.detection.schemas import Detection


class BaseTracker(ABC):
    """Contract for all multi-object trackers used by the platform."""

    @abstractmethod
    def update(self, detections: list[Detection], frame: np.ndarray) -> list[Detection]:
        """
        Associates this frame's detections with existing tracks (or
        starts new ones), and returns detections with `track_id` set.

        Note: the returned list may be shorter than the input (a
        tracker can choose to drop unconfirmed detections) — callers
        should treat the return value as the source of truth for the
        frame, not the original `detections` list.
        """
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Clears all track history. Call before reusing a tracker on a new video."""
        raise NotImplementedError
