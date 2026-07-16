"""
Movement heatmap.

Accumulates tracked positions into a small, downscaled density grid
(cheap: one array-index increment per point, no per-pixel work on the
full frame) and renders it as a colored, semi-transparent overlay only
when a frame is actually about to be written/displayed — the same
"only pay for it when a frame is being rendered" pattern already used
by `ai_engine.detection.annotator`.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class HeatmapAccumulator:
    """
    Accumulates a density heatmap of tracked positions over a video run.

    The grid is downscaled relative to the source frame (`grid_downscale`
    pixels per cell) so accumulation and normalization stay cheap even
    for long-running streams — a 1920x1080 frame with the default
    downscale of 8 is only a 240x135 grid.
    """

    def __init__(
        self,
        alpha: float = 0.45,
        colormap: str = "JET",
        grid_downscale: int = 8,
        decay: float = 1.0,
    ) -> None:
        self._alpha = alpha
        self._colormap = self._resolve_colormap(colormap)
        self._grid_downscale = max(1, grid_downscale)
        self._decay = decay
        self._grid: np.ndarray | None = None
        self._frame_width = 0
        self._frame_height = 0

    @staticmethod
    def _resolve_colormap(name: str) -> int:
        attr = f"COLORMAP_{name.upper()}"
        colormap = getattr(cv2, attr, None)
        if colormap is None:
            logger.warning("Unknown heatmap colormap '%s' — falling back to JET", name)
            return cv2.COLORMAP_JET
        return colormap

    def configure(self, frame_width: int, frame_height: int) -> None:
        """(Re)allocates the density grid for a new video run. Call once before recording points."""
        self._frame_width = frame_width
        self._frame_height = frame_height
        grid_w = max(1, frame_width // self._grid_downscale)
        grid_h = max(1, frame_height // self._grid_downscale)
        self._grid = np.zeros((grid_h, grid_w), dtype=np.float32)

    def reset(self) -> None:
        if self._grid is not None:
            self._grid.fill(0.0)

    def record_point(self, x: float, y: float, weight: float = 1.0) -> None:
        """O(1): increments the single grid cell containing (x, y). Out-of-bounds points are ignored."""
        if self._grid is None:
            return

        if self._decay < 1.0:
            self._grid *= self._decay

        col = int(x) // self._grid_downscale
        row = int(y) // self._grid_downscale
        grid_h, grid_w = self._grid.shape
        if 0 <= row < grid_h and 0 <= col < grid_w:
            self._grid[row, col] += weight

    @property
    def frame_size(self) -> tuple[int, int]:
        """`(width, height)` passed to the most recent `configure()` call, or `(0, 0)` if never configured."""
        return self._frame_width, self._frame_height

    @property
    def has_data(self) -> bool:
        """Whether any point has been recorded since the last `configure()`/`reset()`."""
        return self._grid is not None and bool(np.any(self._grid))

    def overlay(self, frame: np.ndarray) -> np.ndarray:
        """
        Returns a copy of `frame` with the accumulated density blended
        on top as a colored, semi-transparent layer. Cheap: one resize
        of the small grid up to frame size, one colormap lookup, one
        weighted blend — all on the frame's native resolution only once,
        not accumulated per point.
        """
        if self._grid is None or not np.any(self._grid):
            return frame.copy()

        normalized = cv2.normalize(self._grid, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        upscaled = cv2.resize(
            normalized, (self._frame_width, self._frame_height), interpolation=cv2.INTER_LINEAR
        )
        colored = cv2.applyColorMap(upscaled, self._colormap)

        # Only blend where there's actually some density, so empty
        # areas of the frame stay untouched rather than tinted by the
        # colormap's zero-value color.
        mask = upscaled > 0
        blended = frame.copy()
        blended[mask] = cv2.addWeighted(frame, 1 - self._alpha, colored, self._alpha, 0)[mask]
        return blended
