"""Tests for HeatmapAccumulator."""

from __future__ import annotations

import numpy as np

from analytics.heatmap import HeatmapAccumulator


def test_overlay_before_configure_returns_frame_copy_unchanged() -> None:
    heatmap = HeatmapAccumulator()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    result = heatmap.overlay(frame)

    assert result is not frame
    assert np.array_equal(result, frame)


def test_overlay_with_no_recorded_points_leaves_frame_unchanged() -> None:
    heatmap = HeatmapAccumulator(grid_downscale=4)
    heatmap.configure(frame_width=100, frame_height=100)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    result = heatmap.overlay(frame)

    assert np.array_equal(result, frame)


def test_recording_points_produces_a_visible_overlay() -> None:
    heatmap = HeatmapAccumulator(grid_downscale=4, alpha=0.5)
    heatmap.configure(frame_width=100, frame_height=100)
    for _ in range(20):
        heatmap.record_point(50, 50)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = heatmap.overlay(frame)

    assert result.sum() > 0


def test_out_of_bounds_points_are_ignored_without_error() -> None:
    heatmap = HeatmapAccumulator(grid_downscale=4)
    heatmap.configure(frame_width=100, frame_height=100)

    heatmap.record_point(-50, -50)
    heatmap.record_point(9999, 9999)

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = heatmap.overlay(frame)
    assert np.array_equal(result, frame)


def test_reset_clears_accumulated_density() -> None:
    heatmap = HeatmapAccumulator(grid_downscale=4)
    heatmap.configure(frame_width=100, frame_height=100)
    heatmap.record_point(50, 50)
    heatmap.reset()

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = heatmap.overlay(frame)
    assert np.array_equal(result, frame)


def test_frame_size_reflects_configure_call() -> None:
    heatmap = HeatmapAccumulator()
    assert heatmap.frame_size == (0, 0)

    heatmap.configure(frame_width=200, frame_height=100)
    assert heatmap.frame_size == (200, 100)


def test_has_data_reflects_recorded_points() -> None:
    heatmap = HeatmapAccumulator(grid_downscale=4)
    heatmap.configure(frame_width=100, frame_height=100)
    assert heatmap.has_data is False

    heatmap.record_point(50, 50)
    assert heatmap.has_data is True

    heatmap.reset()
    assert heatmap.has_data is False


def test_unknown_colormap_name_falls_back_to_jet() -> None:
    heatmap = HeatmapAccumulator(colormap="not_a_real_colormap")
    heatmap.configure(frame_width=50, frame_height=50)
    heatmap.record_point(25, 25)

    frame = np.zeros((50, 50, 3), dtype=np.uint8)
    result = heatmap.overlay(frame)
    assert result.shape == frame.shape
