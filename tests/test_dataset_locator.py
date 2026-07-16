"""
Tests for the dataset auto-detection system.

These tests build a throwaway datasets/ directory tree under pytest's
tmp_path fixture, so they never depend on real data being present.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_engine.detection.dataset_locator import DatasetLocator, DatasetType
from config.settings import settings


@pytest.fixture()
def isolated_dataset_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(settings.dataset, "root_dir", tmp_path)
    return tmp_path


def test_scan_returns_empty_when_no_datasets_present(isolated_dataset_root: Path) -> None:
    locator = DatasetLocator()
    locator.ensure_directories_exist()

    result = locator.scan()

    assert result.is_empty
    assert "No datasets were found" in locator.describe_missing()


def test_scan_detects_mot17_sequence(isolated_dataset_root: Path) -> None:
    sequence_dir = isolated_dataset_root / "MOT17" / "MOT17-02-FRCNN"
    (sequence_dir / "img1").mkdir(parents=True)
    (sequence_dir / "seqinfo.ini").write_text("[Sequence]\nname=MOT17-02-FRCNN\n")

    locator = DatasetLocator()
    result = locator.scan()

    mot17_entries = result.by_type(DatasetType.MOT17)
    assert len(mot17_entries) == 1
    assert mot17_entries[0].name == "MOT17-02-FRCNN"


def test_scan_detects_custom_video(isolated_dataset_root: Path) -> None:
    custom_dir = isolated_dataset_root / "custom_videos"
    custom_dir.mkdir(parents=True)
    (custom_dir / "store_camera_1.mp4").write_bytes(b"fake-video-bytes")
    (custom_dir / "notes.txt").write_text("not a video")  # should be ignored

    locator = DatasetLocator()
    result = locator.scan()

    video_entries = result.by_type(DatasetType.CUSTOM_VIDEO)
    assert len(video_entries) == 1
    assert video_entries[0].name == "store_camera_1.mp4"
