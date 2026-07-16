"""
Dataset Locator
===============

The repository never ships with datasets committed to source control
(they are large binary assets and belong in `datasets/`, which is
git-ignored). Instead, this module inspects the `datasets/` directory
at runtime and reports what is actually available on disk, so the rest
of the platform can adapt gracefully instead of crashing.

Supported sources:
    - MOT17   (datasets/MOT17/...)
    - MOT20   (datasets/MOT20/...)
    - Custom video files (datasets/custom_videos/*.mp4, *.avi, ...)
    - RTSP streams (not filesystem-based; validated separately)

If nothing is found, `DatasetLocator.describe_missing()` returns a
human-readable message explaining exactly how to fix it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from config.settings import settings

logger = logging.getLogger(__name__)


class DatasetType(str, Enum):
    MOT17 = "MOT17"
    MOT20 = "MOT20"
    CUSTOM_VIDEO = "CUSTOM_VIDEO"


@dataclass
class DatasetEntry:
    """A single discovered dataset asset."""

    dataset_type: DatasetType
    name: str
    path: Path
    sequence_count: int | None = None  # for MOT-style datasets (number of sequences)


@dataclass
class DatasetScanResult:
    """Aggregate result of scanning the datasets/ directory."""

    entries: list[DatasetEntry] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return len(self.entries) == 0

    def by_type(self, dataset_type: DatasetType) -> list[DatasetEntry]:
        return [e for e in self.entries if e.dataset_type == dataset_type]


class DatasetLocator:
    """
    Scans the configured datasets root directory and reports what is
    available, without ever requiring the data to be pre-committed to
    the repository.
    """

    def __init__(self) -> None:
        self._root = settings.dataset.root_dir
        self._mot17_dir = self._root / settings.dataset.mot17_subdir
        self._mot20_dir = self._root / settings.dataset.mot20_subdir
        self._custom_dir = self._root / settings.dataset.custom_videos_subdir
        self._video_extensions = settings.dataset.supported_video_extensions

    def ensure_directories_exist(self) -> None:
        """Create the expected empty folder skeleton if it's missing."""
        for path in (self._mot17_dir, self._mot20_dir, self._custom_dir):
            path.mkdir(parents=True, exist_ok=True)

    def scan(self) -> DatasetScanResult:
        """Scan datasets/ and return everything currently available."""
        result = DatasetScanResult()
        result.entries.extend(self._scan_mot_style(self._mot17_dir, DatasetType.MOT17))
        result.entries.extend(self._scan_mot_style(self._mot20_dir, DatasetType.MOT20))
        result.entries.extend(self._scan_custom_videos(self._custom_dir))

        if result.is_empty:
            logger.warning("No datasets detected under %s", self._root)
        else:
            logger.info("Detected %d dataset asset(s) under %s", len(result.entries), self._root)

        return result

    def _scan_mot_style(self, directory: Path, dataset_type: DatasetType) -> list[DatasetEntry]:
        if not directory.exists():
            return []

        entries: list[DatasetEntry] = []
        for sequence_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
            # A valid MOT sequence directory typically contains img1/ and seqinfo.ini
            has_frames = (sequence_dir / "img1").exists()
            has_seqinfo = (sequence_dir / "seqinfo.ini").exists()
            if has_frames or has_seqinfo:
                entries.append(
                    DatasetEntry(
                        dataset_type=dataset_type,
                        name=sequence_dir.name,
                        path=sequence_dir,
                    )
                )
        return entries

    def _scan_custom_videos(self, directory: Path) -> list[DatasetEntry]:
        if not directory.exists():
            return []

        entries: list[DatasetEntry] = []
        for video_file in sorted(directory.iterdir()):
            if video_file.is_file() and video_file.suffix.lower() in self._video_extensions:
                entries.append(
                    DatasetEntry(
                        dataset_type=DatasetType.CUSTOM_VIDEO,
                        name=video_file.name,
                        path=video_file,
                    )
                )
        return entries

    def describe_missing(self) -> str:
        """
        Human-readable instructions shown to the user when no dataset
        is found, explaining exactly where to place data.
        """
        return (
            "No datasets were found.\n\n"
            f"Expected locations (relative to project root):\n"
            f"  - {self._mot17_dir.relative_to(self._root.parent)}/<sequence_name>/  "
            "(with img1/ and seqinfo.ini, e.g. MOT17-02-FRCNN)\n"
            f"  - {self._mot20_dir.relative_to(self._root.parent)}/<sequence_name>/  "
            "(same structure as MOT17)\n"
            f"  - {self._custom_dir.relative_to(self._root.parent)}/*.mp4 (.avi, .mov, .mkv)\n\n"
            "How to get data:\n"
            "  1. MOT17 / MOT20: download from https://motchallenge.net/ and extract\n"
            "     each sequence folder into the corresponding directory above.\n"
            "  2. Custom videos: copy any .mp4/.avi/.mov/.mkv file into "
            f"{self._custom_dir.name}/.\n"
            "  3. RTSP streams: no files needed — configure the stream URL via the\n"
            "     RTSP_STREAM_URL environment variable or the /api/streams endpoint.\n\n"
            "Datasets are intentionally excluded from version control (see .gitignore)."
        )


def get_available_datasets_or_raise() -> DatasetScanResult:
    """
    Convenience helper for startup / CLI scripts: scans datasets/ and
    logs a clear warning (never crashes) if nothing is found.
    """
    locator = DatasetLocator()
    locator.ensure_directories_exist()
    result = locator.scan()
    if result.is_empty:
        logger.warning(locator.describe_missing())
    return result
