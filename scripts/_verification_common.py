"""
Shared helpers for the `scripts/verify_*.py` CLIs.

Both `verify_detection.py` and `verify_tracking.py` need the exact
same "find a real video, or fall back to a synthetic pipeline-only
smoketest clip" logic — pulled out here once instead of maintained as
two copies that could quietly drift apart.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ai_engine.detection.dataset_locator import DatasetLocator, DatasetType
from config.settings import settings

_DEMO_CLIP_NAME = "_pipeline_smoketest.mp4"
_DEMO_WIDTH, _DEMO_HEIGHT, _DEMO_FPS, _DEMO_FRAME_COUNT = 320, 240, 10, 30


def find_real_video(explicit_path: str | None) -> Path | None:
    """Returns an explicit path if it exists, else the first custom video under datasets/."""
    if explicit_path:
        path = Path(explicit_path)
        return path if path.exists() else None

    locator = DatasetLocator()
    locator.ensure_directories_exist()
    result = locator.scan()
    custom_videos = result.by_type(DatasetType.CUSTOM_VIDEO)
    return custom_videos[0].path if custom_videos else None


def generate_synthetic_demo_clip() -> Path:
    """
    Creates a short synthetic clip with a moving rectangle, purely to
    exercise the read -> detect -> annotate -> write pipeline when no
    real video is available. This does NOT validate detection accuracy
    (a plain rectangle is not a person YOLO will recognize) — only
    that the pipeline runs correctly end-to-end. The caller is
    responsible for deleting it afterwards (it's a throwaway smoketest
    artifact, not something the repo should accumulate).
    """
    demo_dir = settings.dataset.root_dir / "custom_videos"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_path = demo_dir / _DEMO_CLIP_NAME

    writer = cv2.VideoWriter(
        str(demo_path), cv2.VideoWriter_fourcc(*"mp4v"), _DEMO_FPS, (_DEMO_WIDTH, _DEMO_HEIGHT)
    )
    for i in range(_DEMO_FRAME_COUNT):
        frame = np.full((_DEMO_HEIGHT, _DEMO_WIDTH, 3), 40, dtype=np.uint8)
        x = 20 + i * 6
        cv2.rectangle(frame, (x, 60), (x + 40, 180), (180, 180, 180), thickness=-1)
        writer.write(frame)
    writer.release()
    return demo_path
