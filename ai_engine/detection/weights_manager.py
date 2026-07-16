"""
Model weight resolution.

Weight files are large binaries and, like datasets, are never
committed to the repository (see `.gitignore`). This module resolves
the configured weight path at runtime:

    1. If the file already exists locally, use it.
    2. Otherwise, attempt to download it via Ultralytics' built-in
       auto-download (pulls the official pretrained checkpoint).
    3. If that also fails (e.g. no internet access), raise a
       `ModelWeightsUnavailableError` with clear instructions instead
       of letting a cryptic exception propagate.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelWeightsUnavailableError(RuntimeError):
    """Raised when YOLO weights cannot be found locally or downloaded."""


def resolve_weights_path(configured_path: Path, model_name: str = "yolo11n.pt") -> Path:
    """
    Returns a local filesystem path to usable YOLO weights, downloading
    them if necessary.

    Args:
        configured_path: Path from settings.yolo.model_path.
        model_name: Ultralytics model identifier used for auto-download
            (e.g. "yolo11n.pt" — the small/fast variant).
    """
    if configured_path.exists():
        logger.info("Using existing YOLO weights at %s", configured_path)
        return configured_path

    logger.warning(
        "YOLO weights not found at %s — attempting automatic download of %s",
        configured_path,
        model_name,
    )
    configured_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        # Local import: keeps ultralytics an optional/lazy dependency
        # for any code path that never needs to load a model.
        from ultralytics import YOLO

        downloaded = YOLO(model_name)  # triggers Ultralytics' own auto-download
        downloaded_path = Path(downloaded.ckpt_path or model_name)

        if downloaded_path.exists() and downloaded_path != configured_path:
            shutil.copy(downloaded_path, configured_path)

        if not configured_path.exists() and downloaded_path.exists():
            return downloaded_path

        if not configured_path.exists():
            raise FileNotFoundError(str(configured_path))

        logger.info("Downloaded YOLO weights to %s", configured_path)
        return configured_path

    except Exception as exc:  # noqa: BLE001 - intentionally broad, converted below
        raise ModelWeightsUnavailableError(
            "Could not find or download YOLO weights.\n\n"
            f"Expected location: {configured_path}\n\n"
            "How to fix:\n"
            f"  1. Download '{model_name}' manually from "
            "https://github.com/ultralytics/assets/releases and place it "
            f"at {configured_path}, or\n"
            "  2. Ensure this machine has internet access so Ultralytics "
            "can auto-download it on first run.\n\n"
            f"Underlying error: {type(exc).__name__}: {exc}"
        ) from exc
