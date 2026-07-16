"""
YOLO11-based person detector.

Wraps Ultralytics YOLO behind the `BaseDetector` interface. This is
the only file in the codebase that imports `ultralytics` directly —
everything else (video processor, services, API) depends on
`BaseDetector`, so the model implementation can change without
touching any caller.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import numpy as np

from ai_engine.detection.base_detector import BaseDetector
from ai_engine.detection.schemas import BoundingBox, Detection
from ai_engine.detection.weights_manager import resolve_weights_path
from config.settings import settings

logger = logging.getLogger(__name__)

# COCO class id for "person" — the pretrained checkpoint's class map.
_PERSON_CLASS_ID: Final[int] = 0
_PERSON_CLASS_NAME: Final[str] = "person"


def _resolve_device(requested: str) -> str:
    """Automatic GPU/CPU selection, honoring an explicit override."""
    if requested in ("cpu", "cuda"):
        return requested

    try:
        import torch

        if torch.cuda.is_available():
            logger.info("CUDA GPU detected — using device 'cuda:0'")
            return "cuda:0"
    except ImportError:
        pass

    logger.info("No GPU available (or torch not installed) — using device 'cpu'")
    return "cpu"


class YOLODetector(BaseDetector):
    """
    Person detector backed by Ultralytics YOLO11.

    Confidence/IoU thresholds, inference resolution, and false-positive
    filtering are read from `settings.yolo` by default, but can all be
    overridden per-instance (useful for tests or per-camera tuning
    later — e.g. a wide-area crowd-monitoring camera wanting a larger
    `image_size` for small/distant subjects).
    """

    def __init__(
        self,
        model_path: str | None = None,
        confidence_threshold: float | None = None,
        iou_threshold: float | None = None,
        device: str | None = None,
        image_size: int | None = None,
        max_detections: int | None = None,
        agnostic_nms: bool | None = None,
        min_box_area: float | None = None,
    ) -> None:
        from ultralytics import YOLO

        resolved_path = resolve_weights_path(
            Path(model_path) if model_path else settings.yolo.model_path
        )

        self._confidence_threshold = confidence_threshold or settings.yolo.confidence_threshold
        self._iou_threshold = iou_threshold or settings.yolo.iou_threshold
        self._device = _resolve_device(device or settings.yolo.device)
        self._image_size = image_size or settings.yolo.image_size
        self._max_detections = max_detections or settings.yolo.max_detections
        self._agnostic_nms = (
            settings.yolo.agnostic_nms if agnostic_nms is None else agnostic_nms
        )
        # `or` would treat an explicit 0 (disable the filter) as "unset" —
        # min_box_area needs the None-check to stay overridable to 0.
        self._min_box_area = (
            settings.yolo.min_box_area if min_box_area is None else min_box_area
        )

        logger.info(
            "Loading YOLO model from %s (device=%s, confidence=%.2f, iou=%.2f, imgsz=%d)",
            resolved_path,
            self._device,
            self._confidence_threshold,
            self._iou_threshold,
            self._image_size,
        )
        self._model = YOLO(str(resolved_path))
        self._model.to(self._device)

    @property
    def device(self) -> str:
        return self._device

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Runs YOLO on a single BGR frame and returns person detections only."""
        results = self._model.predict(
            source=frame,
            classes=[_PERSON_CLASS_ID],
            conf=self._confidence_threshold,
            iou=self._iou_threshold,
            imgsz=self._image_size,
            max_det=self._max_detections,
            agnostic_nms=self._agnostic_nms,
            device=self._device,
            verbose=False,
        )

        if not results or results[0].boxes is None:
            return []

        return [
            detection
            for detection in self._to_detections(results[0].boxes)
            if self._passes_false_positive_filter(detection)
        ]

    def _to_detections(self, boxes) -> list[Detection]:
        """Converts Ultralytics' `Boxes` rows into our own `Detection` schema."""
        detections: list[Detection] = []
        for box in boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            detections.append(
                Detection(
                    class_name=_PERSON_CLASS_NAME,
                    confidence=confidence,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
        return detections

    def _passes_false_positive_filter(self, detection: Detection) -> bool:
        """
        Cheap final gate applied after NMS: drops boxes too tiny to be a
        real, useful person detection (background clutter, motion noise,
        compression artifacts) that a confidence threshold alone doesn't
        always catch. A no-op when `min_box_area` is 0.
        """
        if self._min_box_area <= 0:
            return True

        bbox = detection.bbox
        area = bbox.width * bbox.height
        if area < self._min_box_area:
            logger.debug(
                "Dropping detection with area %.1f < min_box_area %.1f", area, self._min_box_area
            )
            return False
        return True
