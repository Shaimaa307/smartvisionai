"""
Detector interface.

Defines the contract every detection backend must satisfy. The rest of
the AI engine (and the video processor) depends only on this
interface, never on Ultralytics/YOLO directly — swapping the model
later (a different YOLO version, a different framework entirely) means
writing one new class, not touching any calling code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ai_engine.detection.schemas import Detection


class BaseDetector(ABC):
    """Contract for all object detectors used by the platform."""

    @abstractmethod
    def detect(self, frame: np.ndarray) -> list[Detection]:
        """
        Run detection on a single BGR frame (as produced by OpenCV)
        and return the list of detections found in it.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def device(self) -> str:
        """The compute device this detector is running on (e.g. 'cpu', 'cuda:0')."""
        raise NotImplementedError
