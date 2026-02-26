from __future__ import annotations
import logging
import os
from typing import List

import numpy as np
from ultralytics import YOLO

from models.base_models import BaseDetector, Detection

logger = logging.getLogger(__name__)

# Vehicle class names recognized by YOLO world models
VEHICLE_CLASSES = {"car", "truck", "bus", "van", "motorcycle", "bicycle"}

# All target classes to detect
TARGET_CLASSES = [
    "person", "car", "truck", "bus", "van",
    "motorcycle", "bicycle", "boat", "airplane",
]


class YOLOeDetector(BaseDetector):
    """
    YOLOv8-World detector using ultralytics.
    Uses yolov8m-worldv2.pt by default (swappable via DETECTOR_MODEL env var).
    Supports batch inference for video pipeline efficiency.
    """

    def __init__(
        self,
        model_path: str = "yolov8m-worldv2.pt",
        confidence_threshold: float = 0.45,
        device: str = "cuda",
    ):
        self.confidence_threshold = float(
            os.environ.get("YOLO_CONFIDENCE_THRESHOLD", confidence_threshold)
        )
        self.device = device

        logger.info(f"Loading YOLO detector: {model_path} on {device}")
        self._model = YOLO(model_path)
        self._model.set_classes(TARGET_CLASSES)
        logger.info(f"YOLO loaded. Confidence threshold: {self.confidence_threshold}")

    def _results_to_detections(self, result, img_width: int, img_height: int) -> List[Detection]:
        """Convert ultralytics result to Detection objects."""
        detections = []
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes = result.boxes
        for i in range(len(boxes)):
            conf = float(boxes.conf[i].item())
            if conf < self.confidence_threshold:
                continue

            cls_id = int(boxes.cls[i].item())
            class_name = result.names.get(cls_id, f"class_{cls_id}")

            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            # Clamp to image bounds
            x1 = max(0.0, min(float(x1), img_width))
            y1 = max(0.0, min(float(y1), img_height))
            x2 = max(0.0, min(float(x2), img_width))
            y2 = max(0.0, min(float(y2), img_height))

            detections.append(Detection(
                class_name=class_name,
                confidence=conf,
                bbox_px=[x1, y1, x2, y2],
            ))

        return detections

    def detect(self, image_rgb: np.ndarray) -> List[Detection]:
        """Detect objects in a single RGB image."""
        h, w = image_rgb.shape[:2]
        results = self._model.predict(
            image_rgb,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
            half=True,
        )
        if not results:
            return []
        return self._results_to_detections(results[0], w, h)

    def detect_batch(self, images_rgb: List[np.ndarray]) -> List[List[Detection]]:
        """Detect objects in a batch of RGB images."""
        if not images_rgb:
            return []

        results = self._model.predict(
            images_rgb,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
            half=True,
        )

        all_detections = []
        for idx, result in enumerate(results):
            h, w = images_rgb[idx].shape[:2]
            all_detections.append(self._results_to_detections(result, w, h))

        return all_detections
