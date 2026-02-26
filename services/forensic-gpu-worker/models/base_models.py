from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class Detection:
    """Represents a single object detection result."""
    class_name: str
    confidence: float
    # Pixel coordinates: [x1, y1, x2, y2]
    bbox_px: List[float]
    # Normalized [0-1] coordinates filled later by normalize_bbox()
    bbox_norm: List[float] = field(default_factory=list)
    # GPS coordinates filled later by pixel_to_gps()
    gps: Optional[dict] = None


class BaseDetector(ABC):
    """Abstract base class for object detectors."""

    @abstractmethod
    def detect(self, image_rgb: np.ndarray) -> List[Detection]:
        """
        Run detection on a single RGB image.
        Args:
            image_rgb: HxWx3 uint8 numpy array in RGB format
        Returns:
            List of Detection objects with bbox_px filled
        """
        pass

    @abstractmethod
    def detect_batch(self, images_rgb: List[np.ndarray]) -> List[List[Detection]]:
        """
        Run detection on a batch of RGB images.
        Returns list of detection lists, one per image.
        """
        pass


class BaseEmbeddingModel(ABC):
    """Abstract base class for frame/image embedding models."""

    @property
    @abstractmethod
    def vector_dim(self) -> int:
        """Return the output vector dimensionality."""
        pass

    @abstractmethod
    def encode_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Encode a single RGB image to a normalized embedding vector.
        Returns (D,) float32 L2-normalized numpy array.
        """
        pass

    @abstractmethod
    def encode_image_batch(self, images_rgb: List[np.ndarray]) -> np.ndarray:
        """
        Encode a batch of RGB images.
        Returns (N, D) float32 L2-normalized numpy array.
        """
        pass

    @abstractmethod
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode a text string to a normalized embedding vector.
        Returns (D,) float32 L2-normalized numpy array.
        """
        pass


class BaseReIDModel(ABC):
    """Abstract base class for Re-Identification models."""

    @property
    @abstractmethod
    def vector_dim(self) -> int:
        pass

    @abstractmethod
    def encode(self, crop_rgb: np.ndarray) -> np.ndarray:
        """
        Encode a single cropped RGB image to a ReID embedding.
        Returns (D,) float32 L2-normalized numpy array.
        """
        pass

    @abstractmethod
    def encode_batch(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        """
        Encode a batch of RGB crops.
        Returns (N, D) float32 L2-normalized numpy array.
        """
        pass
