from __future__ import annotations
import logging
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

logger = logging.getLogger(__name__)


def _build_transforms(input_size: Tuple[int, int]) -> T.Compose:
    """Build standard ImageNet normalization transform for ReID."""
    return T.Compose([
        T.Resize(input_size),        # input_size is (H, W)
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class OSNetReID:
    """
    OSNet Re-Identification model using torchreid.
    Encodes person or vehicle crops into 512-dimensional embeddings.
    Vectors are L2-normalized for cosine similarity search in Qdrant.

    Input sizes:
        person:  (256, 128) -- H x W (portrait rectangle)
        vehicle: (256, 256) -- H x W (square)
    """

    def __init__(
        self,
        model_name: str = "osnet_x1_0",
        input_size: Tuple[int, int] = (256, 128),
        device: Optional[str] = None,
        num_classes: int = 1000,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name
        self.input_size = input_size
        self._transforms = _build_transforms(input_size)

        logger.info(f"Loading OSNet {model_name} (input {input_size}) on {device}")

        try:
            import torchreid
        except ImportError:
            raise ImportError(
                "torchreid not installed. Run:\n"
                "pip install git+https://github.com/KaiyangZhou/deep-person-reid.git"
            )

        self._model = torchreid.models.build_model(
            name=model_name,
            num_classes=num_classes,
            pretrained=True,
        )
        self._model = self._model.to(device)
        self._model.eval()
        logger.info(f"OSNet loaded. Vector dim: {self.vector_dim}")

    @property
    def vector_dim(self) -> int:
        return 512

    def _preprocess(self, crop_rgb: np.ndarray) -> torch.Tensor:
        """Convert numpy RGB crop to normalized tensor."""
        if crop_rgb.dtype != np.uint8:
            crop_rgb = np.clip(crop_rgb, 0, 255).astype(np.uint8)
        h, w = crop_rgb.shape[:2]
        # Handle tiny crops gracefully
        if h < 10 or w < 10:
            crop_rgb = np.array(
                Image.fromarray(crop_rgb).resize((max(w, 10), max(h, 10)))
            )
        pil_img = Image.fromarray(crop_rgb)
        return self._transforms(pil_img)

    def encode(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Encode a single RGB crop. Returns (512,) float32 L2-normalized."""
        tensor = self._preprocess(crop_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad():
            features = self._model(tensor)
            features = F.normalize(features, p=2, dim=1)
        return features.squeeze(0).cpu().float().numpy()

    def encode_batch(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        """Encode a batch of RGB crops. Returns (N, 512) float32 L2-normalized."""
        if not crops_rgb:
            return np.zeros((0, self.vector_dim), dtype=np.float32)

        tensors = torch.stack(
            [self._preprocess(c) for c in crops_rgb]
        ).to(self.device)

        with torch.no_grad():
            features = self._model(tensors)
            features = F.normalize(features, p=2, dim=1)

        return features.cpu().float().numpy()
