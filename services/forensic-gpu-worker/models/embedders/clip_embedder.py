from __future__ import annotations
import logging
from typing import List, Optional

import numpy as np
import torch
import open_clip
from PIL import Image

from models.base_models import BaseEmbeddingModel

logger = logging.getLogger(__name__)


class CLIPEmbedder(BaseEmbeddingModel):
    """
    CLIP ViT-B/32 embedder using open_clip.
    Encodes images AND text into the same 512-dimensional space.
    Both image and text vectors are L2-normalized so cosine similarity
    equals dot product. This enables zero-shot text-to-image search.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model_name = model_name

        logger.info(f"Loading CLIP {model_name} (pretrained={pretrained}) on {device}")
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self._model = self._model.to(device)
        self._model.eval()
        logger.info(f"CLIP loaded. Vector dim: {self.vector_dim}")

    @property
    def vector_dim(self) -> int:
        return 512

    def _preprocess_image(self, image_rgb: np.ndarray) -> torch.Tensor:
        pil_img = Image.fromarray(image_rgb.astype(np.uint8))
        return self._preprocess(pil_img)

    def encode_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """Encode a single RGB image. Returns (512,) float32 L2-normalized."""
        tensor = self._preprocess_image(image_rgb).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            features = self._model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze(0).cpu().float().numpy()

    def encode_image_batch(self, images_rgb: List[np.ndarray]) -> np.ndarray:
        """Encode a batch of RGB images. Returns (N, 512) float32 L2-normalized."""
        if not images_rgb:
            return np.zeros((0, self.vector_dim), dtype=np.float32)
        tensors = torch.stack(
            [self._preprocess_image(img) for img in images_rgb]
        ).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            features = self._model.encode_image(tensors)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()

    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode a text string. Returns (512,) float32 L2-normalized.
        Same embedding space as encode_image — enables zero-shot search.
        """
        tokens = self._tokenizer([text]).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze(0).cpu().float().numpy()

    def encode_text_batch(self, texts: List[str]) -> np.ndarray:
        """Encode a batch of text strings. Returns (N, 512) float32."""
        if not texts:
            return np.zeros((0, self.vector_dim), dtype=np.float32)
        tokens = self._tokenizer(texts).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            features = self._model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().float().numpy()
