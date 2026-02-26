from __future__ import annotations
import json
import logging
import os
from typing import Optional

import torch

from models.embedders.clip_embedder import CLIPEmbedder
from models.detectors.yoloe_detector import YOLOeDetector
from models.reid.osnet_reid import OSNetReID

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Central manager for all GPU models.
    Loads models based on environment variable config.
    Optionally publishes active model config to Redis for introspection.
    """

    def __init__(self):
        self.detector: Optional[YOLOeDetector] = None
        self.frame_embedder: Optional[CLIPEmbedder] = None
        self.person_reid: Optional[OSNetReID] = None
        self.vehicle_reid: Optional[OSNetReID] = None

        self.detector_model = os.environ.get("DETECTOR_MODEL", "yolov8m-worldv2.pt")
        self.frame_embed_model = os.environ.get("FRAME_EMBED_MODEL", "ViT-B-32")
        self.reid_person_model = os.environ.get("REID_PERSON_MODEL", "osnet_x1_0")
        self.reid_vehicle_model = os.environ.get("REID_VEHICLE_MODEL", "osnet_x1_0")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"ModelManager using device: {self.device}")

    def load_all(self, redis_client=None) -> None:
        """
        Load all models. Call once at startup before starting the worker.
        Order matters: CLIP first (largest), then YOLO, then ReID.
        """
        logger.info("=== Loading all models ===")

        # 1. CLIP frame embedder
        logger.info(f"Loading CLIP: {self.frame_embed_model}")
        self.frame_embedder = CLIPEmbedder(
            model_name=self.frame_embed_model,
            pretrained="openai",
            device=self.device,
        )

        # 2. YOLO detector
        logger.info(f"Loading YOLO: {self.detector_model}")
        self.detector = YOLOeDetector(
            model_path=self.detector_model,
            device=self.device,
        )

        # 3. Person ReID -- portrait input (256 H x 128 W)
        logger.info(f"Loading person ReID: {self.reid_person_model}")
        self.person_reid = OSNetReID(
            model_name=self.reid_person_model,
            input_size=(256, 128),
            device=self.device,
        )

        # 4. Vehicle ReID -- square input (256 x 256)
        logger.info(f"Loading vehicle ReID: {self.reid_vehicle_model}")
        self.vehicle_reid = OSNetReID(
            model_name=self.reid_vehicle_model,
            input_size=(256, 256),
            device=self.device,
        )

        logger.info("=== All models loaded ===")

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            logger.info(f"VRAM: allocated={allocated:.2f}GB reserved={reserved:.2f}GB")

        if redis_client is not None:
            config = {
                "frame_model": self.frame_embed_model,
                "frame_dim": self.frame_embedder.vector_dim,
                "reid_model": self.reid_person_model,
                "reid_dim": self.person_reid.vector_dim,
                "detector_model": self.detector_model,
                "device": self.device,
            }
            try:
                redis_client.set("forensic:active_config", json.dumps(config))
                logger.info(f"Published active config to Redis: {config}")
            except Exception as e:
                logger.warning(f"Could not write config to Redis: {e}")
