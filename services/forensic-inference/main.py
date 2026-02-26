from __future__ import annotations
import logging
import os
import sys

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

import torch
import open_clip
from PIL import Image
import numpy as np
import torch.nn.functional as F
import torchvision.transforms as T

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Forensic Inference Service",
    description="CLIP text/image encoding and ReID for gallery search",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------
# Global model state (loaded at startup)
# -----------------------------------------------------------------------
_clip_model = None
_clip_preprocess = None
_clip_tokenizer = None
_person_reid_model = None
_vehicle_reid_model = None
_device = "cpu"


@app.on_event("startup")
async def startup_event():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    global _person_reid_model, _vehicle_reid_model, _device

    # Inference sidecar always uses CPU -- GPU is reserved for the worker
    _device = "cpu"

    clip_model_name = os.environ.get("FRAME_EMBED_MODEL", "ViT-B-32")
    logger.info(f"Loading CLIP {clip_model_name} on CPU...")
    _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
        clip_model_name, pretrained="openai"
    )
    _clip_tokenizer = open_clip.get_tokenizer(clip_model_name)
    _clip_model = _clip_model.to(_device)
    _clip_model.eval()
    logger.info("CLIP loaded on CPU")

    reid_model_name = os.environ.get("REID_PERSON_MODEL", "osnet_x1_0")
    logger.info(f"Loading OSNet {reid_model_name} on CPU...")
    try:
        import torchreid
        _person_reid_model = torchreid.models.build_model(
            name=reid_model_name, num_classes=1000, pretrained=True
        )
        _person_reid_model = _person_reid_model.to(_device)
        _person_reid_model.eval()

        vehicle_reid_name = os.environ.get("REID_VEHICLE_MODEL", "osnet_x1_0")
        _vehicle_reid_model = torchreid.models.build_model(
            name=vehicle_reid_name, num_classes=1000, pretrained=True
        )
        _vehicle_reid_model = _vehicle_reid_model.to(_device)
        _vehicle_reid_model.eval()
        logger.info("OSNet ReID models loaded on CPU")
    except ImportError:
        logger.warning("torchreid not installed -- ReID endpoints will return 500")

    # Make models available to route modules
    app.state.clip_model = _clip_model
    app.state.clip_preprocess = _clip_preprocess
    app.state.clip_tokenizer = _clip_tokenizer
    app.state.person_reid = _person_reid_model
    app.state.vehicle_reid = _vehicle_reid_model
    app.state.device = _device

    logger.info("Inference service ready")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "clip_loaded": _clip_model is not None,
        "reid_loaded": _person_reid_model is not None,
        "device": _device,
    }


# Register routers
from routes.embedding_routes import router as embed_router
from routes.reid_routes import router as reid_router

app.include_router(embed_router, prefix="/inference")
app.include_router(reid_router, prefix="/inference")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("INFERENCE_PORT", "8001"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
