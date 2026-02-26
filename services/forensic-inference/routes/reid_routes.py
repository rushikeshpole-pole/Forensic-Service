from __future__ import annotations
import io
import logging
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from PIL import Image

logger = logging.getLogger(__name__)
router = APIRouter()

_PERSON_TRANSFORM = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_VEHICLE_TRANSFORM = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _encode_crop(model, transform, image_bytes: bytes, device: str) -> List[float]:
    """Shared crop encoding logic."""
    pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model(tensor)
        features = F.normalize(features, p=2, dim=1)
    return features.squeeze(0).cpu().float().numpy().tolist()


@router.post("/reid/person")
async def reid_person(request: Request, file: UploadFile = File(...)):
    """
    Encode a person crop using OSNet ReID.
    Upload a cropped person image as multipart/form-data field "file".

    Response:
        { "vector": [...512 floats...], "dim": 512 }
    """
    model = request.app.state.person_reid
    device = request.app.state.device

    if model is None:
        raise HTTPException(status_code=503, detail="Person ReID model not loaded")

    try:
        contents = await file.read()
        vector = _encode_crop(model, _PERSON_TRANSFORM, contents, device)
        return {"vector": vector, "dim": len(vector)}
    except Exception as e:
        logger.exception(f"Person ReID failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/reid/vehicle")
async def reid_vehicle(request: Request, file: UploadFile = File(...)):
    """
    Encode a vehicle crop using OSNet ReID.
    Upload a cropped vehicle image as multipart/form-data field "file".

    Response:
        { "vector": [...512 floats...], "dim": 512 }
    """
    model = request.app.state.vehicle_reid
    device = request.app.state.device

    if model is None:
        raise HTTPException(status_code=503, detail="Vehicle ReID model not loaded")

    try:
        contents = await file.read()
        vector = _encode_crop(model, _VEHICLE_TRANSFORM, contents, device)
        return {"vector": vector, "dim": len(vector)}
    except Exception as e:
        logger.exception(f"Vehicle ReID failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
