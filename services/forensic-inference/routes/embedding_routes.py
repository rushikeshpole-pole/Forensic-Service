from __future__ import annotations
import io
import logging
from typing import List, Optional

import numpy as np
import torch
from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter()


class TextEmbedRequest(BaseModel):
    text: str


class TextEmbedResponse(BaseModel):
    vector: List[float]
    dim: int


class ImageEmbedResponse(BaseModel):
    vector: List[float]
    dim: int


@router.post("/clip/text", response_model=TextEmbedResponse)
async def embed_text(body: TextEmbedRequest, request: Request):
    """
    Encode a text string using CLIP text encoder.
    Returns a 512-dimensional L2-normalized vector.

    Request body:
        { "text": "red car parked near building" }

    Response:
        { "vector": [...512 floats...], "dim": 512 }
    """
    clip_model = request.app.state.clip_model
    tokenizer = request.app.state.clip_tokenizer
    device = request.app.state.device

    if clip_model is None:
        raise HTTPException(status_code=503, detail="CLIP model not loaded")

    try:
        tokens = tokenizer([body.text]).to(device)
        with torch.no_grad():
            features = clip_model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        vector = features.squeeze(0).cpu().float().numpy().tolist()
        return {"vector": vector, "dim": len(vector)}
    except Exception as e:
        logger.exception(f"Text embedding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/clip/image", response_model=ImageEmbedResponse)
async def embed_image(request: Request, file: UploadFile = File(...)):
    """
    Encode an uploaded image using CLIP image encoder.
    Returns a 512-dimensional L2-normalized vector.

    Use multipart/form-data with field name "file".

    Response:
        { "vector": [...512 floats...], "dim": 512 }
    """
    clip_model = request.app.state.clip_model
    preprocess = request.app.state.clip_preprocess
    device = request.app.state.device

    if clip_model is None:
        raise HTTPException(status_code=503, detail="CLIP model not loaded")

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        tensor = preprocess(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            features = clip_model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)

        vector = features.squeeze(0).cpu().float().numpy().tolist()
        return {"vector": vector, "dim": len(vector)}
    except Exception as e:
        logger.exception(f"Image embedding failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
