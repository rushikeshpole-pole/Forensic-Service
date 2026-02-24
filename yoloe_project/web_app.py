#!/usr/bin/env python3
"""
YOLOE Web Dashboard with Detailed Metrics
==========================================
"""

import os
import gc
import uuid
import time
import json
import hashlib
import queue
import numpy as np
import cv2
import psutil
import torch
import threading
import shutil
import logging
import yaml
from typing import Any, Dict
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from datetime import datetime
from PIL import Image
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, Range, MatchValue, MatchAny
from tracking import TrackingState
from geo_utils import (CAMERA_SPECS, build_intrinsic_matrix, build_rotation_matrix,
                        pixel_to_latlon, compute_frame_footprint, compute_object_geolocations)

app = Flask(__name__)

BASE_DIR = Path(__file__).parent.absolute()
DEFAULT_CONFIG_PATH = BASE_DIR / "config.yaml"


def _env_bool(value, default=False):
    if value is None:
        return default
    return str(value).lower() in ("1", "true", "yes", "on")


def _env_float(value, default):
    try:
        return float(value)
    except Exception:
        return default


def _env_int(value, default):
    try:
        return int(value)
    except Exception:
        return default


def load_config() -> Dict[str, Any]:
    cfg = {}
    if DEFAULT_CONFIG_PATH.exists():
        with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    # Env overrides
    cfg.setdefault("app", {})
    cfg["app"]["max_upload_mb"] = _env_int(os.getenv("APP_MAX_UPLOAD_MB"), cfg["app"].get("max_upload_mb", 200))
    cfg["app"]["log_level"] = os.getenv("APP_LOG_LEVEL", cfg["app"].get("log_level", "INFO"))

    cfg.setdefault("indexing", {})
    cfg["indexing"]["fps"] = _env_float(os.getenv("INDEX_FPS"), cfg["indexing"].get("fps", 1))
    cfg["indexing"]["conf_thres"] = _env_float(os.getenv("INDEX_CONF"), cfg["indexing"].get("conf_thres", 0.25))
    cfg["indexing"]["frame_interval_limit"] = _env_int(
        os.getenv("INDEX_FRAME_INTERVAL_LIMIT"),
        cfg["indexing"].get("frame_interval_limit", 10)
    )

    cfg.setdefault("models", {})
    cfg["models"].setdefault("detector", {})
    cfg["models"]["detector"]["type"] = os.getenv(
        "DETECTOR_TYPE", cfg["models"]["detector"].get("type", "yoloe_prompt_free")
    )
    cfg["models"]["detector"]["weights"] = os.getenv(
        "DETECTOR_WEIGHTS", cfg["models"]["detector"].get("weights", "yoloe-11s-seg-pf.pt")
    )
    cfg["models"].setdefault("verifier", {})
    cfg["models"]["verifier"]["enabled"] = _env_bool(
        os.getenv("VERIFIER_ENABLED"), cfg["models"]["verifier"].get("enabled", False)
    )
    cfg["models"]["verifier"]["type"] = os.getenv(
        "VERIFIER_TYPE", cfg["models"]["verifier"].get("type", "grounding_dino")
    )
    cfg["models"].setdefault("embeddings", {})
    cfg["models"]["embeddings"]["use_openclip"] = _env_bool(
        os.getenv("USE_OPENCLIP"), cfg["models"]["embeddings"].get("use_openclip", True)
    )
    cfg["models"]["embeddings"]["openclip_model"] = os.getenv(
        "OPENCLIP_MODEL", cfg["models"]["embeddings"].get("openclip_model", "ViT-B-32")
    )
    cfg["models"]["embeddings"]["openclip_pretrained"] = os.getenv(
        "OPENCLIP_PRETRAINED", cfg["models"]["embeddings"].get("openclip_pretrained", "laion2b_s34b_b79k")
    )
    cfg["models"]["embeddings"]["use_qwen3_vl_embed"] = _env_bool(
        os.getenv("USE_QWEN3_VL_EMBED"), cfg["models"]["embeddings"].get("use_qwen3_vl_embed", False)
    )
    cfg["models"]["embeddings"]["qwen3_embed_model"] = os.getenv(
        "QWEN3_EMBED_MODEL", cfg["models"]["embeddings"].get("qwen3_embed_model", "Qwen/Qwen3-VL-Embedding-2B")
    )
    cfg["models"]["embeddings"]["qwen3_embed_dim"] = _env_int(
        os.getenv("QWEN3_EMBED_DIM"), cfg["models"]["embeddings"].get("qwen3_embed_dim", 2048)
    )
    cfg["models"]["embeddings"]["use_dinov2"] = _env_bool(
        os.getenv("USE_DINOV2"), cfg["models"]["embeddings"].get("use_dinov2", False)
    )
    cfg["models"]["embeddings"]["dinov2_model"] = os.getenv(
        "DINOV2_MODEL", cfg["models"]["embeddings"].get("dinov2_model", "facebook/dinov2-base")
    )
    cfg["models"]["embeddings"]["dinov2_embed_dim"] = _env_int(
        os.getenv("DINOV2_EMBED_DIM"), cfg["models"]["embeddings"].get("dinov2_embed_dim", 768)
    )
    cfg["models"].setdefault("captioner", {})
    cfg["models"]["captioner"]["enabled"] = _env_bool(
        os.getenv("CAPTION_ENABLED"), cfg["models"]["captioner"].get("enabled", True)
    )
    cfg["models"]["captioner"]["model_id"] = os.getenv(
        "CAPTION_MODEL_ID", cfg["models"]["captioner"].get("model_id", "Qwen/Qwen2-VL-2B-Instruct")
    )
    cfg["models"].setdefault("ocr", {})
    cfg["models"]["ocr"]["enabled"] = _env_bool(
        os.getenv("OCR_ENABLED"), cfg["models"]["ocr"].get("enabled", True)
    )
    cfg["models"]["ocr"]["engine"] = os.getenv(
        "OCR_ENGINE", cfg["models"]["ocr"].get("engine", "paddleocr")
    )

    cfg.setdefault("qdrant", {})
    cfg["qdrant"]["objects_collection"] = os.getenv(
        "QDRANT_OBJECTS_COLLECTION", cfg["qdrant"].get("objects_collection", "yoloe_objects")
    )
    cfg["qdrant"]["frames_collection"] = os.getenv(
        "QDRANT_FRAMES_COLLECTION", cfg["qdrant"].get("frames_collection", "yoloe_frames")
    )

    cfg.setdefault("live", {})
    cfg["live"]["fps"] = _env_float(os.getenv("LIVE_FPS"), cfg["live"].get("fps", 1))
    cfg["live"]["conf_thres"] = _env_float(os.getenv("LIVE_CONF"), cfg["live"].get("conf_thres", 0.25))
    cfg["live"]["max_events"] = _env_int(os.getenv("LIVE_MAX_EVENTS"), cfg["live"].get("max_events", 200))
    return cfg


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


CONFIG = load_config()

logging.basicConfig(
    level=getattr(logging, str(CONFIG["app"].get("log_level", "INFO")).upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("yoloe_app")

app.config['MAX_CONTENT_LENGTH'] = int(CONFIG["app"].get("max_upload_mb", 200)) * 1024 * 1024

# Use absolute paths
UPLOAD_FOLDER = BASE_DIR / 'uploads'
OUTPUT_FOLDER = BASE_DIR / 'detection_results'
INDEX_ROOT = BASE_DIR / 'index_data'
INDEX_FRAMES = INDEX_ROOT / 'frames'
INDEX_FRAMES_ANNOT = INDEX_ROOT / 'frames_annotated'
INDEX_FRAMES_THUMB = INDEX_ROOT / 'frames_thumb'
INDEX_ANNOT_THUMB = INDEX_ROOT / 'frames_annotated_thumb'
INDEX_CROPS = INDEX_ROOT / 'crops'
INDEX_CROPS_THUMB = INDEX_ROOT / 'crops_thumb'
INDEX_VIDEOS = INDEX_ROOT / 'videos'
MANIFEST_PATH = INDEX_ROOT / 'index_manifest.json'
VECTOR_DB_DIR = INDEX_ROOT / 'vector_db'
JOBS_PATH = INDEX_ROOT / 'index_jobs.json'
EVENTS_PATH = INDEX_ROOT / 'live_events.json'

UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)
INDEX_ROOT.mkdir(exist_ok=True)
INDEX_FRAMES.mkdir(exist_ok=True)
INDEX_FRAMES_ANNOT.mkdir(exist_ok=True)
INDEX_FRAMES_THUMB.mkdir(exist_ok=True)
INDEX_ANNOT_THUMB.mkdir(exist_ok=True)
INDEX_CROPS.mkdir(exist_ok=True)
INDEX_CROPS_THUMB.mkdir(exist_ok=True)
INDEX_VIDEOS.mkdir(exist_ok=True)

# Global model cache
models = {}
model_info = {}
model_lock = threading.Lock()
caption_lock = threading.Lock()
_gpu_lock = threading.Lock()  # Serialize all GPU operations across threads

# Vector DB + Embedding cache
qdrant_client = None
clip_model = None
clip_processor = None
clip_device = "cuda" if torch.cuda.is_available() else "cpu"

OBJECTS_COLLECTION = CONFIG["qdrant"]["objects_collection"]
FRAMES_COLLECTION = CONFIG["qdrant"]["frames_collection"]
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
FRAMES_VECTOR_SIZE = int(CONFIG["models"]["embeddings"].get("qwen3_embed_dim", 2048)) \
    if CONFIG["models"]["embeddings"].get("use_qwen3_vl_embed") else 512
DINOV2_VECTOR_SIZE = int(CONFIG["models"]["embeddings"].get("dinov2_embed_dim", 768))
# Qwen3-VL for objects (2048-dim, unified with frames) when enabled; fall back to DINOv2 (768-dim)
if CONFIG["models"]["embeddings"].get("use_qwen3_vl_embed"):
    OBJECTS_VECTOR_SIZE = FRAMES_VECTOR_SIZE  # 2048 — same model for frames and objects
elif CONFIG["models"]["embeddings"].get("use_dinov2"):
    OBJECTS_VECTOR_SIZE = DINOV2_VECTOR_SIZE  # 768
else:
    OBJECTS_VECTOR_SIZE = FRAMES_VECTOR_SIZE

# Optional components (lazy import)
openclip_model = None
openclip_preprocess = None
openclip_tokenizer = None
qwen3_embedder = None
dinov2_model = None
dinov2_processor = None
qwen_captioner = None
paddle_ocr = None
gdino_verifier = None
plate_detector = None
qwen_reranker = None
tracking_states = {}  # {video_path: TrackingState}

FEATURE_FLAGS = {
    "enable_ocr": bool(CONFIG["models"]["ocr"].get("enabled", True)),
    "enable_caption": bool(CONFIG["models"]["captioner"].get("enabled", True)),
    "enable_frame_embeddings": True,
    "enable_openclip": bool(CONFIG["models"]["embeddings"].get("use_openclip", True)),
    "enable_qwen3_embed": bool(CONFIG["models"]["embeddings"].get("use_qwen3_vl_embed", False)),
    "enable_dinov2": bool(CONFIG["models"]["embeddings"].get("use_dinov2", False)),
    "enable_qwen_rerank": False
}

live_state = {
    "running": False,
    "thread": None,
    "stop_flag": False,
    "events": [],
    "error": None,
    "session_id": None,
    "latest_frame": None,
    "latest_frame_lock": threading.Lock()
}

# ---------------------------------------------------------------------------
# Visual Search — in-memory image-to-image search on video / live stream
# ---------------------------------------------------------------------------
VS_MATCHES_DIR = BASE_DIR / 'visual_search_matches'
VS_MATCHES_DIR.mkdir(exist_ok=True)

visual_search_state = {
    "running": False,
    "thread": None,
    "stop_flag": False,
    "error": None,
    "session_id": None,
    "latest_frame": None,
    "latest_frame_lock": threading.Lock(),
    "matches": [],
    "matches_lock": threading.Lock(),
    "match_count": 0,
    "frames_processed": 0,
    "total_frames": None,   # None=stream, int=video
    "source_type": None,    # "video" or "stream"
    "reference_preview": None,
}

# Limit concurrent live-frame indexing threads to avoid overload
_live_index_semaphore = threading.Semaphore(2)

# Async caption queue — captions are generated in a background thread
# and patched into manifest + Qdrant after completion
_caption_queue = queue.Queue()


def _caption_worker():
    """Background worker that processes caption requests from the queue.
    Rate-limited: min 2-second interval between VLM calls.
    Drains queue keeping only latest item when rate limited.

    task_done() accounting: each put() needs exactly one task_done().
    Discarded items during drain get task_done() immediately.
    The kept item gets task_done() after processing (or on early exit).
    """
    _caption_min_interval = float(CONFIG["models"]["captioner"].get("min_interval_sec", 2.0))
    _last_caption_time = 0.0
    while True:
        try:
            item = _caption_queue.get()
            if item is None:
                _caption_queue.task_done()
                break  # Poison pill to stop worker

            # Drain queue keeping only latest item
            got_poison = False
            while not _caption_queue.empty():
                try:
                    newer = _caption_queue.get_nowait()
                    if newer is None:
                        _caption_queue.task_done()  # for the poison pill
                        got_poison = True
                        break
                    # Discard current item, replace with newer
                    _caption_queue.task_done()  # for the discarded current item
                    item = newer
                except queue.Empty:
                    break

            if got_poison:
                _caption_queue.task_done()  # for the current item we won't process
                break

            # Rate limit: wait if needed
            elapsed = time.time() - _last_caption_time
            if elapsed < _caption_min_interval:
                time.sleep(_caption_min_interval - elapsed)

            frame_id, pil_image = item
            logger.info("Caption worker: starting caption for frame %s (image size: %s)", frame_id, pil_image.size)
            _last_caption_time = time.time()
            try:
                caption_payload = generate_caption(pil_image)
                caption = caption_payload.get("caption", "")
                tags = caption_payload.get("tags", [])
                if not caption:
                    logger.warning("Caption worker: empty caption returned for frame %s", frame_id)
                else:
                    # Patch manifest
                    try:
                        manifest = load_manifest()
                        for frame in manifest.get("frames", []):
                            if frame.get("frame_id") == frame_id:
                                frame["caption"] = caption
                                frame["tags"] = tags
                                break
                        save_manifest(manifest)
                    except Exception as e:
                        logger.warning("Caption worker: failed to patch manifest for %s: %s", frame_id, e)

                    # Patch Qdrant FRAMES_COLLECTION payload
                    try:
                        client = get_qdrant_client()
                        client.set_payload(
                            collection_name=FRAMES_COLLECTION,
                            payload={"caption": caption, "tags": tags},
                            points=[frame_id]
                        )
                    except Exception as e:
                        logger.warning("Caption worker: failed to patch Qdrant for %s: %s", frame_id, e)

                    logger.info("Caption generated for frame %s: %s", frame_id, caption[:80])
            except Exception as e:
                logger.error("Caption worker error for frame %s: %s", frame_id, e, exc_info=True)
            finally:
                _caption_queue.task_done()  # for the processed item
        except Exception as e:
            logger.error("Caption worker outer error: %s", e, exc_info=True)


_caption_thread = threading.Thread(target=_caption_worker, daemon=True)
_caption_thread.start()


def get_system_info():
    """Get current system resource usage."""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()
    
    gpu_info = "N/A"
    gpu_memory = "N/A"
    if torch.cuda.is_available():
        gpu_info = torch.cuda.get_device_name(0)
        gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**3
        gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        gpu_memory = f"{gpu_memory_used:.2f} / {gpu_memory_total:.2f} GB"
    
    return {
        'cpu_percent': f"{cpu_percent:.1f}%",
        'memory_used': f"{memory.used / 1024**3:.2f} GB",
        'memory_total': f"{memory.total / 1024**3:.2f} GB",
        'memory_percent': f"{memory.percent:.1f}%",
        'gpu_name': gpu_info,
        'gpu_memory': gpu_memory
    }


def load_manifest():
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return {
        "frames": [],
        "videos": [],
        "objects_indexed": 0,
        "class_counts": {}
    }


def save_manifest(manifest):
    with open(MANIFEST_PATH, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)


def load_jobs():
    if JOBS_PATH.exists():
        try:
            with open(JOBS_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return {}


def save_jobs(jobs):
    with open(JOBS_PATH, 'w', encoding='utf-8') as f:
        json.dump(jobs, f, indent=2)


def load_events():
    if EVENTS_PATH.exists():
        try:
            with open(EVENTS_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            pass
    return []


def save_events(events):
    with open(EVENTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(events, f, indent=2)


def compute_file_hash(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_thumbnail(pil_image, out_path, max_size):
    img = pil_image.copy()
    img.thumbnail((max_size, max_size))
    img.save(out_path, format="JPEG", quality=80, optimize=True)


def get_qdrant_client():
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = QdrantClient(path=str(VECTOR_DB_DIR))

        # Objects collection — auto-detect dimension mismatch and recreate
        try:
            obj_info = qdrant_client.get_collection(OBJECTS_COLLECTION)
            existing_obj_dim = obj_info.config.params.vectors.size
            if existing_obj_dim != OBJECTS_VECTOR_SIZE:
                logger.warning(
                    "Qdrant %s dimension mismatch: existing=%d, expected=%d — recreating collection",
                    OBJECTS_COLLECTION, existing_obj_dim, OBJECTS_VECTOR_SIZE
                )
                qdrant_client.delete_collection(OBJECTS_COLLECTION)
                qdrant_client.create_collection(
                    collection_name=OBJECTS_COLLECTION,
                    vectors_config=VectorParams(size=OBJECTS_VECTOR_SIZE, distance=Distance.COSINE)
                )
        except Exception:
            qdrant_client.create_collection(
                collection_name=OBJECTS_COLLECTION,
                vectors_config=VectorParams(size=OBJECTS_VECTOR_SIZE, distance=Distance.COSINE)
            )

        # Frames collection — auto-detect dimension mismatch and recreate
        try:
            frames_info = qdrant_client.get_collection(FRAMES_COLLECTION)
            existing_dim = frames_info.config.params.vectors.size
            if existing_dim != FRAMES_VECTOR_SIZE:
                logger.warning(
                    "Qdrant %s dimension mismatch: existing=%d, expected=%d — recreating collection",
                    FRAMES_COLLECTION, existing_dim, FRAMES_VECTOR_SIZE
                )
                qdrant_client.delete_collection(FRAMES_COLLECTION)
                qdrant_client.create_collection(
                    collection_name=FRAMES_COLLECTION,
                    vectors_config=VectorParams(size=FRAMES_VECTOR_SIZE, distance=Distance.COSINE)
                )
        except Exception:
            qdrant_client.create_collection(
                collection_name=FRAMES_COLLECTION,
                vectors_config=VectorParams(size=FRAMES_VECTOR_SIZE, distance=Distance.COSINE)
            )
    return qdrant_client


def get_clip():
    global clip_model, clip_processor
    if clip_model is None or clip_processor is None:
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(clip_device)
        clip_model.eval()
        clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    return clip_model, clip_processor


def get_openclip():
    global openclip_model, openclip_preprocess, openclip_tokenizer
    if openclip_model is None or openclip_preprocess is None or openclip_tokenizer is None:
        try:
            import open_clip
        except Exception as e:
            raise RuntimeError("open_clip_torch is not installed") from e
        model_name = CONFIG["models"]["embeddings"].get("openclip_model", "ViT-B-32")
        pretrained = CONFIG["models"]["embeddings"].get("openclip_pretrained", "laion2b_s34b_b79k")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_name)
        openclip_model = model.to(clip_device)
        openclip_model.eval()
        openclip_preprocess = preprocess
        openclip_tokenizer = tokenizer
    return openclip_model, openclip_preprocess, openclip_tokenizer


def _normalize_features(features):
    if hasattr(features, "pooler_output") and features.pooler_output is not None:
        features = features.pooler_output
    elif hasattr(features, "last_hidden_state"):
        features = features.last_hidden_state[:, 0]
    elif isinstance(features, (list, tuple)):
        features = features[0]
    features = torch.nn.functional.normalize(features, dim=-1)
    return features


def encode_image_embedding(pil_image):
    model, processor = get_clip()
    inputs = processor(images=pil_image, return_tensors="pt")
    inputs = {k: v.to(clip_device) for k, v in inputs.items()}
    with _gpu_lock:
        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
    features = _normalize_features(outputs)
    return features[0].detach().cpu().numpy().astype(np.float32)


def encode_text_embedding(text):
    model, processor = get_clip()
    inputs = processor(text=[text], return_tensors="pt", padding=True)
    inputs = {k: v.to(clip_device) for k, v in inputs.items()}
    with _gpu_lock:
        with torch.no_grad():
            outputs = model.get_text_features(**inputs)
    features = _normalize_features(outputs)
    return features[0].detach().cpu().numpy().astype(np.float32)


def encode_image_embedding_openclip(pil_image):
    model, preprocess, _ = get_openclip()
    image = preprocess(pil_image).unsqueeze(0).to(clip_device)
    with _gpu_lock:
        with torch.no_grad():
            feats = model.encode_image(image)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats[0].detach().cpu().numpy().astype(np.float32)


def encode_image_embeddings_openclip_batch(pil_images):
    """Encode a batch of PIL images into embeddings in a single GPU pass."""
    if not pil_images:
        return []
    model, preprocess, _ = get_openclip()
    batch = torch.stack([preprocess(img) for img in pil_images]).to(clip_device)
    with _gpu_lock:
        with torch.no_grad():
            feats = model.encode_image(batch)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return [feats[i].detach().cpu().numpy().astype(np.float32) for i in range(len(pil_images))]


def encode_text_embedding_openclip(text):
    model, _, tokenizer = get_openclip()
    tokens = tokenizer([text]).to(clip_device)
    with _gpu_lock:
        with torch.no_grad():
            feats = model.encode_text(tokens)
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats[0].detach().cpu().numpy().astype(np.float32)


def get_qwen3_embedder():
    """Lazy-load Qwen3-VL-Embedding-2B model and processor (official implementation)."""
    global qwen3_embedder
    if qwen3_embedder is None:
        from transformers import AutoModel, AutoProcessor
        model_id = CONFIG["models"]["embeddings"].get("qwen3_embed_model", "Qwen/Qwen3-VL-Embedding-2B")
        embed_device = "cuda" if torch.cuda.is_available() else "cpu"
        embed_dtype = torch.float16 if embed_device == "cuda" else torch.float32
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        processor.tokenizer.padding_side = 'right'
        model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=embed_dtype,
            trust_remote_code=True
        ).to(embed_device)
        model.eval()
        qwen3_embedder = {"model": model, "processor": processor, "device": embed_device}
        logger.info("Qwen3-VL-Embedding loaded on %s (dtype=%s)", embed_device, embed_dtype)
    return qwen3_embedder


def _pooling_last(hidden_state, attention_mask):
    """Official Qwen3-VL pooling: extract hidden state at the last non-padding token."""
    flipped_tensor = attention_mask.flip(dims=[1])
    last_one_positions = flipped_tensor.argmax(dim=1)
    col = attention_mask.shape[1] - last_one_positions - 1
    row = torch.arange(hidden_state.shape[0], device=hidden_state.device)
    return hidden_state[row, col]


def _qwen3_embed_forward(messages):
    """Shared forward pass for Qwen3-VL-Embedding. Returns L2-normalized numpy vector.
    Follows the official Qwen3VLEmbedder implementation."""
    from qwen_vl_utils import process_vision_info

    embedder = get_qwen3_embedder()
    processor = embedder["processor"]
    model = embedder["model"]
    device = embedder["device"]

    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    images, video_inputs = process_vision_info(messages)

    if images:
        inputs = processor(text=[text_input], images=images, padding=True, return_tensors="pt").to(device)
    else:
        inputs = processor(text=[text_input], padding=True, return_tensors="pt").to(device)

    with _gpu_lock:
        with torch.no_grad():
            outputs = model(**inputs)
            hidden = outputs.last_hidden_state
            attention_mask = inputs["attention_mask"]
            embedding = _pooling_last(hidden, attention_mask)

    embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
    result = embedding[0].detach().cpu().float().numpy().astype(np.float32)

    del inputs, outputs, hidden
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


_QWEN3_SYSTEM_INSTRUCTION = "Represent the user's input."


def encode_frame_embedding_qwen3vl(pil_image):
    """Encode a full frame image into a 2048-dim embedding using Qwen3-VL-Embedding."""
    resized = _resize_for_caption(pil_image, max_size=480)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _QWEN3_SYSTEM_INSTRUCTION}]},
        {"role": "user", "content": [
            {"type": "image", "image": resized}
        ]}
    ]
    return _qwen3_embed_forward(messages)


def encode_text_embedding_qwen3vl(text):
    """Encode a text query into a 2048-dim embedding using Qwen3-VL-Embedding."""
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _QWEN3_SYSTEM_INSTRUCTION}]},
        {"role": "user", "content": [
            {"type": "text", "text": text}
        ]}
    ]
    return _qwen3_embed_forward(messages)


def encode_crop_embedding_qwen3vl(pil_image):
    """Encode a single crop image into a 2048-dim embedding using Qwen3-VL-Embedding.
    Same model as frame embeddings — unifies the object and frame vector spaces."""
    resized = _resize_for_caption(pil_image, max_size=480)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _QWEN3_SYSTEM_INSTRUCTION}]},
        {"role": "user", "content": [
            {"type": "image", "image": resized}
        ]}
    ]
    return _qwen3_embed_forward(messages)


def encode_crop_embeddings_qwen3vl_batch(pil_images):
    """Encode a batch of crop images sequentially using Qwen3-VL-Embedding.
    Returns list of 2048-dim numpy vectors. Sequential because VLM processes one image at a time."""
    if not pil_images:
        return []
    return [encode_crop_embedding_qwen3vl(img) for img in pil_images]


def get_dinov2():
    """Lazy-load DINOv2 model and image processor."""
    global dinov2_model, dinov2_processor
    if dinov2_model is None or dinov2_processor is None:
        from transformers import AutoModel, AutoImageProcessor
        model_id = CONFIG["models"]["embeddings"].get("dinov2_model", "facebook/dinov2-base")
        embed_device = "cuda" if torch.cuda.is_available() else "cpu"
        embed_dtype = torch.float16 if embed_device == "cuda" else torch.float32
        dinov2_processor = AutoImageProcessor.from_pretrained(model_id)
        dinov2_model = AutoModel.from_pretrained(
            model_id, torch_dtype=embed_dtype
        ).to(embed_device)
        dinov2_model.eval()
        logger.info("DINOv2 loaded from %s on %s (dtype=%s)", model_id, embed_device, embed_dtype)
    return dinov2_model, dinov2_processor


def encode_crop_embedding_dinov2(pil_image):
    """Encode a single crop image into a 768-dim L2-normalized CLS token embedding."""
    model, processor = get_dinov2()
    device = next(model.parameters()).device
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with _gpu_lock:
        with torch.no_grad():
            outputs = model(**inputs)
    cls_embedding = outputs.last_hidden_state[:, 0]
    cls_embedding = torch.nn.functional.normalize(cls_embedding, p=2, dim=-1)
    return cls_embedding[0].detach().cpu().float().numpy().astype(np.float32)


def encode_crop_embeddings_dinov2_batch(pil_images):
    """Encode a batch of crop images into 768-dim L2-normalized CLS token embeddings."""
    if not pil_images:
        return []
    model, processor = get_dinov2()
    device = next(model.parameters()).device
    inputs = processor(images=pil_images, return_tensors="pt").to(device)
    with _gpu_lock:
        with torch.no_grad():
            outputs = model(**inputs)
    cls_embeddings = outputs.last_hidden_state[:, 0]
    cls_embeddings = torch.nn.functional.normalize(cls_embeddings, p=2, dim=-1)
    results = cls_embeddings.detach().cpu().float().numpy().astype(np.float32)
    return [results[i] for i in range(len(pil_images))]


def _embed_reference_image(pil_image):
    """Embed a reference image using DINOv2 for visual search re-identification.
    Returns (vector_np, model_name) where vector is L2-normalized float32."""
    vec = encode_crop_embedding_dinov2(pil_image)
    return vec, "dinov2"


def get_paddle_ocr():
    global paddle_ocr
    if paddle_ocr is None:
        try:
            from paddleocr import PaddleOCR
        except Exception as e:
            raise RuntimeError("paddleocr is not installed") from e
        paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False)
    return paddle_ocr


def run_ocr(pil_image):
    if not FEATURE_FLAGS.get("enable_ocr"):
        return []
    try:
        ocr = get_paddle_ocr()
    except Exception:
        return []
    img = np.array(pil_image)
    result = ocr.ocr(img, cls=True)
    items = []
    for page in result or []:
        if not page:
            continue
        for item in page:
            box, (text, score) = item
            items.append({
                "text": text,
                "score": float(score),
                "bbox": [int(x) for point in box for x in point]
            })
    return items


def get_qwen_captioner():
    global qwen_captioner
    if qwen_captioner is None:
        try:
            from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
        except Exception as e:
            raise RuntimeError("transformers not available for Qwen captioner") from e
        model_id = CONFIG["models"]["captioner"].get("model_id", "Qwen/Qwen2-VL-2B-Instruct")
        processor = AutoProcessor.from_pretrained(model_id)
        # Use GPU with float16 for fast inference (~4GB VRAM for 2B model)
        caption_device = "cuda" if torch.cuda.is_available() else "cpu"
        caption_dtype = torch.float16 if caption_device == "cuda" else torch.float32
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=caption_dtype,
            device_map=caption_device
        )
        model.eval()
        qwen_captioner = {"model": model, "processor": processor, "device": caption_device}
        logger.info("Qwen captioner loaded on %s (dtype=%s)", caption_device, caption_dtype)
    return qwen_captioner


def _resize_for_caption(pil_image, max_size=480):
    """Resize image to reduce memory usage during captioning."""
    w, h = pil_image.size
    if max(w, h) <= max_size:
        return pil_image
    scale = max_size / max(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    return pil_image.resize((new_w, new_h), Image.LANCZOS)


def generate_caption(pil_image):
    if not FEATURE_FLAGS.get("enable_caption"):
        return {"caption": "", "tags": []}
    try:
        qwen = get_qwen_captioner()
    except Exception as e:
        logger.warning("Captioner load failed: %s", e)
        return {"caption": "", "tags": []}
    processor = qwen["processor"]
    model = qwen["model"]
    device = qwen.get("device", "cpu")

    # Resize image to save memory
    resized = _resize_for_caption(pil_image)

    # Use GPU lock to prevent contention with detection/embedding threads
    with _gpu_lock:
        try:
            prompt_text = "Describe the scene briefly and list key objects."
            messages = [{"role": "user", "content": [
                {"type": "image", "image": resized},
                {"type": "text", "text": prompt_text}
            ]}]
            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text_input], images=[resized],
                               padding=True, return_tensors="pt").to(device)
            with torch.no_grad():
                ids = model.generate(**inputs, max_new_tokens=128)
            ids_trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, ids)]
            caption = processor.batch_decode(ids_trimmed, skip_special_tokens=True)[0].strip()
            del inputs, ids, ids_trimmed
            if device == "cuda":
                torch.cuda.empty_cache()
            logger.info("Caption generated: %s", caption[:80])
            return {"caption": caption, "tags": []}
        except Exception as e:
            logger.warning("Caption generation failed: %s", e, exc_info=True)
            return {"caption": "", "tags": []}


def get_plate_detector():
    """Lazy-load license plate detector."""
    global plate_detector
    if plate_detector is None and CONFIG["models"]["license_plate"].get("enabled"):
        from license_plate import PlateDetector
        plate_detector = PlateDetector(CONFIG["models"]["license_plate"])
        print("✓ Loaded license plate detector")
    return plate_detector


def detect_plates_in_crop(crop_image, vehicle_class):
    """
    Detect license plates in a vehicle crop.

    Args:
        crop_image: PIL Image of vehicle crop
        vehicle_class: Class name of vehicle

    Returns:
        List of detected plates with text
    """
    # Only process vehicles
    vehicle_classes = ["car", "truck", "bus", "motorcycle", "van"]
    if vehicle_class.lower() not in vehicle_classes:
        return []

    detector = get_plate_detector()
    if detector is None:
        return []

    try:
        plates = detector.detect_and_read(crop_image, conf_threshold=0.3)
        return plates
    except Exception as e:
        print(f"Plate detection error: {e}")
        return []


def get_qwen_reranker():
    """Lazy-load Qwen3-VL reranker model."""
    global qwen_reranker
    if qwen_reranker is None and CONFIG["models"]["reranker"].get("enabled"):
        try:
            from transformers import AutoProcessor, AutoModelForCausalLM
        except ImportError as e:
            raise RuntimeError("transformers not available for Qwen reranker") from e

        model_id = CONFIG["models"]["reranker"].get("model_id", "Qwen/Qwen2.5-VL-3B-Instruct")
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        qwen_reranker = {"model": model, "processor": processor}
        print(f"✓ Loaded Qwen reranker: {model_id}")
    return qwen_reranker


def encode_image_qwen_rerank(pil_image):
    """
    Generate Qwen3-VL embedding for reranking.

    Args:
        pil_image: PIL Image

    Returns:
        numpy array embedding
    """
    reranker = get_qwen_reranker()
    if reranker is None:
        return None

    try:
        processor = reranker["processor"]
        model = reranker["model"]

        # Use image encoder to get visual features
        inputs = processor(images=pil_image, return_tensors="pt").to(model.device)

        with torch.no_grad():
            # Get vision features from model
            outputs = model.get_vision_features(**inputs)
            features = outputs.last_hidden_state.mean(dim=1)  # Pool features

        return features.cpu().numpy().flatten()

    except Exception as e:
        print(f"Qwen reranking error: {e}")
        return None


def rerank_search_results(results, query_embedding, top_k=None):
    """
    Rerank search results using Qwen3-VL embeddings.

    Args:
        results: List of search results with crop_path
        query_embedding: Query embedding from Qwen3-VL
        top_k: Number of results to return after reranking

    Returns:
        Reranked results
    """
    if query_embedding is None or not results:
        return results

    try:
        from scipy.spatial.distance import cosine

        # Compute similarities
        scored_results = []
        for result in results:
            # Load crop image
            crop_path = Path(INDEX_ROOT) / result.payload.get("crop_path", "")
            if not crop_path.exists():
                scored_results.append((result, 0.0))
                continue

            crop_image = Image.open(crop_path)
            crop_embedding = encode_image_qwen_rerank(crop_image)

            if crop_embedding is not None:
                # Compute cosine similarity
                similarity = 1 - cosine(query_embedding, crop_embedding)
                scored_results.append((result, similarity))
            else:
                scored_results.append((result, 0.0))

        # Sort by similarity
        scored_results.sort(key=lambda x: x[1], reverse=True)

        # Return top-k
        if top_k:
            scored_results = scored_results[:top_k]

        return [r[0] for r in scored_results]

    except Exception as e:
        print(f"Reranking error: {e}")
        return results


def build_qdrant_filter(
    min_confidence=None,
    class_label=None,
    min_width=None, max_width=None,
    min_aspect=None, max_aspect=None,
    time_start=None, time_end=None,
    has_track=None
):
    """Build Qdrant filter with advanced filtering options."""
    from qdrant_client.models import FieldCondition, MatchValue, MatchAny, MatchExcept, Range, Filter

    conditions = []

    if min_confidence is not None:
        conditions.append(FieldCondition(key="confidence", range=Range(gte=float(min_confidence))))

    if class_label:
        conditions.append(FieldCondition(key="class_label", match=MatchValue(value=class_label)))

    # Bbox width filter
    if min_width is not None or max_width is not None:
        conditions.append(FieldCondition(
            key="bbox_width",
            range=Range(
                gte=float(min_width) if min_width is not None else 0,
                lte=float(max_width) if max_width is not None else 99999
            )
        ))

    # NEW: Aspect ratio filter
    if min_aspect is not None or max_aspect is not None:
        conditions.append(FieldCondition(
            key="bbox_aspect",
            range=Range(
                gte=float(min_aspect) if min_aspect is not None else 0,
                lte=float(max_aspect) if max_aspect is not None else 99999
            )
        ))

    # NEW: Time range filter
    if time_start or time_end:
        # Note: Qdrant doesn't support datetime filtering directly,
        # so this would need to be done client-side or use timestamps
        pass  # Will be handled in client-side filtering

    # NEW: Tracking filter
    if has_track:
        conditions.append(FieldCondition(key="track_id", match=MatchExcept(except_=[""])))

    return Filter(must=conditions) if conditions else None


def get_model(model_type='text'):
    """Load and cache models. Only one model type can be loaded at a time due to GPU memory constraints.
    model_type: 'prompt_free' or 'text' (text/visual share the same model)
    """
    global models, model_info

    load_start = time.time()

    with model_lock:
        if model_type == 'prompt_free':
            target_key = 'prompt_free'
            other_key = 'text_visual'
            model_name = CONFIG["models"]["detector"].get("weights", "yoloe-11s-seg-pf.pt")
        else:
            target_key = 'text_visual'
            other_key = 'prompt_free'
            model_name = 'yoloe-11s-seg.pt'

        # If target already loaded, return it
        if target_key in models:
            load_time = time.time() - load_start
            return models[target_key], model_info[target_key], load_time

        # Unload other model first to free GPU memory
        if other_key in models:
            logger.info("Unloading %s model to free GPU memory for %s", other_key, target_key)
            del models[other_key]
            del model_info[other_key]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        from ultralytics import YOLOE
        models[target_key] = YOLOE(model_name)
        if target_key == 'prompt_free':
            model_info[target_key] = {
                'name': 'YOLOE-11S Prompt-Free',
                'weights': model_name,
                'type': 'Prompt-Free (4,585 classes)',
                'loaded_at': time.strftime('%H:%M:%S')
            }
        else:
            model_info[target_key] = {
                'name': 'YOLOE-11S',
                'weights': model_name,
                'type': 'Text/Visual Prompt',
                'loaded_at': time.strftime('%H:%M:%S')
            }

    load_time = time.time() - load_start
    return models[target_key], model_info[target_key], load_time


def get_class_name(results, class_id):
    """Safely get class name from results."""
    names = results[0].names
    if isinstance(names, dict):
        return names.get(class_id, f"class_{class_id}")
    elif isinstance(names, list):
        if class_id < len(names):
            return names[class_id]
        return f"class_{class_id}"
    else:
        return f"class_{class_id}"


def process_text_prompt(image_path, classes, conf_thres=0.25):
    """Process image with text prompt."""
    metrics = {
        'method': 'Text Prompt',
        'classes_requested': classes,
    }
    
    total_start = time.time()
    
    # Load model
    model_load_start = time.time()
    model, info, _ = get_model('text')
    metrics['model_info'] = info
    
    # Set classes
    set_classes_start = time.time()
    model.set_classes(classes)
    metrics['set_classes_time'] = f"{(time.time() - set_classes_start)*1000:.1f} ms"
    
    result_id = str(uuid.uuid4())[:8]
    
    # Run inference
    inference_start = time.time()
    results = model.predict(source=image_path, save=False, verbose=False, conf=conf_thres)
    inference_time = time.time() - inference_start
    metrics['inference_time'] = f"{inference_time*1000:.1f} ms"
    
    # Save result image
    save_start = time.time()
    result_dir = OUTPUT_FOLDER / result_id
    result_dir.mkdir(exist_ok=True)
    
    plotted = results[0].plot(labels=True, boxes=True, masks=False, conf=True, font_size=0.4, line_width=1)
    plotted = cv2.cvtColor(plotted, cv2.COLOR_RGB2BGR)
    result_filename = f"result_{result_id}.jpg"
    result_path = result_dir / result_filename
    cv2.imwrite(str(result_path), plotted)
    metrics['save_time'] = f"{(time.time() - save_start)*1000:.1f} ms"
    
    # Extract detections
    detections = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if confidence < conf_thres:
            continue
        bbox = box.xyxy[0].tolist()
        class_name = get_class_name(results, class_id)
        detections.append({
            'class': class_name,
            'confidence': f"{confidence:.1%}",
            'confidence_raw': confidence,
            'bbox': [int(b) for b in bbox]
        })
    
    # Sort by confidence
    detections.sort(key=lambda x: x['confidence_raw'], reverse=True)
    
    # Total time
    total_time = time.time() - total_start
    metrics['total_time'] = f"{total_time*1000:.1f} ms"
    metrics['fps'] = f"{1/total_time:.1f}" if total_time > 0 else "N/A"
    
    # System info
    metrics['system'] = get_system_info()
    
    # Image info
    img = cv2.imread(image_path)
    metrics['image_size'] = f"{img.shape[1]}x{img.shape[0]}"
    metrics['image_channels'] = img.shape[2] if len(img.shape) > 2 else 1
    
    return {
        'result_image': f'/output/{result_id}/{result_filename}',
        'detections': detections,
        'count': len(detections),
        'metrics': metrics
    }


def process_visual_prompt(target_path, reference_path, class_name, conf_thres=0.25):
    """Process image with visual prompt."""
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
    
    metrics = {
        'method': 'Visual Prompt',
        'class_name': class_name,
    }
    
    total_start = time.time()
    
    # Load model
    model, info, _ = get_model('visual')
    metrics['model_info'] = info
    
    # Read reference image dimensions
    ref_img = cv2.imread(reference_path)
    if ref_img is None:
        raise ValueError(f"Could not read reference image: {reference_path}")
    
    h, w = ref_img.shape[:2]
    metrics['reference_size'] = f"{w}x{h}"
    
    # Create visual prompts - use entire reference image
    visual_prompts = dict(
        bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
        cls=np.array([0], dtype=np.int32),
    )
    
    result_id = str(uuid.uuid4())[:8]
    
    # Run inference
    inference_start = time.time()
    results = model.predict(
        source=target_path,
        refer_image=reference_path,
        visual_prompts=visual_prompts,
        predictor=YOLOEVPSegPredictor,
        save=False,
        verbose=False,
        conf=conf_thres
    )
    inference_time = time.time() - inference_start
    metrics['inference_time'] = f"{inference_time*1000:.1f} ms"
    
    # Save result image
    save_start = time.time()
    result_dir = OUTPUT_FOLDER / result_id
    result_dir.mkdir(exist_ok=True)
    
    plotted = results[0].plot(labels=True, boxes=True, masks=False, conf=True, font_size=0.4, line_width=1)
    result_filename = f"result_{result_id}.jpg"
    result_path = result_dir / result_filename
    cv2.imwrite(str(result_path), plotted)
    metrics['save_time'] = f"{(time.time() - save_start)*1000:.1f} ms"
    
    # Extract detections
    detections = []
    for box in results[0].boxes:
        confidence = float(box.conf[0])
        if confidence < conf_thres:
            continue
        bbox = box.xyxy[0].tolist()
        detections.append({
            'class': class_name,
            'confidence': f"{confidence:.1%}",
            'confidence_raw': confidence,
            'bbox': [int(b) for b in bbox]
        })
    
    # Sort by confidence
    detections.sort(key=lambda x: x['confidence_raw'], reverse=True)
    
    # Total time
    total_time = time.time() - total_start
    metrics['total_time'] = f"{total_time*1000:.1f} ms"
    metrics['fps'] = f"{1/total_time:.1f}" if total_time > 0 else "N/A"
    
    # System info
    metrics['system'] = get_system_info()
    
    # Image info
    img = cv2.imread(target_path)
    metrics['image_size'] = f"{img.shape[1]}x{img.shape[0]}"
    
    return {
        'result_image': f'/output/{result_id}/{result_filename}',
        'detections': detections,
        'count': len(detections),
        'metrics': metrics
    }


def process_prompt_free(image_path, conf_thres=0.25):
    """Process image with prompt-free detection."""
    metrics = {
        'method': 'Prompt-Free',
    }
    
    total_start = time.time()
    
    # Load model
    model, info, _ = get_model('prompt_free')
    metrics['model_info'] = info
    
    result_id = str(uuid.uuid4())[:8]
    
    # Run inference
    inference_start = time.time()
    results = model.predict(source=image_path, save=False, verbose=False, conf=conf_thres)
    inference_time = time.time() - inference_start
    metrics['inference_time'] = f"{inference_time*1000:.1f} ms"
    
    # Save result image
    save_start = time.time()
    result_dir = OUTPUT_FOLDER / result_id
    result_dir.mkdir(exist_ok=True)
    
    plotted = results[0].plot(labels=True, boxes=True, masks=False, conf=True, font_size=0.4, line_width=1)
    result_filename = f"result_{result_id}.jpg"
    result_path = result_dir / result_filename
    cv2.imwrite(str(result_path), plotted)
    metrics['save_time'] = f"{(time.time() - save_start)*1000:.1f} ms"
    
    # Extract detections
    detections = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if confidence < conf_thres:
            continue
        bbox = box.xyxy[0].tolist()
        class_name = get_class_name(results, class_id)
        detections.append({
            'class': class_name,
            'confidence': f"{confidence:.1%}",
            'confidence_raw': confidence,
            'bbox': [int(b) for b in bbox]
        })
    
    # Sort by confidence
    detections.sort(key=lambda x: x['confidence_raw'], reverse=True)
    
    # Total time
    total_time = time.time() - total_start
    metrics['total_time'] = f"{total_time*1000:.1f} ms"
    metrics['fps'] = f"{1/total_time:.1f}" if total_time > 0 else "N/A"
    
    # System info
    metrics['system'] = get_system_info()
    
    # Image info
    img = cv2.imread(image_path)
    metrics['image_size'] = f"{img.shape[1]}x{img.shape[0]}"
    
    return {
        'result_image': f'/output/{result_id}/{result_filename}',
        'detections': detections,
        'count': len(detections),
        'metrics': metrics
    }


def detect_objects_from_frame(img, conf_thres=0.25, detection_mode='prompt_free',
                              text_classes=None, reference_image_path=None, visual_class=None):
    """Run detection on a frame/image with the specified mode.
    Returns (detections_list, model_info, raw_results) — raw_results is the ultralytics Results object.
    """
    if detection_mode == 'text' and text_classes:
        model, info, _ = get_model('text')
        model.set_classes(text_classes)
        with _gpu_lock:
            results = model.predict(source=img, save=False, verbose=False, conf=conf_thres)
    elif detection_mode == 'visual' and reference_image_path:
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
        model, info, _ = get_model('text')  # visual uses same weights as text
        ref_img = cv2.imread(reference_image_path)
        if ref_img is None:
            raise ValueError(f"Could not read reference image: {reference_image_path}")
        h, w = ref_img.shape[:2]
        visual_prompts = dict(
            bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
            cls=np.array([0], dtype=np.int32),
        )
        with _gpu_lock:
            results = model.predict(
                source=img,
                refer_image=reference_image_path,
                visual_prompts=visual_prompts,
                predictor=YOLOEVPSegPredictor,
                save=False,
                verbose=False,
                conf=conf_thres
            )
    else:
        # prompt_free (default)
        model, info, _ = get_model('prompt_free')
        with _gpu_lock:
            results = model.predict(source=img, save=False, verbose=False, conf=conf_thres)

    detections = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if confidence < conf_thres:
            continue
        bbox = box.xyxy[0].tolist()
        if detection_mode == 'visual' and visual_class:
            class_name = visual_class
        else:
            class_name = get_class_name(results, class_id)
        detections.append({
            "class": class_name,
            "confidence": confidence,
            "bbox": [int(b) for b in bbox]
        })
    return detections, info, results


def get_grounding_dino():
    """Lazy-load Grounding DINO verifier."""
    global gdino_verifier
    if gdino_verifier is None:
        try:
            from groundingdino.util.inference import load_model, predict
            model_name = CONFIG["models"]["verifier"].get("model_name", "groundingdino_swinb_cogcoor")
            gdino_verifier = {
                "model": load_model(model_name),
                "predict_fn": predict
            }
            print(f"✓ Loaded Grounding DINO verifier: {model_name}")
        except Exception as e:
            print(f"✗ Failed to load Grounding DINO: {e}")
            gdino_verifier = {"error": str(e)}
    return gdino_verifier


def verify_detections(yoloe_results, image_path, conf_thres):
    """Verify YOLOE detections using Grounding DINO."""
    if not CONFIG["models"]["verifier"].get("enabled"):
        return yoloe_results

    verifier = get_grounding_dino()
    if "error" in verifier:
        print(f"Skipping verification due to error: {verifier['error']}")
        return yoloe_results

    try:
        from PIL import Image
        import torch

        image = Image.open(image_path)
        verified_boxes = []
        verification_threshold = CONFIG["models"]["verifier"].get("conf_threshold", 0.35)

        for box in yoloe_results[0].boxes:
            class_name = get_class_name(yoloe_results, int(box.cls[0]))

            # Run Grounding DINO with class name as text prompt
            boxes, logits, phrases = verifier["predict_fn"](
                model=verifier["model"],
                image=image,
                caption=class_name,
                box_threshold=verification_threshold,
                text_threshold=verification_threshold
            )

            # Check if Grounding DINO found any matching detections
            if len(boxes) > 0:
                # Compute IoU with YOLOE detection
                yoloe_box = box.xyxy[0].cpu().numpy()
                gdino_box = boxes[0].cpu().numpy() * torch.tensor([image.width, image.height, image.width, image.height]).numpy()

                # Simple IoU check (if there's overlap, keep the detection)
                iou = compute_iou(yoloe_box, gdino_box)
                if iou > 0.3:  # Lower threshold for verification
                    verified_boxes.append(box)
            else:
                # If Grounding DINO didn't find it, still keep high-confidence YOLOE detections
                if float(box.conf[0]) > 0.7:
                    verified_boxes.append(box)

        # Update results with verified boxes
        yoloe_results[0].boxes = verified_boxes
        print(f"Verification: {len(yoloe_results[0].boxes)}/{len(verified_boxes)} boxes verified")

    except Exception as e:
        print(f"Verification error: {e}, using original detections")

    return yoloe_results


def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0


def evaluate_rules(detections, rules, context=None):
    """Evaluate rules using advanced rules engine."""
    from rules_engine import RuleEngine
    rule_engine = RuleEngine()
    return rule_engine.evaluate_all(detections, rules, context)


def _index_live_frame(frame, frame_idx, stream_url, detections, conf_thres=0.25,
                      session_id=None, source_label=None, raw_results=None, track_id_map=None):
    """Save a live stream frame to a temp file and index it through the standard pipeline.
    If raw_results is provided, skip re-running detection (avoids GPU contention).
    """
    temp_filename = f"live_{uuid.uuid4().hex[:8]}_{frame_idx}.jpg"
    temp_path = UPLOAD_FOLDER / temp_filename
    cv2.imwrite(str(temp_path), frame)

    result = index_frame(
        str(temp_path),
        temp_filename,
        conf_thres=conf_thres,
        source_video=f"live://{stream_url}",
        frame_ts=float(frame_idx),
        frame_index=frame_idx,
        source_type="live_stream",
        source_id=session_id or "",
        source_label=source_label or stream_url,
        precomputed_results=raw_results,
        track_id_map=track_id_map
    )
    logger.info("Live frame %d indexed: frame_id=%s, objects=%d",
                frame_idx, result.get("frame_id", "?"), result.get("object_count", 0))
    return result


def _live_worker(stream_url, fps=1, conf_thres=0.25, rules=None, session_id=None,
                  detection_mode='prompt_free', text_classes=None, reference_image_path=None, visual_class=None):
    """Two-thread architecture: reader thread (no GPU) + detector thread (GPU).
    MJPEG feed is never blocked by GPU ops.
    """
    live_state["stop_flag"] = False

    # Try to parse numeric stream_url as int (webcam index)
    try:
        stream_source = int(stream_url)
    except (ValueError, TypeError):
        stream_source = stream_url

    # For RTSP/network streams, set OpenCV backend options for better compatibility
    if isinstance(stream_source, str):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|analyzeduration;10000000|probesize;10000000"
        cap = cv2.VideoCapture(stream_source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(stream_source)

    if not cap.isOpened():
        live_state["running"] = False
        live_state["error"] = f"Could not open stream: {stream_url}. Ensure the URL is correct and the stream is active."
        logger.error("Failed to open stream: %s", stream_url)
        return

    live_state["running"] = True
    live_state["error"] = None
    logger.info("Live stream connected: %s", stream_url)

    # Shared state between reader and detector threads
    _latest_raw_frame = {"frame": None, "lock": threading.Lock()}

    # Initialize tracking if enabled
    if CONFIG["models"]["tracker"].get("enabled"):
        tracking_state = TrackingState(
            track_buffer=int(CONFIG["models"]["tracker"].get("track_buffer", 30)),
            track_thresh=float(CONFIG["models"]["tracker"].get("track_thresh", 0.5)),
            match_thresh=float(CONFIG["models"]["tracker"].get("match_thresh", 0.8))
        )
        tracking_states[stream_url] = tracking_state
    else:
        tracking_state = None

    requested_fps = max(float(fps), 1e-3)
    detect_interval = 1.0 / requested_fps

    def _threaded_index(frame_copy, fidx, surl, dets, cthres, sid, slabel, raw_res=None, track_id_map=None):
        """Run frame indexing in a background thread, guarded by semaphore."""
        if not _live_index_semaphore.acquire(blocking=False):
            return
        try:
            _index_live_frame(frame_copy, fidx, surl, dets, cthres,
                              session_id=sid, source_label=slabel, raw_results=raw_res,
                              track_id_map=track_id_map)
        except Exception as e:
            logger.warning("Live stream frame indexing error at frame %d: %s", fidx, e)
        finally:
            _live_index_semaphore.release()

    def _reader_thread():
        """Continuously reads frames from the stream and updates MJPEG feed.
        Never touches the GPU.
        """
        consecutive_failures = 0
        max_failures = 30
        while cap.isOpened() and not live_state["stop_flag"]:
            ret, frame = cap.read()
            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    logger.warning("Live stream: %d consecutive read failures, stopping", max_failures)
                    live_state["stop_flag"] = True
                    break
                time.sleep(0.05)
                continue
            consecutive_failures = 0

            # Update MJPEG feed (no GPU)
            try:
                _, jpeg_buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                with live_state["latest_frame_lock"]:
                    live_state["latest_frame"] = jpeg_buf.tobytes()
            except Exception:
                pass

            # Store latest raw frame for detector thread
            with _latest_raw_frame["lock"]:
                _latest_raw_frame["frame"] = frame

    def _detector_thread():
        """Periodically picks the latest frame and runs detection (GPU).
        Updates the MJPEG feed with annotated version after detection.
        """
        frame_idx = 0
        while not live_state["stop_flag"]:
            time.sleep(detect_interval)
            if live_state["stop_flag"]:
                break

            # Grab latest raw frame
            with _latest_raw_frame["lock"]:
                frame = _latest_raw_frame["frame"]
            if frame is None:
                continue

            try:
                detections, _, raw_results = detect_objects_from_frame(
                    frame, conf_thres=conf_thres,
                    detection_mode=detection_mode, text_classes=text_classes,
                    reference_image_path=reference_image_path, visual_class=visual_class
                )
            except Exception as e:
                logger.warning("Live stream detection error at frame %d: %s", frame_idx, e)
                frame_idx += 1
                continue

            # Update tracker with detections
            track_id_map = {}
            if tracking_state and detections:
                tracked = tracking_state.update(detections, frame_idx)
                for det, tid in tracked:
                    bbox_key = tuple(det["bbox"])
                    track_id_map[bbox_key] = tid
                tracking_state.cleanup_old_tracks(frame_idx)

            # Update feed with annotated version
            try:
                plotted = raw_results[0].plot(labels=True, boxes=True, masks=False, conf=True, font_size=0.4, line_width=1)
                # Overlay track ID labels on annotated frame
                if track_id_map:
                    for det in detections:
                        tid = track_id_map.get(tuple(det["bbox"]), "")
                        if tid:
                            x1, y1 = det["bbox"][0], det["bbox"][1]
                            label = tid.replace("track_", "T")
                            cv2.putText(plotted, label, (x1, y1 - 5),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                _, jpeg_buf = cv2.imencode('.jpg', plotted, [cv2.IMWRITE_JPEG_QUALITY, 70])
                with live_state["latest_frame_lock"]:
                    live_state["latest_frame"] = jpeg_buf.tobytes()
            except Exception:
                pass

            # Move results to CPU for background thread
            raw_results_cpu = [r.cpu() for r in raw_results]

            # Index in background thread
            threading.Thread(
                target=_threaded_index,
                args=(frame.copy(), frame_idx, stream_url, detections, conf_thres, session_id, stream_url, raw_results_cpu),
                kwargs={"track_id_map": track_id_map},
                daemon=True
            ).start()

            # Rule evaluation
            context = {
                "frame_index": frame_idx,
                "tracking_state": tracking_state,
                "fps": requested_fps
            }
            triggered = evaluate_rules(detections, rules, context)
            if triggered:
                event = {
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                    "frame_index": frame_idx,
                    "rules": triggered,
                    "detections": detections
                }
                live_state["events"].append(event)
                max_events = int(CONFIG["live"].get("max_events", 200))
                save_events(live_state["events"][-max_events:])

            frame_idx += 1

    # Start both threads
    reader = threading.Thread(target=_reader_thread, daemon=True)
    detector = threading.Thread(target=_detector_thread, daemon=True)
    reader.start()
    detector.start()

    # Wait for both to finish (stop_flag or reader exits)
    reader.join()
    live_state["stop_flag"] = True
    detector.join(timeout=5)

    cap.release()
    live_state["running"] = False
    logger.info("Live stream stopped: %s", stream_url)


def _visual_search_worker(reference_embedding, source_path, source_type,
                           fps, conf_thres, similarity_threshold, session_id):
    """Visual search worker.
    Video: single-thread sequential read → detect → embed → compare.
    Stream: two-thread (reader + processor) like _live_worker.
    """
    visual_search_state["stop_flag"] = False

    # Open video/stream source
    if source_type == "stream":
        try:
            stream_source = int(source_path)
        except (ValueError, TypeError):
            stream_source = source_path
        if isinstance(stream_source, str):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|analyzeduration;10000000|probesize;10000000"
            cap = cv2.VideoCapture(stream_source, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(stream_source)
    else:
        cap = cv2.VideoCapture(source_path)

    if not cap.isOpened():
        visual_search_state["running"] = False
        visual_search_state["error"] = f"Could not open source: {source_path}"
        logger.error("Visual search: failed to open source: %s", source_path)
        return

    visual_search_state["running"] = True
    visual_search_state["error"] = None

    # For video: compute total frames and frame interval
    if source_type == "video":
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(round(video_fps / fps)))
        visual_search_state["total_frames"] = total_frames
    else:
        total_frames = None
        video_fps = None
        frame_interval = None
        visual_search_state["total_frames"] = None

    logger.info("Visual search started: source=%s, type=%s, fps=%.1f, sim_thres=%.2f",
                source_path, source_type, fps, similarity_threshold)

    def _process_frame(frame, frame_idx):
        """Detect objects, embed crops, compare to reference. Returns annotated frame."""
        try:
            detections, _, _ = detect_objects_from_frame(frame, conf_thres=conf_thres)
        except Exception as e:
            logger.warning("Visual search detection error at frame %d: %s", frame_idx, e)
            visual_search_state["frames_processed"] += 1
            return frame

        logger.info("VS frame %d: %d detections", frame_idx, len(detections))
        annotated = frame.copy()
        h_frame, w_frame = frame.shape[:2]

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_frame, x2), min(h_frame, y2)
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue

            crop_bgr = frame[y1:y2, x1:x2]
            crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

            try:
                crop_vec = encode_crop_embedding_dinov2(crop_pil)
            except Exception as e:
                logger.warning("Visual search embed error: %s", e)
                continue

            similarity = float(np.dot(reference_embedding, crop_vec))

            if similarity >= similarity_threshold:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 3)
                label = f"{similarity:.2f} {det['class']}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), (0, 255, 0), -1)
                cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

                ts = datetime.utcnow().strftime("%H%M%S%f")[:-3]
                match_fname = f"vs_{session_id}_{frame_idx}_{ts}.jpg"
                match_path = VS_MATCHES_DIR / match_fname
                crop_pil.save(str(match_path), quality=85)

                match_entry = {
                    "crop_url": f"/vs_matches/{match_fname}",
                    "similarity": round(similarity, 4),
                    "bbox": [x1, y1, x2, y2],
                    "class": det["class"],
                    "confidence": round(det["confidence"], 3),
                    "frame_index": frame_idx,
                    "timestamp": datetime.utcnow().isoformat() + "Z",
                }
                with visual_search_state["matches_lock"]:
                    visual_search_state["matches"].append(match_entry)
                visual_search_state["match_count"] += 1
            else:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 1)

        visual_search_state["frames_processed"] += 1
        return annotated

    def _update_feed(frame):
        """Encode frame as JPEG and update the MJPEG feed buffer."""
        try:
            _, jpeg_buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            with visual_search_state["latest_frame_lock"]:
                visual_search_state["latest_frame"] = jpeg_buf.tobytes()
        except Exception:
            pass

    if source_type == "video":
        # --- Single-thread sequential processing for video ---
        raw_idx = 0
        # Use processable frame count for accurate progress
        processable_frames = (total_frames // frame_interval) + (1 if total_frames % frame_interval > 0 else 0)
        visual_search_state["total_frames"] = processable_frames
        logger.info("VS video: %d total raw frames, interval=%d, %d frames to process",
                    total_frames, frame_interval, processable_frames)
        while cap.isOpened() and not visual_search_state["stop_flag"]:
            ret, frame = cap.read()
            if not ret:
                break
            if raw_idx % frame_interval != 0:
                raw_idx += 1
                continue

            _update_feed(frame)
            annotated = _process_frame(frame, raw_idx)
            _update_feed(annotated)
            raw_idx += 1
    else:
        # --- Two-thread for stream (reader + processor) ---
        _latest_raw = {"frame": None, "frame_idx": 0, "lock": threading.Lock()}
        detect_interval = 1.0 / max(fps, 0.1)

        def _reader_thread():
            raw_idx = 0
            consecutive_failures = 0
            while cap.isOpened() and not visual_search_state["stop_flag"]:
                ret, frame = cap.read()
                if not ret:
                    consecutive_failures += 1
                    if consecutive_failures >= 30:
                        visual_search_state["stop_flag"] = True
                        break
                    time.sleep(0.05)
                    continue
                consecutive_failures = 0
                _update_feed(frame)
                with _latest_raw["lock"]:
                    _latest_raw["frame"] = frame.copy()
                    _latest_raw["frame_idx"] = raw_idx
                raw_idx += 1

        def _processor_thread():
            last_processed_idx = -1
            while not visual_search_state["stop_flag"]:
                time.sleep(detect_interval)
                if visual_search_state["stop_flag"]:
                    break
                with _latest_raw["lock"]:
                    frame = _latest_raw["frame"]
                    frame_idx = _latest_raw["frame_idx"]
                if frame is None or frame_idx == last_processed_idx:
                    continue
                last_processed_idx = frame_idx
                annotated = _process_frame(frame, frame_idx)
                _update_feed(annotated)

        reader = threading.Thread(target=_reader_thread, daemon=True)
        processor = threading.Thread(target=_processor_thread, daemon=True)
        reader.start()
        processor.start()
        reader.join()
        visual_search_state["stop_flag"] = True
        processor.join(timeout=5)

    cap.release()
    visual_search_state["running"] = False
    logger.info("Visual search stopped: session=%s, matches=%d, frames=%d",
                session_id, visual_search_state["match_count"],
                visual_search_state["frames_processed"])


def index_frame(image_path, original_filename, conf_thres=0.25, source_video=None, frame_ts=None, frame_index=None,
                source_type=None, source_id=None, source_label=None,
                detection_mode='prompt_free', text_classes=None, reference_image_path=None, visual_class=None,
                precomputed_results=None, telemetry=None, track_id_map=None):
    """Index a single frame using detection and embeddings.
    If precomputed_results is provided (ultralytics Results object), skip re-running detection.
    If telemetry is provided (dict with lat, lon, elevation, angles, drone_model, zoom_factor),
    compute georeferenced lat/lon for each detected object's bounding box center.
    """
    # Auto-derive source metadata if not provided
    if source_type is None:
        if source_video and source_video.startswith("live://"):
            source_type = "live_stream"
        elif source_video:
            source_type = "uploaded_video"
        else:
            source_type = "uploaded_image"
    if source_label is None:
        source_label = original_filename
    total_start = time.time()
    file_hash = compute_file_hash(image_path)
    manifest = load_manifest()
    for frame in manifest.get("frames", []):
        if frame.get("frame_hash") == file_hash:
            return {
                "duplicate": True,
                "duplicate_of": frame.get("frame_id"),
                "frame_url": frame.get("frame_url"),
                "object_count": frame.get("object_count", 0),
                "message": "Duplicate frame detected; indexing skipped."
            }

    inference_start = time.time()
    if precomputed_results is not None:
        results = precomputed_results
        info = {"name": "precomputed", "type": "precomputed"}
    else:
        _, info, results = detect_objects_from_frame(
            image_path, conf_thres=conf_thres,
            detection_mode=detection_mode, text_classes=text_classes,
            reference_image_path=reference_image_path, visual_class=visual_class
        )

        # Verify detections with Grounding DINO if enabled
        results = verify_detections(results, image_path, conf_thres)

    inference_time = time.time() - inference_start

    frame_id = str(uuid.uuid4())
    frame_filename = secure_filename(f"{frame_id}_{original_filename}")
    frame_path = INDEX_FRAMES / frame_filename
    frame_rel_path = f"frames/{frame_filename}"
    annot_filename = secure_filename(f"{frame_id}_annot_{original_filename}")
    annot_path = INDEX_FRAMES_ANNOT / annot_filename
    annot_rel_path = f"frames_annotated/{annot_filename}"
    frame_thumb_name = secure_filename(f"{frame_id}_thumb.jpg")
    frame_thumb_path = INDEX_FRAMES_THUMB / frame_thumb_name
    frame_thumb_rel = f"frames_thumb/{frame_thumb_name}"
    annot_thumb_name = secure_filename(f"{frame_id}_annot_thumb.jpg")
    annot_thumb_path = INDEX_ANNOT_THUMB / annot_thumb_name
    annot_thumb_rel = f"frames_annotated_thumb/{annot_thumb_name}"

    save_start = time.time()
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    cv2.imwrite(str(frame_path), img)
    height, width = img.shape[:2]
    plotted = results[0].plot(labels=True, boxes=True, masks=False, conf=True, font_size=0.4, line_width=1)
    # Overlay track ID labels on annotated frame if tracking data is available
    if track_id_map:
        for box in results[0].boxes:
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            tid = track_id_map.get(tuple(bbox), "")
            if tid:
                label = tid.replace("track_", "T")
                cv2.putText(plotted, label, (bbox[0], bbox[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(str(annot_path), plotted)
    save_thumbnail(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), frame_thumb_path, 640)
    save_thumbnail(Image.fromarray(cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)), annot_thumb_path, 640)
    save_time = time.time() - save_start

    objects = []
    points = []

    embed_start = time.time()

    # Pass 1: Collect crops, metadata, save files
    crop_items = []
    pil_crops = []
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        if confidence < conf_thres:
            continue
        bbox = box.xyxy[0].tolist()
        class_name = get_class_name(results, class_id)

        x1, y1, x2, y2 = [int(b) for b in bbox]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            continue

        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        obj_id = str(uuid.uuid4())
        crop_filename = f"{frame_id}_{obj_id}.jpg"
        crop_path = INDEX_CROPS / crop_filename
        crop_rel_path = f"crops/{crop_filename}"
        crop_thumb_name = f"{frame_id}_{obj_id}_thumb.jpg"
        crop_thumb_path = INDEX_CROPS_THUMB / crop_thumb_name
        crop_thumb_rel = f"crops_thumb/{crop_thumb_name}"
        cv2.imwrite(str(crop_path), crop)

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_crop = Image.fromarray(crop_rgb)
        save_thumbnail(pil_crop, crop_thumb_path, 200)
        pil_crops.append(pil_crop)
        crop_items.append({
            "obj_id": obj_id, "class_name": class_name, "confidence": confidence,
            "bbox": [x1, y1, x2, y2], "crop_rel_path": crop_rel_path,
            "crop_thumb_rel": crop_thumb_rel, "pil_crop": pil_crop
        })

    # Batch encode crop embeddings: prefer Qwen3-VL (2048-dim) over DINOv2 (768-dim)
    crop_vectors = None
    if FEATURE_FLAGS.get("enable_qwen3_embed") and pil_crops:
        try:
            crop_vectors = encode_crop_embeddings_qwen3vl_batch(pil_crops)
            logger.info("Qwen3-VL batch encoded %d crops (2048-dim)", len(crop_vectors))
        except Exception as e:
            logger.warning("Qwen3-VL crop encoding failed, trying DINOv2 fallback: %s", e)
            crop_vectors = None
    if crop_vectors is None and FEATURE_FLAGS.get("enable_dinov2") and pil_crops:
        try:
            crop_vectors = encode_crop_embeddings_dinov2_batch(pil_crops)
            logger.info("DINOv2 batch encoded %d crops", len(crop_vectors))
        except Exception as e:
            logger.warning("DINOv2 crop encoding failed, using zero vectors: %s", e)
            crop_vectors = None

    # ── Georeferencing: compute lat/lon for each object bbox center ──
    geo_results = [None] * len(crop_items)
    geo_footprint = None
    if telemetry and crop_items:
        try:
            drone_model = telemetry["drone_model"]
            cam_spec = CAMERA_SPECS[drone_model]
            zoom = telemetry.get("zoom_factor", 1.0)
            # Thermal cameras: ignore zoom
            if "Thermal" in drone_model:
                zoom = 1.0
            K = build_intrinsic_matrix(cam_spec, zoom, width, height)
            R = build_rotation_matrix(
                telemetry["attitude_yaw"], telemetry["attitude_pitch"], telemetry["attitude_roll"],
                telemetry["gimbal_yaw"], telemetry["gimbal_pitch"], telemetry["gimbal_roll"]
            )
            bboxes = [item["bbox"] for item in crop_items]
            geo_results = compute_object_geolocations(
                bboxes, K, R, telemetry["latitude"], telemetry["longitude"], telemetry["elevation"]
            )
            geo_footprint = compute_frame_footprint(
                K, R, telemetry["latitude"], telemetry["longitude"], telemetry["elevation"], width, height
            )
            logger.info("Georeferenced %d/%d objects, footprint has %d corners",
                        sum(1 for g in geo_results if g), len(geo_results),
                        len(geo_footprint) if geo_footprint else 0)
        except Exception as e:
            logger.warning("Georeferencing failed: %s", e)
            geo_results = [None] * len(crop_items)

    # Pass 2: Build payloads for objects
    dummy_vector = [0.0] * OBJECTS_VECTOR_SIZE

    for idx, item in enumerate(crop_items):
        x1, y1, x2, y2 = item["bbox"]
        pil_crop = item["pil_crop"]

        # Skip OCR on small crops (< 50x50px) — unlikely to contain readable text
        if pil_crop.width < 50 or pil_crop.height < 50:
            ocr_items = []
        else:
            ocr_items = run_ocr(pil_crop)

        # Detect license plates if enabled and object is a vehicle
        license_plates = []
        if CONFIG["models"]["license_plate"].get("enabled"):
            license_plates = detect_plates_in_crop(pil_crop, item["class_name"])

        # Compute additional fields for filtering
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        bbox_aspect = bbox_width / bbox_height if bbox_height > 0 else 0

        payload = {
            "frame_id": frame_id,
            "frame_path": frame_rel_path,
            "annotated_frame_path": annot_rel_path,
            "frame_thumb_path": frame_thumb_rel,
            "annotated_frame_thumb_path": annot_thumb_rel,
            "crop_path": item["crop_rel_path"],
            "crop_thumb_path": item["crop_thumb_rel"],
            "class_label": item["class_name"],
            "confidence": item["confidence"],
            "bbox": item["bbox"],
            "bbox_width": bbox_width,
            "bbox_height": bbox_height,
            "bbox_aspect": bbox_aspect,
            "ocr": ocr_items,
            "license_plates": license_plates,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "frame_width": width,
            "frame_height": height,
            "source_video": source_video,
            "frame_ts": frame_ts,
            "frame_index": frame_index,
            "track_id": track_id_map.get(tuple([x1, y1, x2, y2]), "") if track_id_map else "",
            "source_type": source_type,
            "source_id": source_id or "",
            "source_label": source_label or ""
        }

        # Georeferencing fields (None if no telemetry)
        geo = geo_results[idx] if idx < len(geo_results) else None
        payload["object_lat"] = geo[0] if geo else None
        payload["object_lon"] = geo[1] if geo else None
        payload["drone_model"] = telemetry["drone_model"] if telemetry else None

        obj_vector = crop_vectors[idx].tolist() if crop_vectors and idx < len(crop_vectors) else dummy_vector
        points.append(PointStruct(id=item["obj_id"], vector=obj_vector, payload=payload))
        objects.append({
            "id": item["obj_id"],
            "class": item["class_name"],
            "confidence": item["confidence"],
            "bbox": item["bbox"],
            "crop_url": f"/index_assets/{item['crop_rel_path']}",
            "crop_thumb_url": f"/index_assets/{item['crop_thumb_rel']}",
            "frame_url": f"/index_assets/{frame_rel_path}",
            "annotated_frame_url": f"/index_assets/{annot_rel_path}",
            "frame_thumb_url": f"/index_assets/{frame_thumb_rel}",
            "annotated_frame_thumb_url": f"/index_assets/{annot_thumb_rel}",
            "object_lat": geo[0] if geo else None,
            "object_lon": geo[1] if geo else None,
        })

    embed_time = time.time() - embed_start

    db_start = time.time()
    if points:
        client = get_qdrant_client()
        client.upsert(collection_name=OBJECTS_COLLECTION, points=points)
    db_time = time.time() - db_start

    frame_embedding = None
    pil_full = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if FEATURE_FLAGS.get("enable_frame_embeddings"):
        # Use Qwen3-VL-Embedding for full frame if enabled, else fall back to OpenCLIP/CLIP
        if FEATURE_FLAGS.get("enable_qwen3_embed"):
            frame_embedding = encode_frame_embedding_qwen3vl(pil_full)
        elif FEATURE_FLAGS.get("enable_openclip"):
            try:
                frame_embedding = encode_image_embedding_openclip(pil_full)
            except Exception:
                frame_embedding = encode_image_embedding(pil_full)
        else:
            frame_embedding = encode_image_embedding(pil_full)

        ocr_full = run_ocr(pil_full)

        # Collect detected object summaries for frame payload
        detected_objects = []
        for item in crop_items:
            detected_objects.append({
                "obj_id": item["obj_id"],
                "class_label": item["class_name"],
                "confidence": item["confidence"],
                "bbox": item["bbox"],
                "crop_path": item["crop_rel_path"],
                "crop_thumb_path": item["crop_thumb_rel"]
            })

        frame_payload = {
            "frame_id": frame_id,
            "frame_path": frame_rel_path,
            "annotated_frame_path": annot_rel_path,
            "frame_thumb_path": frame_thumb_rel,
            "annotated_frame_thumb_path": annot_thumb_rel,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "source_video": source_video,
            "frame_ts": frame_ts,
            "frame_index": frame_index,
            "caption": "",
            "tags": [],
            "ocr": ocr_full,
            "detected_objects": detected_objects,
            "source_type": source_type,
            "source_id": source_id or "",
            "source_label": source_label or "",
            # Georeferencing data (None if no telemetry provided)
            "telemetry": telemetry,
            "frame_footprint": geo_footprint,
            "drone_model": telemetry["drone_model"] if telemetry else None,
            "drone_lat": telemetry["latitude"] if telemetry else None,
            "drone_lon": telemetry["longitude"] if telemetry else None,
        }
        try:
            client = get_qdrant_client()
            client.upsert(
                collection_name=FRAMES_COLLECTION,
                points=[PointStruct(id=frame_id, vector=frame_embedding.tolist(), payload=frame_payload)]
            )
        except Exception as e:
            logger.warning("Frame embedding upsert failed for %s: %s", frame_id, e)

    # Queue caption generation AFTER frame point exists in Qdrant
    if FEATURE_FLAGS.get("enable_caption"):
        logger.info("Queueing caption for frame %s (queue size: %d, worker alive: %s)",
                     frame_id, _caption_queue.qsize(), _caption_thread.is_alive())
        _caption_queue.put((frame_id, pil_full.copy()))

    manifest["frames"].append({
        "frame_id": frame_id,
        "frame_path": frame_rel_path,
        "frame_url": f"/index_assets/{frame_rel_path}",
        "annotated_frame_path": annot_rel_path,
        "annotated_frame_url": f"/index_assets/{annot_rel_path}",
        "frame_thumb_url": f"/index_assets/{frame_thumb_rel}",
        "annotated_frame_thumb_url": f"/index_assets/{annot_thumb_rel}",
        "frame_hash": file_hash,
        "object_count": len(points),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "source_video": source_video,
        "frame_ts": frame_ts,
        "frame_index": frame_index,
        "caption": "",
        "tags": [],
        "source_type": source_type,
        "source_id": source_id or "",
        "source_label": source_label or "",
        "has_telemetry": telemetry is not None,
        "drone_model": telemetry["drone_model"] if telemetry else None,
        "drone_lat": telemetry["latitude"] if telemetry else None,
        "drone_lon": telemetry["longitude"] if telemetry else None,
    })
    manifest["objects_indexed"] += len(points)
    for obj in objects:
        name = obj["class"]
        manifest["class_counts"][name] = manifest["class_counts"].get(name, 0) + 1
    save_manifest(manifest)

    total_time = time.time() - total_start
    return {
        "frame_id": frame_id,
        "frame_url": f"/index_assets/{frame_rel_path}",
        "annotated_frame_url": f"/index_assets/{annot_rel_path}",
        "frame_thumb_url": f"/index_assets/{frame_thumb_rel}",
        "annotated_frame_thumb_url": f"/index_assets/{annot_thumb_rel}",
        "object_count": len(points),
        "objects": objects,
        "model_info": info,
        "metrics": {
            "inference_time": f"{inference_time*1000:.1f} ms",
            "save_time": f"{save_time*1000:.1f} ms",
            "embedding_time": f"{embed_time*1000:.1f} ms",
            "db_time": f"{db_time*1000:.1f} ms",
            "total_time": f"{total_time*1000:.1f} ms",
            "system": get_system_info()
        }
    }


def _copy_video_to_index(video_path):
    if not video_path:
        return None
    try:
        src = Path(video_path)
        if not src.exists():
            return None
        dest = INDEX_VIDEOS / src.name
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        return str(dest)
    except Exception:
        return None


def _index_video_worker(job_id, video_path, fps=1, conf_thres=0.25, detection_mode='prompt_free', text_classes=None, reference_image_path=None, visual_class=None):
    source_id = f"vid_{job_id}"
    source_label = Path(video_path).name
    jobs = load_jobs()
    job = jobs.get(job_id, {})
    job.update({"status": "running", "started_at": datetime.utcnow().isoformat() + "Z"})
    jobs[job_id] = job
    save_jobs(jobs)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        job.update({"status": "failed", "error": "Could not open video"})
        jobs[job_id] = job
        save_jobs(jobs)
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(int(round(source_fps / max(float(fps), 1e-3))), 1)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    job.update({
        "source_fps": source_fps,
        "frame_interval": frame_interval,
        "total_frames": total_frames,
        "frames_indexed": 0,
        "objects_indexed": 0
    })
    jobs[job_id] = job
    save_jobs(jobs)

    manifest = load_manifest()
    manifest.setdefault("videos", [])
    if video_path and video_path not in [v.get("video_path") for v in manifest.get("videos", [])]:
        manifest["videos"].append({
            "video_path": video_path,
            "source_fps": source_fps,
            "indexed_at": datetime.utcnow().isoformat() + "Z"
        })
        save_manifest(manifest)

    # Initialize tracking for this video if enabled
    if CONFIG["models"]["tracker"].get("enabled"):
        vid_tracking = TrackingState(
            track_buffer=int(CONFIG["models"]["tracker"].get("track_buffer", 30)),
            track_thresh=float(CONFIG["models"]["tracker"].get("track_thresh", 0.5)),
            match_thresh=float(CONFIG["models"]["tracker"].get("match_thresh", 0.8))
        )
        tracking_states[video_path] = vid_tracking
    else:
        vid_tracking = None

    frame_idx = 0
    indexed = 0
    objects = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / source_fps if source_fps else None
            frame_name = f"{job_id}_{frame_idx}.jpg"
            frame_path = UPLOAD_FOLDER / frame_name
            cv2.imwrite(str(frame_path), frame)
            try:
                # Run detection first so we can track across frames
                detections, det_info, raw_results = detect_objects_from_frame(
                    str(frame_path), conf_thres=conf_thres,
                    detection_mode=detection_mode, text_classes=text_classes,
                    reference_image_path=reference_image_path, visual_class=visual_class
                )

                # Update tracker (use sequential index so cleanup_old_tracks works
                # correctly — raw frame_idx jumps by frame_interval which breaks
                # the track_buffer comparison)
                track_id_map = {}
                if vid_tracking and detections:
                    tracked = vid_tracking.update(detections, indexed)
                    for det, tid in tracked:
                        track_id_map[tuple(det["bbox"])] = tid
                    vid_tracking.cleanup_old_tracks(indexed)

                # Move results to CPU for indexing
                raw_results_cpu = [r.cpu() for r in raw_results]

                result = index_frame(
                    str(frame_path),
                    frame_name,
                    conf_thres=conf_thres,
                    source_video=video_path,
                    frame_ts=timestamp,
                    frame_index=frame_idx,
                    source_type="uploaded_video",
                    source_id=source_id,
                    source_label=source_label,
                    precomputed_results=raw_results_cpu,
                    track_id_map=track_id_map
                )
                indexed += 1
                objects += int(result.get("object_count", 0))
            except Exception as e:
                logger.exception("Indexing frame failed: %s", e)
        frame_idx += 1

        if frame_idx % (frame_interval * 10) == 0:
            job.update({"frames_indexed": indexed, "objects_indexed": objects})
            jobs[job_id] = job
            save_jobs(jobs)

    cap.release()
    job.update({
        "status": "completed",
        "finished_at": datetime.utcnow().isoformat() + "Z",
        "frames_indexed": indexed,
        "objects_indexed": objects
    })
    jobs[job_id] = job
    save_jobs(jobs)


def start_index_job(video_path, fps=1, conf_thres=0.25,
                     detection_mode='prompt_free', text_classes=None, reference_image_path=None, visual_class=None):
    job_id = str(uuid.uuid4())[:8]
    jobs = load_jobs()
    jobs[job_id] = {
        "job_id": job_id,
        "video_path": video_path,
        "fps": fps,
        "conf_thres": conf_thres,
        "status": "queued",
        "created_at": datetime.utcnow().isoformat() + "Z"
    }
    save_jobs(jobs)
    t = threading.Thread(target=_index_video_worker,
                         args=(job_id, video_path, fps, conf_thres),
                         kwargs=dict(detection_mode=detection_mode, text_classes=text_classes,
                                     reference_image_path=reference_image_path, visual_class=visual_class),
                         daemon=True)
    t.start()
    return job_id


@app.route('/')
def index():
    """Serve the main dashboard."""
    return render_template('index.html')


# ---------------------------------------------------------------------------
# Multi-model detection helpers
# ---------------------------------------------------------------------------

def _draw_detections(image_path, detections, result_id):
    """Draw bounding boxes on image for non-YOLOE models.

    Returns the URL path to the annotated result image.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    for det in detections:
        bbox = det['bbox']
        label = det['class_name']
        conf = det['confidence']
        # Consistent color per class name (hash-based)
        h = int(hashlib.md5(label.encode()).hexdigest()[:6], 16)
        color = ((h >> 16) & 0xFF, (h >> 8) & 0xFF, h & 0xFF)
        # Ensure minimum brightness
        color = tuple(max(c, 60) for c in color)

        x1, y1, x2, y2 = bbox
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf:.0%}" if isinstance(conf, float) else f"{label} {conf}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    result_dir = OUTPUT_FOLDER / result_id
    result_dir.mkdir(exist_ok=True)
    result_filename = f"result_{result_id}.jpg"
    cv2.imwrite(str(result_dir / result_filename), img)
    return f'/output/{result_id}/{result_filename}'


@app.route('/detection_models', methods=['GET'])
def detection_models():
    """Return available detection models and their capabilities."""
    if not _benchmark_available:
        # Fallback: only YOLOE models
        return jsonify([
            {
                'key': 'yoloe_tv',
                'name': 'YOLOE (Text/Visual)',
                'needs_text_prompt': True,
                'supports_visual': True,
                'supports_prompt_free': False,
                'supports_text': True,
                'vram_gb_approx': 0.5,
                'description': 'Text, Visual, and Auto prompt modes',
            },
            {
                'key': 'yoloe_pf',
                'name': 'YOLOE Prompt-Free',
                'needs_text_prompt': False,
                'supports_visual': False,
                'supports_prompt_free': True,
                'supports_text': False,
                'vram_gb_approx': 0.5,
                'description': 'Auto-detect from 4,585 built-in classes',
            },
        ])

    models = [
        {
            'key': 'yoloe_tv',
            'name': 'YOLOE (Text/Visual)',
            'needs_text_prompt': True,
            'supports_visual': True,
            'supports_prompt_free': False,
            'supports_text': True,
            'vram_gb_approx': 0.5,
            'description': 'Text, Visual, and Auto prompt modes',
        },
        {
            'key': 'yoloe_pf',
            'name': 'YOLOE Prompt-Free',
            'needs_text_prompt': False,
            'supports_visual': False,
            'supports_prompt_free': True,
            'supports_text': False,
            'vram_gb_approx': 0.5,
            'description': 'Auto-detect from 4,585 built-in classes',
        },
    ]
    for key, info in DETECTION_MODEL_REGISTRY.items():
        if info.get('disabled'):
            continue
        if key == 'yoloe_pf':
            continue  # already added above
        models.append({
            'key': key,
            'name': info['name'],
            'needs_text_prompt': info['needs_text_prompt'],
            'supports_visual': False,
            'supports_prompt_free': not info['needs_text_prompt'],
            'supports_text': info['needs_text_prompt'],
            'vram_gb_approx': info.get('vram_gb_approx', 0),
            'description': info.get('description', ''),
        })

    return jsonify(models)


@app.route('/detect', methods=['POST'])
def detect():
    """Handle detection requests."""
    api_start = time.time()

    try:
        method = request.form.get('method', 'text')
        det_model = request.form.get('det_model', 'yoloe_tv')

        # Save uploaded target image
        if 'target_image' not in request.files:
            return jsonify({'error': 'No target image uploaded'}), 400

        target_file = request.files['target_image']
        if target_file.filename == '':
            return jsonify({'error': 'No target image selected'}), 400

        upload_start = time.time()
        target_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{target_file.filename}")
        target_path = str(UPLOAD_FOLDER / target_filename)
        target_file.save(target_path)
        upload_time = time.time() - upload_start

        conf_thres = request.form.get('conf_thres', None)
        conf_thres = float(conf_thres) if conf_thres not in (None, '',) else CONFIG["indexing"].get("conf_thres", 0.25)

        # --- YOLOE paths (text/visual/prompt_free) ---
        if det_model in ('yoloe_tv', 'yoloe_pf'):
            if det_model == 'yoloe_pf':
                method = 'prompt_free'

            if method == 'text':
                classes_str = request.form.get('classes', 'person,car')
                classes = [c.strip() for c in classes_str.split(',') if c.strip()]
                if not classes:
                    return jsonify({'error': 'No valid classes provided'}), 400
                result = process_text_prompt(target_path, classes, conf_thres)

            elif method == 'visual':
                if 'reference_image' not in request.files:
                    return jsonify({'error': 'No reference image uploaded'}), 400

                ref_file = request.files['reference_image']
                if ref_file.filename == '':
                    return jsonify({'error': 'No reference image selected'}), 400

                ref_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{ref_file.filename}")
                ref_path = str(UPLOAD_FOLDER / ref_filename)
                ref_file.save(ref_path)

                class_name = request.form.get('class_name', 'object')
                if not class_name:
                    class_name = 'object'
                result = process_visual_prompt(target_path, ref_path, class_name, conf_thres)

            elif method == 'prompt_free':
                result = process_prompt_free(target_path, conf_thres)

            else:
                return jsonify({'error': f'Unknown method: {method}'}), 400

        # --- Non-YOLOE models via benchmark registry ---
        elif _benchmark_available and det_model in DETECTION_MODEL_REGISTRY:
            text_classes = None
            if DETECTION_MODEL_REGISTRY[det_model].get('needs_text_prompt'):
                classes_str = request.form.get('classes', '')
                text_classes = [c.strip() for c in classes_str.split(',') if c.strip()]
                if not text_classes:
                    text_classes = DEFAULT_DETECTION_CLASSES

            # _run_detection already acquires _gpu_lock internally per-model
            detections, meta = _run_detection(
                det_model, target_path, conf_thres=conf_thres,
                text_classes=text_classes,
            )
            _unload_det_model(det_model)

            result_id = str(uuid.uuid4())[:8]
            result_image_url = _draw_detections(target_path, detections, result_id)

            # Format detections to match YOLOE response structure
            formatted_dets = []
            for d in detections:
                formatted_dets.append({
                    'class': d['class_name'],
                    'confidence': f"{d['confidence']:.1%}",
                    'confidence_raw': d['confidence'],
                    'bbox': d['bbox'],
                })
            formatted_dets.sort(key=lambda x: x['confidence_raw'], reverse=True)

            img = cv2.imread(target_path)
            result = {
                'result_image': result_image_url,
                'detections': formatted_dets,
                'count': len(formatted_dets),
                'metrics': {
                    'method': meta['model_name'],
                    'inference_time': f"{meta['inference_time_ms']:.1f} ms",
                    'total_time': f"{meta['inference_time_ms']:.1f} ms",
                    'fps': f"{1000/meta['inference_time_ms']:.1f}" if meta['inference_time_ms'] > 0 else "N/A",
                    'model_info': meta['model_name'],
                    'system': get_system_info(),
                    'image_size': f"{img.shape[1]}x{img.shape[0]}" if img is not None else "unknown",
                },
            }
        else:
            return jsonify({'error': f'Unknown detection model: {det_model}'}), 400

        # Add API-level metrics
        result['metrics']['upload_time'] = f"{upload_time*1000:.1f} ms"
        result['metrics']['api_total_time'] = f"{(time.time() - api_start)*1000:.1f} ms"

        return jsonify(result)

    except Exception as e:
        logger.exception("detect failed: %s", e)
        return jsonify({'error': str(e)}), 500


@app.route('/index_frame', methods=['POST'])
def index_frame_api():
    """Upload a frame, run prompt-free detection, and store embeddings."""
    try:
        if 'frame_image' not in request.files:
            return jsonify({'error': 'No frame image uploaded'}), 400

        frame_file = request.files['frame_image']
        if frame_file.filename == '':
            return jsonify({'error': 'No frame image selected'}), 400

        upload_start = time.time()
        frame_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{frame_file.filename}")
        frame_temp_path = str(UPLOAD_FOLDER / frame_filename)
        frame_file.save(frame_temp_path)
        upload_time = time.time() - upload_start

        index_start = time.time()
        conf_thres = request.form.get('conf_thres', None)
        conf_thres = float(conf_thres) if conf_thres not in (None, '',) else CONFIG["indexing"].get("conf_thres", 0.25)
        frame_id_prefix = str(uuid.uuid4())[:8]

        det_mode = request.form.get('detection_mode', 'prompt_free')
        text_cls = None
        ref_img_path = None
        vis_class = None
        if det_mode == 'text':
            tc = request.form.get('text_classes', '')
            text_cls = [c.strip() for c in tc.split(',') if c.strip()] or None
        elif det_mode == 'visual':
            vis_class = request.form.get('visual_class', 'object')
            if 'reference_image' in request.files and request.files['reference_image'].filename:
                ref_file = request.files['reference_image']
                ref_name = secure_filename(f"{uuid.uuid4().hex[:8]}_{ref_file.filename}")
                ref_img_path = str(UPLOAD_FOLDER / ref_name)
                ref_file.save(ref_img_path)

        # ── Parse optional georeferencing telemetry ──
        telemetry = None
        drone_model = request.form.get('drone_model', '').strip()
        if drone_model:
            if drone_model not in CAMERA_SPECS:
                return jsonify({'error': f'Unknown drone model: {drone_model}. '
                                f'Valid: {", ".join(CAMERA_SPECS.keys())}'}), 400
            _telem_fields = {
                'latitude': 'latitude', 'longitude': 'longitude', 'elevation': 'elevation',
                'attitude_yaw': 'attitude_yaw', 'attitude_pitch': 'attitude_pitch',
                'attitude_roll': 'attitude_roll', 'gimbal_yaw': 'gimbal_yaw',
                'gimbal_pitch': 'gimbal_pitch', 'gimbal_roll': 'gimbal_roll',
            }
            telemetry = {'drone_model': drone_model}
            missing = []
            for form_key, telem_key in _telem_fields.items():
                val = request.form.get(form_key, '').strip()
                if val == '':
                    missing.append(form_key)
                else:
                    try:
                        telemetry[telem_key] = float(val)
                    except ValueError:
                        return jsonify({'error': f'Invalid number for {form_key}: {val}'}), 400
            if missing:
                return jsonify({'error': f'Drone model selected but missing telemetry fields: {", ".join(missing)}'}), 400
            # Zoom factor: default 1.0; forced to 1.0 for thermal cameras
            zoom_val = request.form.get('zoom_factor', '1.0').strip()
            try:
                telemetry['zoom_factor'] = float(zoom_val) if zoom_val else 1.0
            except ValueError:
                telemetry['zoom_factor'] = 1.0
            if "Thermal" in drone_model:
                telemetry['zoom_factor'] = 1.0

        result = index_frame(frame_temp_path, frame_file.filename, conf_thres=conf_thres,
                             source_type="uploaded_image",
                             source_id=f"img_{frame_id_prefix}",
                             source_label=frame_file.filename,
                             detection_mode=det_mode, text_classes=text_cls,
                             reference_image_path=ref_img_path, visual_class=vis_class,
                             telemetry=telemetry)
        index_time = time.time() - index_start
        base_metrics = result.get("metrics", {})
        base_metrics.update({
            "upload_time": f"{upload_time*1000:.1f} ms",
            "index_time": f"{index_time*1000:.1f} ms",
            "method": "Prompt-Free Indexing"
        })
        result["metrics"] = base_metrics

        return jsonify(result)
    except Exception as e:
        logger.exception("index_video_api failed: %s", e)
        return jsonify({'error': str(e)}), 500


@app.route('/index_video', methods=['POST'])
def index_video_api():
    """Upload a video or provide a path, then index frames in background."""
    try:
        video_path = None
        fps = float(request.form.get("fps", CONFIG["indexing"].get("fps", 1)))
        conf_thres = float(request.form.get("conf_thres", CONFIG["indexing"].get("conf_thres", 0.25)))
        fps = max(fps, 0.1)
        conf_thres = _clamp(conf_thres, 0.0, 1.0)

        if 'video_file' in request.files and request.files['video_file'].filename:
            video_file = request.files['video_file']
            filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{video_file.filename}")
            video_path = str(INDEX_VIDEOS / filename)
            video_file.save(video_path)
        else:
            video_path = request.form.get("video_path")
            if video_path:
                copied = _copy_video_to_index(video_path)
                video_path = copied or video_path

        if not video_path:
            return jsonify({"error": "No video provided"}), 400

        det_mode = request.form.get('detection_mode', 'prompt_free')
        text_cls = None
        ref_img_path = None
        vis_class = None
        if det_mode == 'text':
            tc = request.form.get('text_classes', '')
            text_cls = [c.strip() for c in tc.split(',') if c.strip()] or None
        elif det_mode == 'visual':
            vis_class = request.form.get('visual_class', 'object')
            if 'reference_image' in request.files and request.files['reference_image'].filename:
                ref_file = request.files['reference_image']
                ref_name = secure_filename(f"{uuid.uuid4().hex[:8]}_{ref_file.filename}")
                ref_img_path = str(UPLOAD_FOLDER / ref_name)
                ref_file.save(ref_img_path)

        job_id = start_index_job(video_path, fps=fps, conf_thres=conf_thres,
                                 detection_mode=det_mode, text_classes=text_cls,
                                 reference_image_path=ref_img_path, visual_class=vis_class)
        return jsonify({"job_id": job_id, "video_path": video_path})
    except Exception as e:
        logger.exception("detect failed: %s", e)
        return jsonify({'error': str(e)}), 500


@app.route('/index_job/<job_id>', methods=['GET'])
def index_job_api(job_id):
    jobs = load_jobs()
    job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route('/index_stats', methods=['GET'])
def index_stats():
    """Return summary stats for indexed objects and frames."""
    manifest = load_manifest()
    try:
        client = get_qdrant_client()
        count = client.count(collection_name=OBJECTS_COLLECTION, exact=True).count
        frame_count = client.count(collection_name=FRAMES_COLLECTION, exact=True).count
    except Exception:
        count = manifest.get("objects_indexed", 0)
        frame_count = len(manifest.get("frames", []))

    return jsonify({
        "frames_indexed": len(manifest.get("frames", [])),
        "objects_indexed": count,
        "unique_classes": len(manifest.get("class_counts", {})),
        "frame_vectors": frame_count
    })


@app.route('/health', methods=['GET'])
def health():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "vram_used_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }
    loaded = []
    if qwen3_embedder is not None:
        loaded.append("Qwen3-VL-Embedding-2B")
    if dinov2_model is not None:
        loaded.append("DINOv2-base")
    if qwen_captioner is not None:
        loaded.append("Qwen2-VL-2B-Instruct (captioner)")
    if openclip_model is not None:
        loaded.append("OpenCLIP")
    if clip_model is not None:
        loaded.append("CLIP")
    if paddle_ocr is not None:
        loaded.append("PaddleOCR")
    return jsonify({
        "status": "ok",
        "gpu_available": torch.cuda.is_available(),
        "gpu": gpu_info,
        "loaded_models": loaded,
        "feature_flags": FEATURE_FLAGS,
        "config": {
            "index_fps": CONFIG["indexing"].get("fps"),
            "index_conf": CONFIG["indexing"].get("conf_thres"),
            "live_fps": CONFIG["live"].get("fps"),
            "live_conf": CONFIG["live"].get("conf_thres")
        }
    })


@app.route('/api/config', methods=['GET'])
def get_config():
    """Return current runtime configuration."""
    return jsonify({
        "feature_flags": FEATURE_FLAGS,
        "indexing": {
            "fps": CONFIG["indexing"].get("fps"),
            "conf_thres": CONFIG["indexing"].get("conf_thres"),
        },
        "live": {
            "fps": CONFIG["live"].get("fps"),
            "conf_thres": CONFIG["live"].get("conf_thres"),
        },
        "models": {
            "captioner_enabled": FEATURE_FLAGS.get("enable_caption"),
            "captioner_model": CONFIG["models"]["captioner"].get("model_id"),
            "ocr_enabled": FEATURE_FLAGS.get("enable_ocr"),
            "qwen3_embed_enabled": FEATURE_FLAGS.get("enable_qwen3_embed"),
            "qwen3_embed_model": CONFIG["models"]["embeddings"].get("qwen3_embed_model"),
            "openclip_enabled": FEATURE_FLAGS.get("enable_openclip"),
            "dinov2_enabled": FEATURE_FLAGS.get("enable_dinov2"),
            "dinov2_model": CONFIG["models"]["embeddings"].get("dinov2_model"),
        }
    })


@app.route('/api/config', methods=['POST'])
def update_config():
    """Update runtime configuration. Optionally persist to config.yaml."""
    data = request.get_json(silent=True) or {}
    changes = []

    # Feature flag toggles
    flags = data.get("feature_flags", {})
    for key in ("enable_caption", "enable_ocr", "enable_qwen3_embed", "enable_openclip", "enable_dinov2"):
        if key in flags:
            old = FEATURE_FLAGS.get(key)
            FEATURE_FLAGS[key] = bool(flags[key])
            if old != FEATURE_FLAGS[key]:
                changes.append(f"{key}: {old} -> {FEATURE_FLAGS[key]}")

    # Indexing config
    idx = data.get("indexing", {})
    if "fps" in idx:
        val = _clamp(float(idx["fps"]), 0.1, 30)
        CONFIG["indexing"]["fps"] = val
        changes.append(f"indexing.fps -> {val}")
    if "conf_thres" in idx:
        val = _clamp(float(idx["conf_thres"]), 0.01, 1.0)
        CONFIG["indexing"]["conf_thres"] = val
        changes.append(f"indexing.conf_thres -> {val}")

    # Live config
    lv = data.get("live", {})
    if "fps" in lv:
        val = _clamp(float(lv["fps"]), 0.1, 30)
        CONFIG["live"]["fps"] = val
        changes.append(f"live.fps -> {val}")
    if "conf_thres" in lv:
        val = _clamp(float(lv["conf_thres"]), 0.01, 1.0)
        CONFIG["live"]["conf_thres"] = val
        changes.append(f"live.conf_thres -> {val}")

    # Persist to config.yaml if requested
    if data.get("save", False):
        try:
            cfg = {}
            if DEFAULT_CONFIG_PATH.exists():
                with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as f:
                    cfg = yaml.safe_load(f) or {}
            cfg.setdefault("models", {}).setdefault("captioner", {})["enabled"] = FEATURE_FLAGS["enable_caption"]
            cfg.setdefault("models", {}).setdefault("ocr", {})["enabled"] = FEATURE_FLAGS["enable_ocr"]
            cfg.setdefault("models", {}).setdefault("embeddings", {})["use_qwen3_vl_embed"] = FEATURE_FLAGS["enable_qwen3_embed"]
            cfg["models"]["embeddings"]["use_openclip"] = FEATURE_FLAGS["enable_openclip"]
            cfg["models"]["embeddings"]["use_dinov2"] = FEATURE_FLAGS["enable_dinov2"]
            cfg.setdefault("indexing", {})["fps"] = CONFIG["indexing"]["fps"]
            cfg["indexing"]["conf_thres"] = CONFIG["indexing"]["conf_thres"]
            cfg.setdefault("live", {})["fps"] = CONFIG["live"]["fps"]
            cfg["live"]["conf_thres"] = CONFIG["live"]["conf_thres"]
            with open(DEFAULT_CONFIG_PATH, "w", encoding="utf-8") as f:
                yaml.dump(cfg, f, default_flow_style=False)
            changes.append("saved to config.yaml")
        except Exception as e:
            logger.error("Failed to save config.yaml: %s", e)
            return jsonify({"error": f"Failed to save: {e}", "changes": changes}), 500

    logger.info("Config updated: %s", ", ".join(changes) if changes else "no changes")
    return jsonify({"ok": True, "changes": changes})


@app.route('/index_classes', methods=['GET'])
def index_classes():
    """Return unique classes and counts."""
    manifest = load_manifest()
    class_counts = manifest.get("class_counts", {})
    if class_counts:
        items = [{"class": k, "count": v} for k, v in class_counts.items()]
        items.sort(key=lambda x: (-x["count"], x["class"]))
        return jsonify({"classes": items, "source": "manifest"})

    # Fallback: build class counts from vector DB if manifest is empty
    client = get_qdrant_client()
    counts = {}
    limit = 1000
    next_page = None
    scanned = 0

    while True:
        points, next_page = client.scroll(
            collection_name=OBJECTS_COLLECTION,
            limit=limit,
            with_payload=True,
            offset=next_page
        )
        for p in points:
            payload = p.payload or {}
            label = payload.get("class_label")
            if label:
                counts[label] = counts.get(label, 0) + 1
        scanned += len(points)
        if not next_page or scanned >= 5000:
            break

    items = [{"class": k, "count": v} for k, v in counts.items()]
    items.sort(key=lambda x: (-x["count"], x["class"]))
    return jsonify({"classes": items, "source": "vector_db", "scanned": scanned, "truncated": scanned >= 5000})


@app.route('/index_frames', methods=['GET'])
def index_frames():
    """Return a list of indexed frames."""
    manifest = load_manifest()
    frames = manifest.get("frames", [])
    return jsonify({
        "frames": frames[-100:][::-1]
    })


@app.route('/index_sources', methods=['GET'])
def index_sources():
    """Return source groups with frame counts, timestamps, labels."""
    manifest = load_manifest()
    sources = {}
    for frame in manifest.get("frames", []):
        sid = frame.get("source_id", "")
        if not sid:
            continue
        if sid not in sources:
            sources[sid] = {
                "source_id": sid,
                "source_type": frame.get("source_type", "unknown"),
                "source_label": frame.get("source_label", ""),
                "frame_count": 0,
                "first_frame_at": frame.get("created_at", ""),
                "last_frame_at": frame.get("created_at", ""),
            }
        sources[sid]["frame_count"] += 1
        sources[sid]["last_frame_at"] = frame.get("created_at", "")
    source_list = sorted(sources.values(), key=lambda s: s.get("last_frame_at", ""), reverse=True)
    return jsonify({"sources": source_list})


@app.route('/frame_detail/<frame_id>', methods=['GET'])
def frame_detail(frame_id):
    """Return full detail for a frame: metadata, caption, tags, and all detected objects."""
    manifest = load_manifest()
    frame_meta = None
    for f in manifest.get("frames", []):
        if f.get("frame_id") == frame_id:
            frame_meta = f
            break
    if not frame_meta:
        return jsonify({"error": "Frame not found"}), 404

    # Get all objects for this frame from the vector DB
    objects = []
    try:
        client = get_qdrant_client()
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        points, _ = client.scroll(
            collection_name=OBJECTS_COLLECTION,
            limit=500,
            with_payload=True,
            scroll_filter=Filter(must=[
                FieldCondition(key="frame_id", match=MatchValue(value=frame_id))
            ])
        )
        for p in points:
            payload = p.payload or {}
            objects.append({
                "id": p.id,
                "class": payload.get("class_label", "unknown"),
                "confidence": payload.get("confidence", 0),
                "bbox": payload.get("bbox"),
                "ocr": payload.get("ocr", []),
                "license_plates": payload.get("license_plates", []),
                "crop_url": f"/index_assets/{payload.get('crop_path')}" if payload.get("crop_path") else None,
                "crop_thumb_url": f"/index_assets/{payload.get('crop_thumb_path')}" if payload.get("crop_thumb_path") else None,
                "object_lat": payload.get("object_lat"),
                "object_lon": payload.get("object_lon"),
            })
    except Exception as e:
        logger.warning("frame_detail objects lookup failed: %s", e)

    # Get frame-level data from frames collection if available
    frame_caption = frame_meta.get("caption", "")
    frame_tags = frame_meta.get("tags", [])
    frame_ocr = []
    frame_telemetry = None
    frame_footprint = None
    try:
        client = get_qdrant_client()
        result = client.retrieve(
            collection_name=FRAMES_COLLECTION,
            ids=[frame_id],
            with_payload=True
        )
        if result:
            fp = result[0].payload or {}
            frame_caption = fp.get("caption", frame_caption)
            frame_tags = fp.get("tags", frame_tags)
            frame_ocr = fp.get("ocr", [])
            frame_telemetry = fp.get("telemetry")
            frame_footprint = fp.get("frame_footprint")
    except Exception:
        pass

    return jsonify({
        "frame": frame_meta,
        "caption": frame_caption,
        "tags": frame_tags,
        "frame_ocr": frame_ocr,
        "objects": objects,
        "object_count": len(objects),
        "has_telemetry": frame_telemetry is not None,
        "telemetry": frame_telemetry,
        "frame_footprint": frame_footprint,
        "drone_model": frame_meta.get("drone_model"),
    })


@app.route('/pixel_to_latlon', methods=['POST'])
def pixel_to_latlon_api():
    """Convert a pixel coordinate (u, v) on an indexed frame to (lat, lon).

    Requires the frame to have been indexed with telemetry data.
    Used for click-on-frame → open-in-Google-Maps functionality.
    """
    data = request.get_json(silent=True) or {}
    frame_id = data.get("frame_id")
    u = data.get("u")
    v = data.get("v")
    if not frame_id or u is None or v is None:
        return jsonify({"error": "frame_id, u, and v are required"}), 400

    try:
        u = float(u)
        v = float(v)
    except (ValueError, TypeError):
        return jsonify({"error": "u and v must be numbers"}), 400

    # Retrieve stored telemetry from frames collection
    try:
        client = get_qdrant_client()
        result = client.retrieve(
            collection_name=FRAMES_COLLECTION,
            ids=[frame_id],
            with_payload=True
        )
    except Exception as e:
        return jsonify({"error": f"DB lookup failed: {e}"}), 500

    if not result:
        return jsonify({"error": "Frame not found in vector DB"}), 404

    fp = result[0].payload or {}
    telem = fp.get("telemetry")
    if not telem:
        return jsonify({"error": "Frame has no telemetry data"}), 400

    # Reconstruct K and R from stored telemetry
    try:
        drone_model = telem["drone_model"]
        cam_spec = CAMERA_SPECS[drone_model]
        zoom = telem.get("zoom_factor", 1.0)
        if "Thermal" in drone_model:
            zoom = 1.0

        # Use frame dimensions from the object payloads or image file
        # We need the original image dimensions — stored in object payloads as frame_width/frame_height
        frame_w = None
        frame_h = None
        try:
            obj_points, _ = client.scroll(
                collection_name=OBJECTS_COLLECTION,
                limit=1,
                with_payload=True,
                scroll_filter=Filter(must=[FieldCondition(key="frame_id", match=MatchValue(value=frame_id))])
            )
            if obj_points:
                frame_w = obj_points[0].payload.get("frame_width")
                frame_h = obj_points[0].payload.get("frame_height")
        except Exception:
            pass

        if not frame_w or not frame_h:
            # Fallback: use camera spec resolution
            frame_w = cam_spec["width"]
            frame_h = cam_spec["height"]

        K = build_intrinsic_matrix(cam_spec, zoom, frame_w, frame_h)
        R = build_rotation_matrix(
            telem["attitude_yaw"], telem["attitude_pitch"], telem["attitude_roll"],
            telem["gimbal_yaw"], telem["gimbal_pitch"], telem["gimbal_roll"]
        )
        result_latlon = pixel_to_latlon(u, v, K, R, telem["latitude"], telem["longitude"], telem["elevation"])
        if result_latlon is None:
            return jsonify({"error": "Pixel ray does not intersect ground (points above horizon)"}), 400
        return jsonify({"lat": result_latlon[0], "lon": result_latlon[1]})
    except Exception as e:
        logger.exception("pixel_to_latlon failed: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route('/camera_specs', methods=['GET'])
def camera_specs_api():
    """Return available drone models and their camera specs for the frontend dropdown."""
    return jsonify({"specs": CAMERA_SPECS, "models": list(CAMERA_SPECS.keys())})


@app.route('/index_objects', methods=['GET'])
def index_objects():
    """Return indexed objects (for class grouping and thumbnails)."""
    class_label = request.args.get("class_label")
    limit = int(request.args.get("limit", 200))

    query_filter = build_qdrant_filter(None, class_label)
    client = get_qdrant_client()

    points, _ = client.scroll(
        collection_name=OBJECTS_COLLECTION,
        limit=limit,
        with_payload=True,
        scroll_filter=query_filter
    )

    items = []
    for r in points:
        payload = r.payload or {}
        items.append({
            "id": r.id,
            "class": payload.get("class_label"),
            "confidence": payload.get("confidence"),
            "bbox": payload.get("bbox"),
            "crop_url": f"/index_assets/{payload.get('crop_path')}" if payload.get("crop_path") else None,
            "crop_thumb_url": f"/index_assets/{payload.get('crop_thumb_path')}" if payload.get("crop_thumb_path") else None,
            "frame_url": f"/index_assets/{payload.get('frame_path')}" if payload.get("frame_path") else None,
            "annotated_frame_url": f"/index_assets/{payload.get('annotated_frame_path')}" if payload.get("annotated_frame_path") else None,
            "frame_thumb_url": f"/index_assets/{payload.get('frame_thumb_path')}" if payload.get("frame_thumb_path") else None,
            "annotated_frame_thumb_url": f"/index_assets/{payload.get('annotated_frame_thumb_path')}" if payload.get("annotated_frame_thumb_path") else None,
            "frame_id": payload.get("frame_id"),
            "timestamp": payload.get("timestamp"),
            "track_id": payload.get("track_id", "")
        })

    return jsonify({"objects": items})


def _encode_query_vector(text=None, pil_image=None):
    """Encode a text and/or image query into a vector using the active embedding model."""
    text_vec = None
    img_vec = None

    if text:
        if FEATURE_FLAGS.get("enable_qwen3_embed"):
            text_vec = encode_text_embedding_qwen3vl(text)
        elif FEATURE_FLAGS.get("enable_openclip"):
            try:
                text_vec = encode_text_embedding_openclip(text)
            except Exception:
                text_vec = encode_text_embedding(text)
        else:
            text_vec = encode_text_embedding(text)

    if pil_image is not None:
        if FEATURE_FLAGS.get("enable_qwen3_embed"):
            img_vec = encode_frame_embedding_qwen3vl(pil_image)
        elif FEATURE_FLAGS.get("enable_openclip"):
            try:
                img_vec = encode_image_embedding_openclip(pil_image)
            except Exception:
                img_vec = encode_image_embedding(pil_image)
        else:
            img_vec = encode_image_embedding(pil_image)

    if text_vec is not None and img_vec is not None:
        return (text_vec + img_vec) / 2.0
    return text_vec if text_vec is not None else img_vec


def _format_frame_result(point):
    """Format a Qdrant frame point into a search result dict."""
    payload = point.payload or {}
    detected_objects = payload.get("detected_objects", [])
    # Format detected objects with URLs
    formatted_objects = []
    for obj in detected_objects:
        formatted_objects.append({
            "id": obj.get("obj_id"),
            "class": obj.get("class_label"),
            "confidence": obj.get("confidence"),
            "bbox": obj.get("bbox"),
            "crop_url": f"/index_assets/{obj.get('crop_path')}" if obj.get("crop_path") else None,
            "crop_thumb_url": f"/index_assets/{obj.get('crop_thumb_path')}" if obj.get("crop_thumb_path") else None
        })
    return {
        "id": point.id,
        "score": float(point.score),
        "frame_id": payload.get("frame_id"),
        "frame_url": f"/index_assets/{payload.get('frame_path')}" if payload.get("frame_path") else None,
        "annotated_frame_url": f"/index_assets/{payload.get('annotated_frame_path')}" if payload.get("annotated_frame_path") else None,
        "frame_thumb_url": f"/index_assets/{payload.get('frame_thumb_path')}" if payload.get("frame_thumb_path") else None,
        "annotated_frame_thumb_url": f"/index_assets/{payload.get('annotated_frame_thumb_path')}" if payload.get("annotated_frame_thumb_path") else None,
        "caption": payload.get("caption", ""),
        "tags": payload.get("tags", []),
        "ocr": payload.get("ocr", []),
        "detected_objects": formatted_objects,
        "timestamp": payload.get("timestamp"),
        "source_type": payload.get("source_type"),
        "source_label": payload.get("source_label")
    }


@app.route('/search_text', methods=['POST'])
def search_text():
    """Search indexed frames by natural language text."""
    data = request.get_json(silent=True) or {}
    query = (data.get("query") or "").strip()
    if not query:
        return jsonify({"error": "Query text is required"}), 400

    limit = int(data.get("limit", 20))

    query_vector = _encode_query_vector(text=query)

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=FRAMES_COLLECTION,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    )

    items = [_format_frame_result(r) for r in response.points]

    return jsonify({"query": query, "results": items})


@app.route('/search_hybrid', methods=['POST'])
def search_hybrid():
    """Hybrid search combining text and optional image query against frames."""
    query_text = None
    pil_img = None
    limit = 20

    if request.content_type and request.content_type.startswith("multipart"):
        query_text = request.form.get("query", "").strip() or None
        limit = int(request.form.get("limit", 20))
        if 'query_image' in request.files and request.files['query_image'].filename:
            query_file = request.files['query_image']
            temp_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{query_file.filename}")
            temp_path = str(UPLOAD_FOLDER / temp_filename)
            query_file.save(temp_path)
            pil_img = Image.open(temp_path).convert("RGB")
    else:
        data = request.get_json(silent=True) or {}
        query_text = (data.get("query") or "").strip() or None
        limit = int(data.get("limit", 20))

    query_vector = _encode_query_vector(text=query_text, pil_image=pil_img)

    if query_vector is None:
        return jsonify({"error": "Query text or image is required"}), 400

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=FRAMES_COLLECTION,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    )

    items = [_format_frame_result(r) for r in response.points]

    return jsonify({"query": query_text or "", "results": items})


@app.route('/search_image', methods=['POST'])
def search_image():
    """Search indexed frames by visual similarity."""
    if 'query_image' not in request.files:
        return jsonify({'error': 'No query image uploaded'}), 400

    query_file = request.files['query_image']
    if query_file.filename == '':
        return jsonify({'error': 'No query image selected'}), 400

    temp_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{query_file.filename}")
    temp_path = str(UPLOAD_FOLDER / temp_filename)
    query_file.save(temp_path)

    pil_img = Image.open(temp_path).convert("RGB")
    query_vector = _encode_query_vector(pil_image=pil_img)

    limit = int(request.form.get("limit", 20))

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=FRAMES_COLLECTION,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True
    )

    items = [_format_frame_result(r) for r in response.points]

    return jsonify({"results": items})


@app.route('/search_objects', methods=['POST'])
def search_objects():
    """Search detected object crops by visual similarity.
    Uses Qwen3-VL embeddings (2048-dim) when enabled, DINOv2 (768-dim) as fallback."""
    if not (FEATURE_FLAGS.get("enable_qwen3_embed") or FEATURE_FLAGS.get("enable_dinov2")):
        return jsonify({"error": "No object embedding model is enabled"}), 400

    if 'query_image' not in request.files:
        return jsonify({"error": "No query image uploaded"}), 400

    query_file = request.files['query_image']
    if query_file.filename == '':
        return jsonify({"error": "No query image selected"}), 400

    temp_filename = secure_filename(f"{str(uuid.uuid4())[:8]}_{query_file.filename}")
    temp_path = str(UPLOAD_FOLDER / temp_filename)
    query_file.save(temp_path)

    pil_img = Image.open(temp_path).convert("RGB")
    # Use same model as indexing: Qwen3-VL (2048-dim) or DINOv2 (768-dim)
    if FEATURE_FLAGS.get("enable_qwen3_embed"):
        query_vector = encode_crop_embedding_qwen3vl(pil_img)
    else:
        query_vector = encode_crop_embedding_dinov2(pil_img)

    limit = int(request.form.get("limit", 30))
    class_label = request.form.get("class_label", "").strip() or None
    min_confidence = request.form.get("min_confidence", "").strip() or None

    # Build optional Qdrant filters
    must_conditions = []
    if class_label:
        must_conditions.append(FieldCondition(key="class_label", match=MatchValue(value=class_label)))
    if min_confidence:
        must_conditions.append(FieldCondition(key="confidence", range=Range(gte=float(min_confidence))))

    query_filter = Filter(must=must_conditions) if must_conditions else None

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=OBJECTS_COLLECTION,
        query=query_vector.tolist(),
        limit=limit,
        with_payload=True,
        query_filter=query_filter
    )

    items = []
    for point in response.points:
        payload = point.payload or {}
        items.append({
            "id": point.id,
            "score": float(point.score),
            "class": payload.get("class_label"),
            "confidence": payload.get("confidence"),
            "bbox": payload.get("bbox"),
            "crop_url": f"/index_assets/{payload.get('crop_path')}" if payload.get("crop_path") else None,
            "crop_thumb_url": f"/index_assets/{payload.get('crop_thumb_path')}" if payload.get("crop_thumb_path") else None,
            "frame_id": payload.get("frame_id"),
            "frame_url": f"/index_assets/{payload.get('frame_path')}" if payload.get("frame_path") else None,
            "frame_thumb_url": f"/index_assets/{payload.get('frame_thumb_path')}" if payload.get("frame_thumb_path") else None,
            "annotated_frame_url": f"/index_assets/{payload.get('annotated_frame_path')}" if payload.get("annotated_frame_path") else None,
            "annotated_frame_thumb_url": f"/index_assets/{payload.get('annotated_frame_thumb_path')}" if payload.get("annotated_frame_thumb_path") else None,
            "source_type": payload.get("source_type"),
            "source_label": payload.get("source_label"),
            "timestamp": payload.get("timestamp"),
            # Georeferencing fields (null if frame wasn't indexed with telemetry)
            "object_lat": payload.get("object_lat"),
            "object_lon": payload.get("object_lon"),
            "drone_model": payload.get("drone_model"),
        })

    return jsonify({"results": items})


@app.route('/object/<obj_id>', methods=['GET'])
def get_object(obj_id):
    client = get_qdrant_client()
    try:
        result = client.retrieve(
            collection_name=OBJECTS_COLLECTION,
            ids=[obj_id],
            with_payload=True
        )
    except Exception:
        result = []
    if not result:
        return jsonify({"error": "Object not found"}), 404
    payload = result[0].payload or {}
    return jsonify({
        "id": obj_id,
        "payload": payload
    })


@app.route('/frame/<frame_id>', methods=['GET'])
def get_frame(frame_id):
    manifest = load_manifest()
    frame_meta = None
    for f in manifest.get("frames", []):
        if f.get("frame_id") == frame_id:
            frame_meta = f
            break
    client = get_qdrant_client()
    points, _ = client.scroll(
        collection_name=OBJECTS_COLLECTION,
        limit=200,
        with_payload=True,
        scroll_filter=Filter(must=[FieldCondition(key="frame_id", match=MatchValue(value=frame_id))])
    )
    objects = []
    for r in points:
        payload = r.payload or {}
        objects.append({
            "id": r.id,
            "class": payload.get("class_label"),
            "confidence": payload.get("confidence"),
            "bbox": payload.get("bbox"),
            "ocr": payload.get("ocr"),
            "crop_url": f"/index_assets/{payload.get('crop_path')}" if payload.get("crop_path") else None,
            "crop_thumb_url": f"/index_assets/{payload.get('crop_thumb_path')}" if payload.get("crop_thumb_path") else None,
        })
    return jsonify({"frame": frame_meta, "objects": objects})


@app.route('/live/start', methods=['POST'])
def live_start():
    data = request.get_json(silent=True) or {}
    stream_url = data.get("stream_url")
    if not stream_url:
        return jsonify({"success": False, "error": "stream_url is required"}), 400
    fps = float(data.get("fps", CONFIG["live"].get("fps", 1)))
    conf_thres = float(data.get("conf_thres", CONFIG["live"].get("conf_thres", 0.25)))
    fps = max(fps, 0.1)
    conf_thres = _clamp(conf_thres, 0.0, 1.0)
    rules = data.get("rules", [])
    det_mode = data.get("detection_mode", "prompt_free")
    text_cls = None
    ref_img_path = None
    vis_class = None
    if det_mode == 'text':
        tc = data.get("text_classes", "")
        text_cls = [c.strip() for c in tc.split(',') if c.strip()] if isinstance(tc, str) else tc
    elif det_mode == 'visual':
        vis_class = data.get("visual_class", "object")
        # Reference image must be uploaded via multipart; for JSON, accept a path
        ref_img_path = data.get("reference_image_path")

    if live_state["running"]:
        return jsonify({"success": True, "status": "already_running", "session_id": live_state.get("session_id", "")})
    session_id = f"live_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    live_state["events"] = []
    save_events([])
    live_state["error"] = None
    live_state["session_id"] = session_id
    t = threading.Thread(target=_live_worker,
                         args=(stream_url, fps, conf_thres, rules, session_id),
                         kwargs=dict(detection_mode=det_mode, text_classes=text_cls,
                                     reference_image_path=ref_img_path, visual_class=vis_class),
                         daemon=True)
    live_state["thread"] = t
    t.start()
    # Wait briefly to check if stream actually opened
    t.join(timeout=3.0)
    if not live_state["running"] and not t.is_alive():
        error_msg = live_state.get("error", "Failed to open stream. Check the URL and ensure the stream is accessible.")
        return jsonify({"success": False, "error": error_msg}), 400
    return jsonify({"success": True, "status": "started", "session_id": session_id})


@app.route('/live/stop', methods=['POST'])
def live_stop():
    live_state["stop_flag"] = True
    session_id = live_state.get("session_id", "")

    # Wait for thread to finish
    t = live_state.get("thread")
    if t and t.is_alive():
        t.join(timeout=5.0)

    # Clear transient state but keep session_id for review
    with live_state["latest_frame_lock"]:
        live_state["latest_frame"] = None
    live_state["error"] = None

    return jsonify({"success": True, "status": "stopped", "session_id": session_id})


@app.route('/live/feed')
def live_feed():
    """MJPEG streaming endpoint for live annotated video feed."""
    from flask import Response

    def generate():
        # Wait briefly for the stream to start producing frames
        for _ in range(50):  # Up to 5 seconds
            if live_state.get("running") and live_state.get("latest_frame"):
                break
            time.sleep(0.1)

        idle_count = 0
        while idle_count < 30:  # Keep alive ~3s after stream stops
            with live_state["latest_frame_lock"]:
                frame_bytes = live_state.get("latest_frame")
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                idle_count = 0
            else:
                idle_count += 1
            if not live_state.get("running") and not frame_bytes:
                idle_count += 5  # Exit faster once stopped
            time.sleep(0.1)  # ~10 FPS max refresh

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/live/status', methods=['GET'])
def live_status():
    """Return current live stream status."""
    return jsonify({
        "running": live_state.get("running", False),
        "session_id": live_state.get("session_id"),
        "error": live_state.get("error"),
        "event_count": len(live_state.get("events", []))
    })


@app.route('/live/indexed_frames', methods=['GET'])
def live_indexed_frames():
    """Return frames indexed during the current/last live session."""
    sid = live_state.get("session_id")
    if not sid:
        return jsonify({"frames": []})
    manifest = load_manifest()
    frames = [f for f in manifest.get("frames", []) if f.get("source_id") == sid]
    return jsonify({"frames": frames[-50:][::-1], "session_id": sid})


@app.route('/session_summary/<source_id>', methods=['GET'])
def session_summary(source_id):
    """Return a summary for a given source: class distribution, frame/object counts, duration."""
    manifest = load_manifest()
    frames = [f for f in manifest.get("frames", []) if f.get("source_id") == source_id]
    if not frames:
        return jsonify({"error": "No frames found for this source"}), 404

    frame_ids = [f["frame_id"] for f in frames]
    source_type = frames[0].get("source_type", "unknown")
    source_label = frames[0].get("source_label", source_id)
    first_frame_at = frames[0].get("created_at", "")
    last_frame_at = frames[-1].get("created_at", "")

    # Collect captions and tags from manifest frames
    captions = []
    tag_counts = {}
    for f in frames:
        cap = f.get("caption", "")
        if cap:
            captions.append(cap)
        for tag in f.get("tags", []):
            if tag:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1

    # Scroll Qdrant for all objects belonging to these frames
    class_counts = {}
    total_objects = 0
    ocr_texts = []
    try:
        client = get_qdrant_client()
        next_page = None
        while True:
            points, next_page = client.scroll(
                collection_name=OBJECTS_COLLECTION,
                limit=1000,
                with_payload=True,
                offset=next_page,
                scroll_filter=Filter(must=[
                    FieldCondition(key="frame_id", match=MatchAny(any=frame_ids))
                ])
            )
            for p in points:
                payload = p.payload or {}
                label = payload.get("class_label")
                if label:
                    class_counts[label] = class_counts.get(label, 0) + 1
                total_objects += 1
                for ocr_item in payload.get("ocr", []):
                    text = ocr_item.get("text", "").strip()
                    if text:
                        ocr_texts.append(text)
            if not next_page:
                break
    except Exception as e:
        logger.warning(f"session_summary: Qdrant scroll failed: {e}")

    return jsonify({
        "source_id": source_id,
        "source_type": source_type,
        "source_label": source_label,
        "frame_count": len(frames),
        "total_objects": total_objects,
        "class_counts": class_counts,
        "first_frame_at": first_frame_at,
        "last_frame_at": last_frame_at,
        "captions": captions,
        "tag_counts": tag_counts,
        "ocr_texts": ocr_texts,
    })


@app.route('/live/events', methods=['GET'])
def live_events():
    events = load_events()
    max_events = int(CONFIG["live"].get("max_events", 200))
    return jsonify({"events": events[-max_events:]})


# ---------------------------------------------------------------------------
# Visual Search Routes
# ---------------------------------------------------------------------------

@app.route('/visual_search/start', methods=['POST'])
def visual_search_start():
    """Start visual search: upload reference image + video/stream config."""
    if visual_search_state["running"]:
        return jsonify({"success": False, "error": "Visual search is already running"}), 400
    if live_state["running"]:
        return jsonify({"success": False,
                        "error": "Live stream is active. Stop it before starting visual search (both compete for GPU)."}), 400

    # Parse multipart form
    reference_file = request.files.get("reference_image")
    if not reference_file:
        return jsonify({"success": False, "error": "reference_image is required"}), 400

    source_type = request.form.get("source_type", "video")  # "video" or "stream"
    fps = float(request.form.get("fps", 2))
    conf_thres = float(request.form.get("conf_thres", 0.25))
    similarity_threshold = float(request.form.get("similarity_threshold", 0.70))
    fps = max(fps, 0.1)
    conf_thres = _clamp(conf_thres, 0.01, 1.0)
    similarity_threshold = _clamp(similarity_threshold, 0.0, 1.0)

    # Determine source path
    if source_type == "video":
        video_file = request.files.get("video_file")
        if not video_file:
            return jsonify({"success": False, "error": "video_file is required for video source"}), 400
        video_filename = secure_filename(video_file.filename)
        video_path = str(UPLOAD_FOLDER / video_filename)
        video_file.save(video_path)
        source_path = video_path
    else:
        stream_url = request.form.get("stream_url", "0")
        source_path = stream_url

    # Load and embed reference image
    try:
        ref_pil = Image.open(reference_file.stream).convert("RGB")
    except Exception as e:
        return jsonify({"success": False, "error": f"Invalid reference image: {e}"}), 400

    try:
        reference_embedding, embed_model = _embed_reference_image(ref_pil)
    except Exception as e:
        return jsonify({"success": False, "error": f"Failed to embed reference image: {e}"}), 500

    # Save reference preview as data URL for frontend display
    import io, base64
    buf = io.BytesIO()
    ref_pil_thumb = ref_pil.copy()
    ref_pil_thumb.thumbnail((200, 200))
    ref_pil_thumb.save(buf, format="JPEG", quality=80)
    ref_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    ref_preview = f"data:image/jpeg;base64,{ref_b64}"

    # Clean old matches
    for f in VS_MATCHES_DIR.iterdir():
        try:
            f.unlink()
        except Exception:
            pass

    # Reset state
    session_id = f"vs_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    visual_search_state["session_id"] = session_id
    visual_search_state["matches"] = []
    visual_search_state["match_count"] = 0
    visual_search_state["frames_processed"] = 0
    visual_search_state["total_frames"] = None
    visual_search_state["source_type"] = source_type
    visual_search_state["error"] = None
    visual_search_state["latest_frame"] = None
    visual_search_state["reference_preview"] = ref_preview

    t = threading.Thread(
        target=_visual_search_worker,
        args=(reference_embedding, source_path, source_type,
              fps, conf_thres, similarity_threshold, session_id),
        daemon=True
    )
    visual_search_state["thread"] = t
    t.start()

    # Poll for up to 5s waiting for worker to set running=True or report error
    for _ in range(50):
        if visual_search_state["running"]:
            break
        if visual_search_state.get("error"):
            break
        if not t.is_alive():
            break
        time.sleep(0.1)

    if visual_search_state.get("error"):
        return jsonify({"success": False, "error": visual_search_state["error"]}), 400

    # Thread died without running and without processing any frames = real failure
    if not visual_search_state["running"] and not t.is_alive() and visual_search_state["frames_processed"] == 0:
        return jsonify({"success": False, "error": "Worker failed to start. Check server logs."}), 400

    return jsonify({
        "success": True,
        "session_id": session_id,
        "source_type": source_type,
        "embed_model": embed_model,
        "reference_preview": ref_preview,
    })


@app.route('/visual_search/stop', methods=['POST'])
def visual_search_stop():
    """Stop the running visual search."""
    visual_search_state["stop_flag"] = True
    session_id = visual_search_state.get("session_id", "")

    t = visual_search_state.get("thread")
    if t and t.is_alive():
        t.join(timeout=5.0)

    with visual_search_state["latest_frame_lock"]:
        visual_search_state["latest_frame"] = None
    visual_search_state["error"] = None

    return jsonify({"success": True, "status": "stopped", "session_id": session_id})


@app.route('/visual_search/feed')
def visual_search_feed():
    """MJPEG streaming endpoint for visual search annotated feed."""
    from flask import Response

    def generate():
        for _ in range(50):
            if visual_search_state.get("running") and visual_search_state.get("latest_frame"):
                break
            time.sleep(0.1)

        idle_count = 0
        while idle_count < 30:
            with visual_search_state["latest_frame_lock"]:
                frame_bytes = visual_search_state.get("latest_frame")
            if frame_bytes:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                idle_count = 0
            else:
                idle_count += 1
            if not visual_search_state.get("running") and not frame_bytes:
                idle_count += 5
            time.sleep(0.1)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/visual_search/status', methods=['GET'])
def visual_search_status():
    """Return current visual search state."""
    total = visual_search_state.get("total_frames")
    processed = visual_search_state.get("frames_processed", 0)
    progress_pct = None
    if total and total > 0:
        progress_pct = round(min(100.0, 100.0 * processed / total), 1)

    return jsonify({
        "running": visual_search_state["running"],
        "session_id": visual_search_state.get("session_id"),
        "source_type": visual_search_state.get("source_type"),
        "match_count": visual_search_state.get("match_count", 0),
        "frames_processed": processed,
        "total_frames": total,
        "progress_pct": progress_pct,
        "error": visual_search_state.get("error"),
        "reference_preview": visual_search_state.get("reference_preview"),
    })


@app.route('/visual_search/matches', methods=['GET'])
def visual_search_matches():
    """Return paginated match list (newest first)."""
    offset = int(request.args.get("offset", 0))
    limit = int(request.args.get("limit", 50))

    with visual_search_state["matches_lock"]:
        all_matches = list(visual_search_state["matches"])

    # Newest first
    all_matches.reverse()
    page = all_matches[offset:offset + limit]

    return jsonify({
        "total": len(all_matches),
        "offset": offset,
        "limit": limit,
        "matches": page,
    })


@app.route('/vs_matches/<filename>')
def serve_vs_match(filename):
    """Serve match crop images from VS_MATCHES_DIR."""
    return send_from_directory(str(VS_MATCHES_DIR), filename)


@app.route('/cleanup_index', methods=['POST'])
def cleanup_index_endpoint():
    """Clean up all indexed data while preserving models and config."""
    global qdrant_client
    try:
        # Close Qdrant client before cleanup
        if qdrant_client is not None:
            try:
                qdrant_client.close()
            except Exception:
                pass
            qdrant_client = None

        from cleanup_index import cleanup_index
        stats = cleanup_index()

        # Reset in-memory state
        live_state["events"] = []
        live_state["error"] = None
        tracking_states.clear()

        return jsonify({
            "success": True,
            "message": "Index cleanup completed",
            "stats": stats
        })
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


@app.route('/delete_source/<source_id>', methods=['DELETE'])
def delete_source(source_id):
    """Delete all frames and objects for a given source_id."""
    try:
        manifest = load_manifest()
        frames_to_delete = [f for f in manifest.get("frames", []) if f.get("source_id") == source_id]

        if not frames_to_delete:
            return jsonify({"success": False, "error": "No frames found for this source"}), 404

        client = get_qdrant_client()
        deleted_objects = 0
        deleted_frames = 0

        for frame_meta in frames_to_delete:
            fid = frame_meta.get("frame_id", "")
            # Delete objects from Qdrant
            try:
                points, _ = client.scroll(
                    collection_name=OBJECTS_COLLECTION,
                    limit=500,
                    with_payload=False,
                    scroll_filter=Filter(must=[FieldCondition(key="frame_id", match=MatchValue(value=fid))])
                )
                if points:
                    client.delete(collection_name=OBJECTS_COLLECTION,
                                  points_selector=[p.id for p in points])
                    deleted_objects += len(points)
            except Exception:
                pass

            # Delete frame from frames collection
            try:
                client.delete(collection_name=FRAMES_COLLECTION,
                              points_selector=[fid])
                deleted_frames += 1
            except Exception:
                pass

            # Delete files
            _delete_frame_files(frame_meta)

        # Update manifest
        manifest["frames"] = [f for f in manifest["frames"] if f.get("source_id") != source_id]
        _recalculate_manifest_counts(manifest)
        save_manifest(manifest)

        return jsonify({
            "success": True,
            "deleted_frames": len(frames_to_delete),
            "deleted_objects": deleted_objects
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/delete_frame/<frame_id>', methods=['DELETE'])
def delete_frame(frame_id):
    """Delete a single frame and its objects."""
    try:
        manifest = load_manifest()
        frame_meta = None
        for f in manifest.get("frames", []):
            if f.get("frame_id") == frame_id:
                frame_meta = f
                break

        if not frame_meta:
            return jsonify({"success": False, "error": "Frame not found"}), 404

        client = get_qdrant_client()

        # Delete objects from Qdrant
        deleted_objects = 0
        try:
            points, _ = client.scroll(
                collection_name=OBJECTS_COLLECTION,
                limit=500,
                with_payload=False,
                scroll_filter=Filter(must=[FieldCondition(key="frame_id", match=MatchValue(value=frame_id))])
            )
            if points:
                client.delete(collection_name=OBJECTS_COLLECTION,
                              points_selector=[p.id for p in points])
                deleted_objects = len(points)
        except Exception:
            pass

        # Delete frame from frames collection
        try:
            client.delete(collection_name=FRAMES_COLLECTION,
                          points_selector=[frame_id])
        except Exception:
            pass

        # Delete files
        _delete_frame_files(frame_meta)

        # Update manifest
        manifest["frames"] = [f for f in manifest["frames"] if f.get("frame_id") != frame_id]
        _recalculate_manifest_counts(manifest)
        save_manifest(manifest)

        return jsonify({
            "success": True,
            "deleted_objects": deleted_objects
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


def _delete_frame_files(frame_meta):
    """Delete all files associated with a frame."""
    fid = frame_meta.get("frame_id", "")
    # Delete frame files by path from manifest
    for key in ("frame_path", "annotated_frame_path"):
        rel = frame_meta.get(key)
        if rel:
            full = INDEX_ROOT / rel
            if full.exists():
                try:
                    full.unlink()
                except Exception:
                    pass
    # Delete thumbnails
    for d in (INDEX_FRAMES_THUMB, INDEX_ANNOT_THUMB):
        for f in d.glob(f"{fid}_*"):
            try:
                f.unlink()
            except Exception:
                pass
    # Delete crops
    for d in (INDEX_CROPS, INDEX_CROPS_THUMB):
        for f in d.glob(f"{fid}_*"):
            try:
                f.unlink()
            except Exception:
                pass


def _recalculate_manifest_counts(manifest):
    """Recalculate objects_indexed and class_counts from remaining frames."""
    manifest["objects_indexed"] = sum(f.get("object_count", 0) for f in manifest.get("frames", []))
    # Class counts can't be precisely reconstructed without DB, so reset
    manifest["class_counts"] = {}


@app.route('/tracks/<path:video_path>')
def get_video_tracks(video_path):
    """Get all tracks for a video. Uses in-memory state if available, else Qdrant."""
    # Flask <path:> strips leading '/', try both forms
    candidates = [video_path, "/" + video_path]
    for candidate in candidates:
        if candidate in tracking_states:
            tracks = tracking_states[candidate].get_all_tracks()
            return jsonify({"success": True, "tracks": tracks})

    # Fall back to Qdrant — reconstruct tracks from persisted track_id fields
    try:
        tracks = _reconstruct_tracks_from_qdrant(candidates)
        if tracks:
            return jsonify({"success": True, "tracks": tracks})
    except Exception as e:
        logger.warning("Failed to reconstruct tracks from Qdrant: %s", e)

    return jsonify({"success": False, "error": "No tracking data for this video"}), 404


@app.route('/track_history/<track_id>')
def get_track_history(track_id):
    """Get position history for a specific track."""
    # Check in-memory state first
    for video_path, state in tracking_states.items():
        history = state.get_history(track_id)
        if history:
            return jsonify({
                "success": True,
                "track_id": track_id,
                "video_path": video_path,
                "history": history
            })

    # Fall back to Qdrant
    try:
        client = get_qdrant_client()
        from qdrant_client.models import FieldCondition, MatchValue, Filter
        points, _ = client.scroll(
            collection_name=OBJECTS_COLLECTION,
            limit=500,
            with_payload=True,
            with_vectors=False,
            scroll_filter=Filter(must=[
                FieldCondition(key="track_id", match=MatchValue(value=track_id))
            ])
        )
        if points:
            history = []
            video_path = None
            for p in sorted(points, key=lambda x: x.payload.get("frame_index", 0)):
                pl = p.payload
                video_path = video_path or pl.get("source_video", "")
                history.append({
                    "frame_idx": pl.get("frame_index", 0),
                    "bbox": pl.get("bbox", [0, 0, 0, 0]),
                    "confidence": pl.get("confidence", 0)
                })
            return jsonify({
                "success": True,
                "track_id": track_id,
                "video_path": video_path,
                "history": history
            })
    except Exception as e:
        logger.warning("Failed to load track history from Qdrant: %s", e)

    return jsonify({"success": False, "error": "Track not found"}), 404


@app.route('/tracking_sources')
def tracking_sources():
    """Return all sources that have active tracking data. Uses in-memory + Qdrant."""
    sources = []
    seen_keys = set()

    # In-memory sources (live/currently indexing)
    for key, state in tracking_states.items():
        tracks = state.get_all_tracks()
        sources.append({
            "key": key,
            "label": Path(key).name if not key.startswith("live://") else key,
            "track_count": len(tracks)
        })
        seen_keys.add(key)

    # Qdrant persisted sources
    try:
        qdrant_sources = _get_tracked_sources_from_qdrant()
        for src_key, track_count in qdrant_sources.items():
            if src_key not in seen_keys:
                sources.append({
                    "key": src_key,
                    "label": Path(src_key).name if not src_key.startswith("live://") else src_key,
                    "track_count": track_count
                })
    except Exception as e:
        logger.warning("Failed to load tracking sources from Qdrant: %s", e)

    return jsonify({"sources": sources})


def _get_tracked_sources_from_qdrant():
    """Query Qdrant for all sources that have objects with non-empty track_id."""
    client = get_qdrant_client()
    from qdrant_client.models import FieldCondition, MatchValue, Filter, MatchExcept
    source_tracks = {}  # {source_video: set of track_ids}
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=OBJECTS_COLLECTION,
            limit=200,
            offset=offset,
            with_payload=["source_video", "track_id"],
            with_vectors=False,
            scroll_filter=Filter(must_not=[
                FieldCondition(key="track_id", match=MatchValue(value=""))
            ])
        )
        for p in points:
            src = p.payload.get("source_video", "")
            tid = p.payload.get("track_id", "")
            if src and tid:
                source_tracks.setdefault(src, set()).add(tid)
        if offset is None:
            break

    return {k: len(v) for k, v in source_tracks.items()}


def _reconstruct_tracks_from_qdrant(video_path_candidates):
    """Reconstruct track info from Qdrant objects for a specific video source."""
    client = get_qdrant_client()
    from qdrant_client.models import FieldCondition, MatchValue, Filter, MatchAny

    # Try each candidate path
    for vpath in video_path_candidates:
        points, _ = client.scroll(
            collection_name=OBJECTS_COLLECTION,
            limit=1000,
            with_payload=["track_id", "class_label", "frame_index", "confidence", "source_video"],
            with_vectors=False,
            scroll_filter=Filter(must=[
                FieldCondition(key="source_video", match=MatchValue(value=vpath)),
            ], must_not=[
                FieldCondition(key="track_id", match=MatchValue(value=""))
            ])
        )
        if not points:
            continue

        # Group by track_id
        tracks = {}
        for p in points:
            tid = p.payload.get("track_id", "")
            if not tid:
                continue
            fidx = p.payload.get("frame_index", 0)
            cls = p.payload.get("class_label", "unknown")
            if tid not in tracks:
                tracks[tid] = {
                    "id": tid,
                    "class": cls,
                    "first_seen": fidx,
                    "last_seen": fidx,
                    "length": 0
                }
            t = tracks[tid]
            t["first_seen"] = min(t["first_seen"], fidx)
            t["last_seen"] = max(t["last_seen"], fidx)
            t["length"] += 1

        if tracks:
            return tracks

    return None


@app.route('/search_by_plate', methods=['POST'])
def search_by_plate():
    """Search for vehicles by license plate number."""
    data = request.get_json()
    plate_number = data.get('plate_number', '').upper().replace(" ", "")
    min_confidence = float(data.get('min_confidence', 0.5))

    if not plate_number:
        return jsonify({"success": False, "error": "Plate number required"}), 400

    try:
        client = get_qdrant_client()
        # Scroll through all objects to find matching plates
        results = []
        offset = None

        while True:
            response = client.scroll(
                collection_name=OBJECTS_COLLECTION,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            points, offset = response

            for point in points:
                plates = point.payload.get("license_plates", [])
                for plate in plates:
                    if plate.get("text", "").upper() == plate_number:
                        if plate.get("ocr_confidence", 0) >= min_confidence:
                            results.append({
                                "id": point.id,
                                "payload": point.payload,
                                "plate": plate
                            })

            if offset is None:
                break

        return jsonify({
            "success": True,
            "results": results,
            "count": len(results)
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/rules/validate', methods=['POST'])
def validate_rule():
    """Validate rule configuration."""
    data = request.get_json()
    from rules_engine import RuleEngine
    rule_engine = RuleEngine()
    validation = rule_engine.validate_rule(data)
    return jsonify(validation)


@app.route('/search_advanced', methods=['POST'])
def search_advanced():
    """
    Advanced search against frames collection.

    Body:
        query_text: Text query (optional)
        query_image: Image path (optional)
        filters: Dict with filter parameters
    """
    data = request.get_json()
    query_text = data.get('query_text')
    query_image = data.get('query_image')
    limit = int(data.get('limit', 100))

    try:
        client = get_qdrant_client()

        # Build query vector
        pil_image = None
        if query_image:
            image_path = Path(UPLOAD_FOLDER) / query_image
            if not image_path.exists():
                return jsonify({"success": False, "error": "Image not found"}), 404
            pil_image = Image.open(image_path).convert("RGB")

        query_vector = _encode_query_vector(text=query_text, pil_image=pil_image)
        if query_vector is None:
            return jsonify({"success": False, "error": "Query required"}), 400

        # Search frames collection
        response = client.query_points(
            collection_name=FRAMES_COLLECTION,
            query=query_vector.tolist(),
            limit=limit,
            with_payload=True
        )

        formatted_results = [_format_frame_result(r) for r in response.points]

        return jsonify({
            "success": True,
            "results": formatted_results,
            "count": len(formatted_results)
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/index_assets/<path:filename>')
def serve_index_assets(filename):
    """Serve indexed frames and crops."""
    return send_from_directory(INDEX_ROOT, filename)


@app.route('/output/<path:filename>')
def serve_output(filename):
    """Serve result images."""
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    """Serve uploaded images."""
    return send_from_directory(UPLOAD_FOLDER, filename)


# ---------------------------------------------------------------------------
# Benchmark Extension (separate Blueprint — does not affect main app)
# ---------------------------------------------------------------------------
try:
    from benchmark import benchmark_bp, init_benchmark
    from benchmark import (
        DETECTION_MODEL_REGISTRY, DEFAULT_DETECTION_CLASSES,
        _load_det_model, _unload_det_model, _run_detection,
    )
    app.register_blueprint(benchmark_bp)
    init_benchmark(detect_objects_from_frame, get_class_name, _gpu_lock)
    logger.info("Benchmark extension registered at /benchmark")
    _benchmark_available = True
except ImportError:
    logger.info("Benchmark extension not found, skipping")
    _benchmark_available = False


# ---------------------------------------------------------------------------
# ReID Experiment Extension (separate Blueprint — does not affect main app)
# ---------------------------------------------------------------------------
try:
    from reid_experiment import reid_bp, init_reid
    app.register_blueprint(reid_bp)
    init_reid(detect_objects_from_frame, get_class_name, _gpu_lock)
    logger.info("ReID experiment extension registered at /reid")
except ImportError:
    logger.info("ReID experiment extension not found, skipping")


if __name__ == '__main__':
    # Clean up stale "running" jobs from previous server runs
    _startup_jobs = load_jobs()
    _stale_count = 0
    for jid, jdata in _startup_jobs.items():
        if jdata.get("status") == "running":
            jdata["status"] = "failed"
            jdata["error"] = "Server restarted while job was running"
            _stale_count += 1
    if _stale_count:
        save_jobs(_startup_jobs)
        print(f"Cleaned up {_stale_count} stale running job(s)")

    print("=" * 60)
    print("YOLOE Web Dashboard")
    print("=" * 60)
    print(f"\nOutput folder: {OUTPUT_FOLDER}")
    print(f"GPU Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("\nStarting server...")
    print("Open in browser: http://localhost:5000")
    print("Or from remote: http://<server-ip>:5000")
    print("\nPress Ctrl+C to stop")
    print("=" * 60)

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
