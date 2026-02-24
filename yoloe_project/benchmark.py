"""
Benchmark Extension for Embedding Model POC
============================================
A standalone Flask Blueprint for evaluating crop-level embedding models.

Plugs into web_app.py with:
    from benchmark import benchmark_bp, init_benchmark
    app.register_blueprint(benchmark_bp)
    init_benchmark(detect_fn, class_name_fn, gpu_lock)
"""

import os
import uuid
import time
import json
import gc
import threading
import numpy as np
import torch
import cv2
from pathlib import Path
from PIL import Image
from flask import Blueprint, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, Range

# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------
benchmark_bp = Blueprint('benchmark', __name__, template_folder='templates')

BASE_DIR = Path(__file__).parent.absolute()
BENCH_DIR = BASE_DIR / 'benchmark_data'
BENCH_CROPS = BENCH_DIR / 'crops'
BENCH_CROPS_THUMB = BENCH_DIR / 'crops_thumb'
BENCH_UPLOADS = BENCH_DIR / 'uploads'
BENCH_ANNOTATED = BENCH_DIR / 'annotated'
BENCH_DB_DIR = BENCH_DIR / 'vector_db'
BENCH_LABELS_PATH = BENCH_DIR / 'labels.json'

for _d in [BENCH_DIR, BENCH_CROPS, BENCH_CROPS_THUMB, BENCH_UPLOADS, BENCH_ANNOTATED, BENCH_DB_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

MIN_CROP_SIZE = 32  # Minimum crop width/height in pixels; smaller crops produce poor embeddings


def _pad_to_square(pil_img):
    """Center-pad a PIL image to square with black borders. Preserves aspect ratio."""
    w, h = pil_img.size
    if w == h:
        return pil_img
    side = max(w, h)
    padded = Image.new("RGB", (side, side), (0, 0, 0))
    padded.paste(pil_img, ((side - w) // 2, (side - h) // 2))
    return padded

# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "dinov2_small": {
        "name": "DINOv2-small",
        "model_id": "facebook/dinov2-small",
        "dim": 384,
        "type": "dinov2",
        "collection": "bench_dinov2_small",
    },
    "dinov2_base": {
        "name": "DINOv2-base",
        "model_id": "facebook/dinov2-base",
        "dim": 768,
        "type": "dinov2",
        "collection": "bench_dinov2_base",
    },
    "dinov2_large": {
        "name": "DINOv2-large",
        "model_id": "facebook/dinov2-large",
        "dim": 1024,
        "type": "dinov2",
        "collection": "bench_dinov2_large",
    },
    "clip_b32": {
        "name": "CLIP ViT-B/32",
        "model_id": "openai/clip-vit-base-patch32",
        "dim": 512,
        "type": "clip_like",
        "collection": "bench_clip_b32",
    },
    "siglip_base": {
        "name": "SigLIP-base",
        "model_id": "google/siglip-base-patch16-224",
        "dim": 768,
        "type": "clip_like",
        "collection": "bench_siglip_base",
    },
    "openclip_b32": {
        "name": "OpenCLIP ViT-B/32",
        "model_id": "ViT-B-32",
        "pretrained": "laion2b_s34b_b79k",
        "dim": 512,
        "type": "openclip",
        "collection": "bench_openclip_b32",
    },
    "qwen3_vl_embed": {
        "name": "Qwen3-VL-Embedding-2B",
        "model_id": "Qwen/Qwen3-VL-Embedding-2B",
        "dim": 2048,
        "type": "qwen3_vl",
        "collection": "bench_qwen3_vl_embed",
    },
    "yoloe_embed": {
        "name": "YOLOE Backbone",
        "model_id": "yoloe-11s-seg-pf.pt",
        "dim": 512,
        "type": "yoloe",
        "collection": "bench_yoloe_embed",
    },
}

# ---------------------------------------------------------------------------
# Detection Model Registry
# ---------------------------------------------------------------------------
DETECTION_MODEL_REGISTRY = {
    "yoloe_pf": {
        "name": "YOLOE Prompt-Free",
        "type": "yoloe",
        "weights": "yoloe-11s-seg-pf.pt",
        "needs_text_prompt": False,
        "vram_gb_approx": 0.5,
        "description": "4,585 built-in classes, no text prompt needed",
    },
    "yolo_world": {
        "name": "YOLO-World v2 (L)",
        "type": "yolo_world",
        "weights": "yolov8l-worldv2.pt",
        "needs_text_prompt": True,
        "vram_gb_approx": 0.5,
        "description": "Open-vocab YOLO, text-prompted, auto-downloads",
    },
    "grounding_dino": {
        "name": "Grounding DINO (SwinT)",
        "type": "grounding_dino",
        "config": "GroundingDINO_SwinT_OGC",
        "checkpoint": "groundingdino_swint_ogc.pth",
        "needs_text_prompt": True,
        "vram_gb_approx": 1.0,
        "description": "Text-grounded detection, strong zero-shot",
    },
    "owlv2": {
        "name": "OWLv2 (base)",
        "type": "owlv2",
        "model_id": "google/owlv2-base-patch16-ensemble",
        "needs_text_prompt": True,
        "vram_gb_approx": 0.9,
        "description": "Google open-vocab detection via transformers",
    },
    "florence2": {
        "name": "Florence-2 (base)",
        "type": "florence2",
        "model_id": "microsoft/Florence-2-base",
        "needs_text_prompt": False,
        "vram_gb_approx": 1.5,
        "description": "Incompatible with transformers 5.x (requires 4.x)",
        "disabled": True,
    },
}

DEFAULT_DETECTION_CLASSES = [
    "person", "car", "truck", "bus", "motorcycle", "bicycle",
    "dog", "cat", "bird", "horse", "cow", "sheep",
    "chair", "table", "couch", "bed", "tv", "laptop",
    "bottle", "cup", "knife", "fork", "spoon",
    "backpack", "umbrella", "handbag", "suitcase",
    "traffic light", "stop sign", "fire hydrant",
    "book", "clock", "vase", "plant", "phone",
]

# ---------------------------------------------------------------------------
# Globals
# ---------------------------------------------------------------------------
_loaded_models = {}
_loaded_det_models = {}
_bench_qdrant = None
_detect_fn = None
_class_name_fn = None
_gpu_lock = threading.Lock()  # fallback; replaced by init_benchmark()

import logging
logger = logging.getLogger("benchmark")


def init_benchmark(detect_fn, class_name_fn, gpu_lock):
    """Initialize benchmark with references from the main app."""
    global _detect_fn, _class_name_fn, _gpu_lock
    _detect_fn = detect_fn
    _class_name_fn = class_name_fn
    _gpu_lock = gpu_lock
    logger.info("Benchmark extension initialized")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _get_qdrant():
    global _bench_qdrant
    if _bench_qdrant is None:
        _bench_qdrant = QdrantClient(path=str(BENCH_DB_DIR))
    return _bench_qdrant


def _load_labels():
    if BENCH_LABELS_PATH.exists():
        try:
            with open(BENCH_LABELS_PATH, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return {}


def _save_labels(labels):
    with open(BENCH_LABELS_PATH, 'w') as f:
        json.dump(labels, f, indent=2)


def _save_thumb(pil_image, out_path, max_size=200):
    img = pil_image.copy()
    img.thumbnail((max_size, max_size))
    img.save(str(out_path), format="JPEG", quality=80)


# ---------------------------------------------------------------------------
# Detection Model Loading & Inference
# ---------------------------------------------------------------------------
def _load_det_model(det_key):
    """Load a detection model by key. Returns loaded model dict."""
    if det_key in _loaded_det_models:
        return _loaded_det_models[det_key]

    info = DETECTION_MODEL_REGISTRY[det_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if info["type"] == "yoloe":
        from ultralytics import YOLOE
        weights = str(BASE_DIR / info["weights"])
        model = YOLOE(weights)
        _loaded_det_models[det_key] = {"model": model, "device": device, "type": "yoloe"}

    elif info["type"] == "yolo_world":
        from ultralytics import YOLOWorld
        model = YOLOWorld(info["weights"])  # auto-downloads if missing
        _loaded_det_models[det_key] = {"model": model, "device": device, "type": "yolo_world"}

    elif info["type"] == "grounding_dino":
        # Monkey-patch for transformers 5.x compat
        from transformers import BertModel
        # 1) get_head_mask was removed from BertModel in transformers 5.x
        if not hasattr(BertModel, 'get_head_mask'):
            def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
                if head_mask is not None:
                    head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
                    head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
                    if is_attention_chunked:
                        head_mask = head_mask.unsqueeze(-1)
                else:
                    head_mask = [None] * num_hidden_layers
                return head_mask
            BertModel.get_head_mask = _get_head_mask

        # 2) bertwarper.py passes device as 3rd arg to get_extended_attention_mask,
        #    but transformers 5.x changed that parameter from device to dtype.
        #    Patch BertModel.get_extended_attention_mask before GroundingDINO creates its wrapper.
        _orig_get_ext = BertModel.get_extended_attention_mask
        def _patched_get_ext(self, attention_mask, input_shape, dtype_or_device=None):
            if dtype_or_device is not None and not isinstance(dtype_or_device, torch.dtype):
                dtype_or_device = None  # was a device; let parent use self.dtype
            return _orig_get_ext(self, attention_mask, input_shape, dtype_or_device)
        BertModel.get_extended_attention_mask = _patched_get_ext

        from groundingdino.util.inference import load_model as gdino_load, predict as gdino_predict
        import groundingdino
        pkg_dir = Path(groundingdino.__file__).parent
        config_path = str(pkg_dir / "config" / f"{info['config']}.py")
        # Download checkpoint from HuggingFace if not local
        ckpt_path = str(BASE_DIR / info["checkpoint"])
        if not Path(ckpt_path).exists():
            from huggingface_hub import hf_hub_download
            ckpt_path = hf_hub_download(
                repo_id="ShilongLiu/GroundingDINO",
                filename=info["checkpoint"],
            )
        model = gdino_load(config_path, ckpt_path, device="cpu")
        model = model.to(device)
        _loaded_det_models[det_key] = {
            "model": model, "predict_fn": gdino_predict,
            "device": device, "type": "grounding_dino",
        }

    elif info["type"] == "owlv2":
        from transformers import Owlv2Processor, Owlv2ForObjectDetection
        processor = Owlv2Processor.from_pretrained(info["model_id"])
        model = Owlv2ForObjectDetection.from_pretrained(
            info["model_id"], torch_dtype=dtype
        ).to(device)
        model.eval()
        _loaded_det_models[det_key] = {
            "model": model, "processor": processor,
            "device": device, "type": "owlv2",
        }

    elif info["type"] == "florence2":
        from transformers import AutoProcessor, AutoModelForCausalLM
        # trust_remote_code=False forces built-in processor (hub-cached one is
        # broken on transformers 5.x: TokenizersBackend missing additional_special_tokens)
        processor = AutoProcessor.from_pretrained(info["model_id"], trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            info["model_id"], torch_dtype=dtype, trust_remote_code=False
        ).to(device)
        model.eval()
        _loaded_det_models[det_key] = {
            "model": model, "processor": processor,
            "device": device, "type": "florence2",
        }

    logger.info("Loaded detection model %s on %s", info["name"], device)
    return _loaded_det_models[det_key]


def _unload_det_model(det_key):
    """Unload a detection model, free VRAM."""
    if det_key in _loaded_det_models:
        del _loaded_det_models[det_key]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("Unloaded detection model %s", det_key)


def _run_detection(det_key, image_path, conf_thres=0.25, text_classes=None):
    """Run detection with any model, return normalized results.

    Returns:
        detections: list of {"class_name": str, "confidence": float, "bbox": [x1,y1,x2,y2]}
        meta: {"model_name", "inference_time_ms", "vram_peak_gb", "num_detections"}
    """
    info = DETECTION_MODEL_REGISTRY[det_key]

    # Default text classes for models that need them
    if info["needs_text_prompt"] and not text_classes:
        text_classes = DEFAULT_DETECTION_CLASSES

    loaded = _load_det_model(det_key)
    img = cv2.imread(image_path)
    if img is None:
        return [], {"error": "Could not read image"}
    h, w = img.shape[:2]

    start = time.time()
    detections = []

    if info["type"] == "yoloe":
        with _gpu_lock:
            results = loaded["model"].predict(
                source=image_path, save=False, verbose=False, conf=conf_thres
            )
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < conf_thres:
                continue
            names = results[0].names
            if isinstance(names, dict):
                cname = names.get(class_id, f"class_{class_id}")
            elif isinstance(names, list) and class_id < len(names):
                cname = names[class_id]
            else:
                cname = f"class_{class_id}"
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            detections.append({"class_name": cname, "confidence": round(conf, 3), "bbox": bbox})

    elif info["type"] == "yolo_world":
        model = loaded["model"]
        model.set_classes(text_classes)
        with _gpu_lock:
            results = model.predict(
                source=image_path, save=False, verbose=False, conf=conf_thres
            )
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            if conf < conf_thres:
                continue
            names = results[0].names
            if isinstance(names, dict):
                cname = names.get(class_id, f"class_{class_id}")
            elif isinstance(names, list) and class_id < len(names):
                cname = names[class_id]
            else:
                cname = f"class_{class_id}"
            bbox = [int(b) for b in box.xyxy[0].tolist()]
            detections.append({"class_name": cname, "confidence": round(conf, 3), "bbox": bbox})

    elif info["type"] == "grounding_dino":
        from groundingdino.util.inference import load_image as gdino_load_image
        from torchvision.ops import box_convert
        caption = ". ".join(text_classes) + "."
        _, image_tensor = gdino_load_image(image_path)
        with _gpu_lock:
            boxes, logits, phrases = loaded["predict_fn"](
                model=loaded["model"],
                image=image_tensor,
                caption=caption,
                box_threshold=conf_thres,
                text_threshold=conf_thres,
                device=loaded["device"],
            )
        if len(boxes) > 0:
            boxes_px = boxes * torch.tensor([w, h, w, h])
            xyxy = box_convert(boxes_px, in_fmt="cxcywh", out_fmt="xyxy").numpy()
            for i in range(len(xyxy)):
                conf = float(logits[i])
                bbox = [int(max(0, b)) for b in xyxy[i]]
                bbox[2] = min(w, bbox[2])
                bbox[3] = min(h, bbox[3])
                cname = phrases[i] if i < len(phrases) else "unknown"
                detections.append({"class_name": cname, "confidence": round(conf, 3), "bbox": bbox})

    elif info["type"] == "owlv2":
        pil_img = Image.open(image_path).convert("RGB")
        texts = [text_classes]  # OWLv2 expects list of list
        processor = loaded["processor"]
        inputs = processor(text=texts, images=pil_img, return_tensors="pt").to(loaded["device"])
        with _gpu_lock:
            with torch.no_grad():
                outputs = loaded["model"](**inputs)
        target_sizes = torch.tensor([pil_img.size[::-1]]).to(loaded["device"])
        # transformers 5.x moved post_process to image_processor
        post_proc = getattr(processor, 'post_process_object_detection', None) \
            or processor.image_processor.post_process_object_detection
        results = post_proc(
            outputs=outputs, target_sizes=target_sizes, threshold=conf_thres
        )[0]
        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            conf = float(score)
            bbox = [int(b) for b in box.tolist()]
            label_idx = int(label_id)
            cname = text_classes[label_idx] if label_idx < len(text_classes) else f"class_{label_idx}"
            detections.append({"class_name": cname, "confidence": round(conf, 3), "bbox": bbox})

    elif info["type"] == "florence2":
        pil_img = Image.open(image_path).convert("RGB")
        processor = loaded["processor"]
        model = loaded["model"]
        task = "<OD>"
        inputs = processor(text=task, images=pil_img, return_tensors="pt").to(loaded["device"])
        with _gpu_lock:
            with torch.no_grad():
                generated = model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=1024,
                    num_beams=3,
                )
        decoded = processor.batch_decode(generated, skip_special_tokens=False)[0]
        result = processor.post_process_generation(
            decoded, task=task, image_size=(pil_img.width, pil_img.height)
        )
        od_result = result.get(task, {})
        bboxes = od_result.get("bboxes", [])
        od_labels = od_result.get("labels", [])
        for bbox, lbl in zip(bboxes, od_labels):
            bbox_int = [int(b) for b in bbox]
            detections.append({"class_name": lbl, "confidence": 1.0, "bbox": bbox_int})

    inference_ms = round((time.time() - start) * 1000, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0

    meta = {
        "model_name": info["name"],
        "model_key": det_key,
        "inference_time_ms": inference_ms,
        "vram_peak_gb": peak_vram,
        "num_detections": len(detections),
        "needs_text_prompt": info["needs_text_prompt"],
    }
    return detections, meta


# ---------------------------------------------------------------------------
# Embedding Model Loading & Encoding
# ---------------------------------------------------------------------------
def _load_model(model_key):
    if model_key in _loaded_models:
        return _loaded_models[model_key]

    info = MODEL_REGISTRY[model_key]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if info["type"] == "dinov2":
        from transformers import AutoModel, AutoImageProcessor
        processor = AutoImageProcessor.from_pretrained(info["model_id"])
        model = AutoModel.from_pretrained(info["model_id"], torch_dtype=dtype).to(device)
        model.eval()
        _loaded_models[model_key] = {
            "model": model, "processor": processor,
            "device": device, "type": "dinov2"
        }

    elif info["type"] == "clip_like":
        from transformers import AutoModel, AutoProcessor
        processor = AutoProcessor.from_pretrained(info["model_id"])
        model = AutoModel.from_pretrained(info["model_id"], torch_dtype=dtype).to(device)
        model.eval()
        _loaded_models[model_key] = {
            "model": model, "processor": processor,
            "device": device, "type": "clip_like"
        }

    elif info["type"] == "openclip":
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms(
            info["model_id"], pretrained=info.get("pretrained", "")
        )
        model = model.to(device)
        if dtype == torch.float16:
            model = model.half()
        model.eval()
        _loaded_models[model_key] = {
            "model": model, "preprocess": preprocess,
            "device": device, "type": "openclip"
        }

    elif info["type"] == "qwen3_vl":
        from transformers import AutoModel, AutoProcessor
        processor = AutoProcessor.from_pretrained(info["model_id"], trust_remote_code=True)
        processor.tokenizer.padding_side = 'right'
        model = AutoModel.from_pretrained(
            info["model_id"], torch_dtype=dtype, trust_remote_code=True
        ).to(device)
        model.eval()
        _loaded_models[model_key] = {
            "model": model, "processor": processor,
            "device": device, "type": "qwen3_vl"
        }

    elif info["type"] == "yoloe":
        from ultralytics import YOLO
        weights = str(BASE_DIR / info["model_id"])
        model = YOLO(weights)
        _loaded_models[model_key] = {
            "model": model, "device": device, "type": "yoloe"
        }

    logger.info("Loaded %s on %s", info["name"], device)
    return _loaded_models[model_key]


def _unload_model(model_key):
    if model_key in _loaded_models:
        del _loaded_models[model_key]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.info("Unloaded %s", model_key)


def _encode_sub_batch(loaded, pil_images):
    """Encode a sub-batch of images. Returns list of numpy float32 vectors."""
    device = loaded["device"]
    mtype = loaded["type"]

    # Pad all crops to square to preserve aspect ratio before model resize
    pil_images = [_pad_to_square(img) for img in pil_images]

    if mtype == "dinov2":
        inputs = loaded["processor"](images=pil_images, return_tensors="pt").to(device)
        with _gpu_lock:
            with torch.no_grad():
                outputs = loaded["model"](**inputs)
        cls = outputs.last_hidden_state[:, 0]
        cls = torch.nn.functional.normalize(cls, p=2, dim=-1)
        arr = cls.detach().cpu().float().numpy().astype(np.float32)
        return [arr[i] for i in range(len(pil_images))]

    elif mtype == "clip_like":
        inputs = loaded["processor"](images=pil_images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device)
        with _gpu_lock:
            with torch.no_grad():
                features = loaded["model"].get_image_features(pixel_values=pixel_values)
        features = torch.nn.functional.normalize(features, p=2, dim=-1)
        arr = features.detach().cpu().float().numpy().astype(np.float32)
        return [arr[i] for i in range(len(pil_images))]

    elif mtype == "openclip":
        batch = torch.stack([loaded["preprocess"](img) for img in pil_images]).to(device)
        if next(loaded["model"].parameters()).dtype == torch.float16:
            batch = batch.half()
        with _gpu_lock:
            with torch.no_grad():
                features = loaded["model"].encode_image(batch)
        features = torch.nn.functional.normalize(features, p=2, dim=-1)
        arr = features.detach().cpu().float().numpy().astype(np.float32)
        return [arr[i] for i in range(len(pil_images))]

    elif mtype == "yoloe":
        model = loaded["model"]
        with _gpu_lock:
            raw = model.embed(pil_images)
        vecs = []
        for t in raw:
            v = t.detach().cpu().float()
            v = torch.nn.functional.normalize(v.unsqueeze(0), p=2, dim=-1)[0]
            vecs.append(v.numpy().astype(np.float32))
        return vecs

    elif mtype == "qwen3_vl":
        # Qwen3-VL-Embedding: encode one image at a time (needs process_vision_info per image)
        from qwen_vl_utils import process_vision_info
        processor = loaded["processor"]
        model = loaded["model"]
        results = []
        system_msg = "Represent the user's input."
        for img in pil_images:
            # Resize for efficiency
            resized = img.copy()
            resized.thumbnail((480, 480))
            messages = [
                {"role": "system", "content": [{"type": "text", "text": system_msg}]},
                {"role": "user", "content": [{"type": "image", "image": resized}]},
            ]
            text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, _ = process_vision_info(messages)
            inputs = processor(text=[text_input], images=images, padding=True, return_tensors="pt").to(device)
            with _gpu_lock:
                with torch.no_grad():
                    outputs = model(**inputs)
                    hidden = outputs.last_hidden_state
                    attn = inputs["attention_mask"]
                    # Pooling: extract at last non-padding token (official Qwen3 pooling)
                    flipped = attn.flip(dims=[1])
                    last_pos = flipped.argmax(dim=1)
                    col = attn.shape[1] - last_pos - 1
                    row = torch.arange(hidden.shape[0], device=hidden.device)
                    embedding = hidden[row, col]
            embedding = torch.nn.functional.normalize(embedding, p=2, dim=-1)
            vec = embedding[0].detach().cpu().float().numpy().astype(np.float32)
            results.append(vec)
            del inputs, outputs, hidden
        if device == "cuda":
            torch.cuda.empty_cache()
        return results

    return []


def _encode_batch(model_key, pil_images, sub_batch_size=32):
    """Encode a list of PIL images with sub-batching."""
    if not pil_images:
        return []
    loaded = _load_model(model_key)
    all_vectors = []
    for i in range(0, len(pil_images), sub_batch_size):
        sub = pil_images[i:i + sub_batch_size]
        vectors = _encode_sub_batch(loaded, sub)
        all_vectors.extend(vectors)
    return all_vectors


def _encode_single(model_key, pil_image):
    """Encode a single PIL image."""
    results = _encode_batch(model_key, [pil_image])
    return results[0] if results else None


# ---------------------------------------------------------------------------
# Routes — Page & Assets
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark')
def benchmark_page():
    return render_template('benchmark.html')


@benchmark_bp.route('/benchmark/assets/<path:filename>')
def benchmark_assets(filename):
    return send_from_directory(str(BENCH_DIR), filename)


# ---------------------------------------------------------------------------
# Routes — Models
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/models', methods=['GET'])
def list_models():
    models = []
    for key, info in MODEL_REGISTRY.items():
        models.append({
            "key": key,
            "name": info["name"],
            "dim": info["dim"],
            "type": info["type"],
            "loaded": key in _loaded_models,
        })
    return jsonify({"models": models})


# ---------------------------------------------------------------------------
# Routes — Detection Models
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/detection_models', methods=['GET'])
def list_detection_models():
    models = []
    for key, info in DETECTION_MODEL_REGISTRY.items():
        models.append({
            "key": key,
            "name": info["name"],
            "type": info["type"],
            "needs_text_prompt": info["needs_text_prompt"],
            "vram_gb_approx": info["vram_gb_approx"],
            "description": info["description"],
            "loaded": key in _loaded_det_models,
            "disabled": info.get("disabled", False),
        })
    return jsonify({"models": models})


# ---------------------------------------------------------------------------
# Routes — Detect
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/detect', methods=['POST'])
def detect_crops():
    if 'images' not in request.files:
        return jsonify({"error": "No images uploaded"}), 400

    files = request.files.getlist('images')
    if not files or not any(f.filename for f in files):
        return jsonify({"error": "No files selected"}), 400

    det_model = request.form.get('det_model', 'yoloe_pf')
    text_classes_raw = request.form.get('text_classes', '').strip()
    conf_thres = float(request.form.get('conf_thres', 0.25))

    if det_model not in DETECTION_MODEL_REGISTRY:
        return jsonify({"error": f"Unknown detection model: {det_model}"}), 400

    # Parse text classes
    text_classes = None
    if text_classes_raw:
        text_classes = [c.strip() for c in text_classes_raw.split(',') if c.strip()]

    labels = _load_labels()
    new_crops = []
    all_det_meta = []

    for f in files:
        if not f.filename:
            continue
        fname = secure_filename(f"{str(uuid.uuid4())[:8]}_{f.filename}")
        upload_path = str(BENCH_UPLOADS / fname)
        f.save(upload_path)

        try:
            detections, det_meta = _run_detection(
                det_model, upload_path, conf_thres=conf_thres, text_classes=text_classes
            )
            all_det_meta.append(det_meta)
        except Exception as e:
            logger.warning("Detection failed for %s with %s: %s", f.filename, det_model, e)
            continue

        img = cv2.imread(upload_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        # Draw annotated frame with all detections
        annotated = img.copy()
        for det in detections:
            bx = det["bbox"]
            cv2.rectangle(annotated, (bx[0], bx[1]), (bx[2], bx[3]), (0, 255, 0), 2)
            lbl_text = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.putText(annotated, lbl_text, (bx[0], max(bx[1] - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        ann_filename = f"{det_model}_{fname}"
        cv2.imwrite(str(BENCH_ANNOTATED / ann_filename), annotated)
        # Save smaller thumbnail of annotated frame
        pil_ann = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        ann_thumb_name = f"thumb_{ann_filename}"
        ann_thumb = pil_ann.copy()
        ann_thumb.thumbnail((400, 400))
        ann_thumb.save(str(BENCH_ANNOTATED / ann_thumb_name), format="JPEG", quality=85)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            crop_h, crop_w = crop.shape[:2]
            if crop_w < MIN_CROP_SIZE or crop_h < MIN_CROP_SIZE:
                continue

            crop_id = str(uuid.uuid4())
            crop_filename = f"{crop_id}.jpg"
            cv2.imwrite(str(BENCH_CROPS / crop_filename), crop)
            pil_crop = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            _save_thumb(pil_crop, BENCH_CROPS_THUMB / crop_filename)

            class_name = det["class_name"]
            confidence = det["confidence"]

            labels[crop_id] = {
                "crop_file": crop_filename,
                "detector_class": class_name,
                "yoloe_class": class_name,  # backward compat
                "detector_model": det_model,
                "label": "",
                "confidence": round(confidence, 3),
                "source_image": f.filename,
                "annotated_frame": ann_thumb_name,
                "crop_w": crop_w,
                "crop_h": crop_h,
            }
            new_crops.append({
                "crop_id": crop_id,
                "crop_thumb_url": f"/benchmark/assets/crops_thumb/{crop_filename}",
                "detector_class": class_name,
                "yoloe_class": class_name,
                "detector_model": det_model,
                "label": "",
                "confidence": round(confidence, 3),
                "source_image": f.filename,
                "annotated_url": f"/benchmark/assets/annotated/{ann_thumb_name}",
                "crop_w": crop_w,
                "crop_h": crop_h,
            })

    _unload_det_model(det_model)
    _save_labels(labels)

    # Aggregate detection meta
    agg_meta = {}
    if all_det_meta:
        agg_meta = {
            "model_name": all_det_meta[0].get("model_name", ""),
            "model_key": det_model,
            "total_detections": sum(m.get("num_detections", 0) for m in all_det_meta),
            "avg_inference_ms": round(sum(m.get("inference_time_ms", 0) for m in all_det_meta) / len(all_det_meta), 1),
            "vram_peak_gb": max(m.get("vram_peak_gb", 0) for m in all_det_meta),
            "images_processed": len(all_det_meta),
        }

    return jsonify({
        "new_crops": len(new_crops),
        "total_crops": len(labels),
        "crops": new_crops,
        "detection_meta": agg_meta,
    })


# ---------------------------------------------------------------------------
# Routes — Crops & Labels
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/crops', methods=['GET'])
def get_crops():
    labels = _load_labels()
    filter_label = request.args.get("filter", "").strip()
    crops = []
    for crop_id, info in labels.items():
        lbl = info.get("label", "")
        if filter_label == "__unlabeled__" and lbl:
            continue
        if filter_label and filter_label != "__unlabeled__" and filter_label != "__all__" and lbl != filter_label:
            continue
        det_class = info.get("detector_class") or info.get("yoloe_class", "")
        ann_frame = info.get("annotated_frame", "")
        crops.append({
            "crop_id": crop_id,
            "crop_thumb_url": f"/benchmark/assets/crops_thumb/{info['crop_file']}",
            "crop_url": f"/benchmark/assets/crops/{info['crop_file']}",
            "yoloe_class": det_class,
            "detector_class": det_class,
            "detector_model": info.get("detector_model", "yoloe_pf"),
            "label": lbl,
            "confidence": info.get("confidence", 0),
            "source_image": info.get("source_image", ""),
            "annotated_url": f"/benchmark/assets/annotated/{ann_frame}" if ann_frame else "",
            "crop_w": info.get("crop_w", 0),
            "crop_h": info.get("crop_h", 0),
        })
    unique_labels = sorted(set(v.get("label", "") for v in labels.values() if v.get("label")))
    labeled_count = sum(1 for v in labels.values() if v.get("label"))
    return jsonify({
        "crops": crops,
        "total": len(labels),
        "labeled": labeled_count,
        "unique_labels": unique_labels,
    })


@benchmark_bp.route('/benchmark/label', methods=['POST'])
def label_crop():
    data = request.get_json(silent=True) or {}
    labels = _load_labels()
    updated = 0

    # Single crop
    crop_id = data.get("crop_id")
    label = data.get("label", "").strip()
    if crop_id and crop_id in labels:
        labels[crop_id]["label"] = label
        updated = 1

    # Batch
    for item in data.get("batch", []):
        cid = item.get("crop_id")
        lbl = item.get("label", "").strip()
        if cid and cid in labels:
            labels[cid]["label"] = lbl
            updated += 1

    _save_labels(labels)
    labeled_count = sum(1 for v in labels.values() if v.get("label"))
    return jsonify({"updated": updated, "total_labeled": labeled_count})


@benchmark_bp.route('/benchmark/delete_crops', methods=['POST'])
def delete_crops():
    """Delete one or more crops by ID. Removes files and labels."""
    data = request.get_json(silent=True) or {}
    crop_ids = data.get("crop_ids", [])
    if not crop_ids:
        return jsonify({"error": "No crop_ids provided"}), 400

    labels = _load_labels()
    deleted = 0
    for cid in crop_ids:
        if cid not in labels:
            continue
        info = labels[cid]
        crop_file = info.get("crop_file", "")
        # Remove image files
        for d in [BENCH_CROPS, BENCH_CROPS_THUMB]:
            p = d / crop_file
            if p.exists():
                p.unlink()
        del labels[cid]
        deleted += 1

    _save_labels(labels)
    return jsonify({"deleted": deleted, "remaining": len(labels)})


# ---------------------------------------------------------------------------
# Routes — Embed
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/embed', methods=['POST'])
def embed_crops():
    data = request.get_json(silent=True) or {}
    model_key = data.get("model")

    if model_key not in MODEL_REGISTRY:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    model_info = MODEL_REGISTRY[model_key]
    labels = _load_labels()
    labeled = {k: v for k, v in labels.items() if v.get("label")}
    if not labeled:
        return jsonify({"error": "No labeled crops to embed"}), 400

    # Load images
    crop_ids = list(labeled.keys())
    pil_images = []
    valid_ids = []
    for cid in crop_ids:
        p = BENCH_CROPS / labeled[cid]["crop_file"]
        if p.exists():
            pil_images.append(Image.open(p).convert("RGB"))
            valid_ids.append(cid)
    if not pil_images:
        return jsonify({"error": "No crop images found on disk"}), 400

    vram_before = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0

    start = time.time()
    try:
        vectors = _encode_batch(model_key, pil_images)
    except Exception as e:
        _unload_model(model_key)
        return jsonify({"error": f"Encoding failed: {e}"}), 500
    encode_time = time.time() - start

    vram_after = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3 if torch.cuda.is_available() else 0

    # Store in Qdrant
    client = _get_qdrant()
    coll = model_info["collection"]
    try:
        client.delete_collection(coll)
    except Exception:
        pass
    client.create_collection(
        collection_name=coll,
        vectors_config=VectorParams(size=model_info["dim"], distance=Distance.COSINE),
    )

    points = []
    for i, cid in enumerate(valid_ids):
        info = labeled[cid]
        points.append(PointStruct(
            id=cid,
            vector=vectors[i].tolist(),
            payload={
                "crop_id": cid,
                "label": info["label"],
                "crop_file": info["crop_file"],
                "yoloe_class": info.get("yoloe_class", ""),
                "confidence": info.get("confidence", 0),
                "source_image": info.get("source_image", ""),
            },
        ))

    for i in range(0, len(points), 100):
        client.upsert(collection_name=coll, points=points[i:i + 100])

    _unload_model(model_key)

    return jsonify({
        "model": model_info["name"],
        "model_key": model_key,
        "crops_embedded": len(valid_ids),
        "dimension": model_info["dim"],
        "encode_time_sec": round(encode_time, 2),
        "ms_per_crop": round((encode_time / len(valid_ids)) * 1000, 1),
        "vram_model_gb": round(vram_after - vram_before, 3),
        "vram_peak_gb": round(peak_vram, 3),
    })


# ---------------------------------------------------------------------------
# Routes — Search
# ---------------------------------------------------------------------------
def _evaluate_results(points, query_label, labels_db, min_score=0.0, exclude_crop_id=None):
    """Score search results against the ground-truth label.

    Args:
        min_score: Minimum similarity score threshold. Results below this are discarded.
        exclude_crop_id: Crop ID to exclude (for self-match removal when query is in the DB).
    """
    total_with_label = sum(
        1 for v in labels_db.values()
        if v.get("label", "").lower() == query_label.lower()
    )
    results = []
    correct = 0
    for pt in points:
        # Skip self-match
        if exclude_crop_id and str(pt.id) == str(exclude_crop_id):
            continue
        # Skip below threshold
        if float(pt.score) < min_score:
            continue
        payload = pt.payload or {}
        is_match = payload.get("label", "").lower() == query_label.lower()
        if is_match:
            correct += 1
        results.append({
            "crop_id": pt.id,
            "score": round(float(pt.score), 4),
            "label": payload.get("label", ""),
            "yoloe_class": payload.get("yoloe_class", ""),
            "crop_thumb_url": f"/benchmark/assets/crops_thumb/{payload.get('crop_file', '')}",
            "crop_url": f"/benchmark/assets/crops/{payload.get('crop_file', '')}",
            "is_match": is_match,
            "source_image": payload.get("source_image", ""),
        })

    n = len(results)
    c5 = sum(1 for r in results[:5] if r["is_match"])
    c10 = sum(1 for r in results[:10] if r["is_match"])
    correct_scores = [r["score"] for r in results if r["is_match"]]
    wrong_scores = [r["score"] for r in results if not r["is_match"]]

    avg_correct = round(sum(correct_scores) / len(correct_scores), 4) if correct_scores else 0
    avg_wrong = round(sum(wrong_scores) / len(wrong_scores), 4) if wrong_scores else 0
    score_gap = round(avg_correct - avg_wrong, 4) if correct_scores and wrong_scores else 0

    metrics = {
        "precision_at_k": round((correct / n) * 100, 1) if n else 0,
        "precision_at_5": round((c5 / min(5, n)) * 100, 1) if n else 0,
        "precision_at_10": round((c10 / min(10, n)) * 100, 1) if n else 0,
        "recall": round((correct / total_with_label) * 100, 1) if total_with_label else 0,
        "correct": correct,
        "total_results": n,
        "total_with_label": total_with_label,
        "avg_score_correct": avg_correct,
        "avg_score_wrong": avg_wrong,
        "score_gap": score_gap,
        "min_score_correct": round(min(correct_scores), 4) if correct_scores else 0,
        "max_score_wrong": round(max(wrong_scores), 4) if wrong_scores else 0,
    }
    return results, metrics


@benchmark_bp.route('/benchmark/search', methods=['POST'])
def search_benchmark():
    if 'query_image' not in request.files:
        return jsonify({"error": "No query image uploaded"}), 400
    qf = request.files['query_image']
    if not qf.filename:
        return jsonify({"error": "No file selected"}), 400

    model_key = request.form.get("model", "")
    query_label = request.form.get("label", "").strip()
    limit = int(request.form.get("limit", 20))
    min_score = float(request.form.get("min_score", 0.0))
    filter_by_label = request.form.get("filter_by_label", "").strip()
    exclude_self = request.form.get("exclude_self", "").strip()

    if model_key not in MODEL_REGISTRY:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400
    if not query_label:
        return jsonify({"error": "Query label is required"}), 400

    model_info = MODEL_REGISTRY[model_key]
    fname = secure_filename(f"q_{uuid.uuid4().hex[:8]}_{qf.filename}")
    qpath = str(BENCH_UPLOADS / fname)
    qf.save(qpath)
    pil_img = Image.open(qpath).convert("RGB")

    start = time.time()
    try:
        qvec = _encode_single(model_key, pil_img)
    except Exception as e:
        _unload_model(model_key)
        return jsonify({"error": f"Encoding failed: {e}"}), 500
    encode_ms = round((time.time() - start) * 1000, 1)
    _unload_model(model_key)

    client = _get_qdrant()
    coll = model_info["collection"]

    # Build Qdrant filter for class-filtered search
    query_filter = None
    if filter_by_label:
        query_filter = Filter(must=[
            FieldCondition(key="label", match=MatchValue(value=filter_by_label))
        ])

    # Fetch extra results to compensate for self-exclusion and score filtering
    fetch_limit = limit + 5

    try:
        resp = client.query_points(
            collection_name=coll, query=qvec.tolist(),
            limit=fetch_limit, with_payload=True,
            query_filter=query_filter,
        )
    except Exception as e:
        return jsonify({"error": f"Search failed (did you embed with this model?): {e}"}), 400

    labels_db = _load_labels()
    results, metrics = _evaluate_results(
        resp.points, query_label, labels_db,
        min_score=min_score,
        exclude_crop_id=exclude_self if exclude_self else None,
    )
    # Trim to requested limit after filtering
    results = results[:limit]
    metrics["encode_time_ms"] = encode_ms

    return jsonify({
        "model": model_info["name"],
        "model_key": model_key,
        "query_label": query_label,
        "filter_by_label": filter_by_label,
        "min_score": min_score,
        "results": results,
        "metrics": metrics,
    })


# ---------------------------------------------------------------------------
# Routes — Compare All Models
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/compare', methods=['POST'])
def compare_models():
    if 'query_image' not in request.files:
        return jsonify({"error": "No query image uploaded"}), 400
    qf = request.files['query_image']
    if not qf.filename:
        return jsonify({"error": "No file selected"}), 400

    query_label = request.form.get("label", "").strip()
    limit = int(request.form.get("limit", 20))
    min_score = float(request.form.get("min_score", 0.0))
    filter_by_label = request.form.get("filter_by_label", "").strip()
    exclude_self = request.form.get("exclude_self", "").strip()
    if not query_label:
        return jsonify({"error": "Query label is required"}), 400

    fname = secure_filename(f"cmp_{uuid.uuid4().hex[:8]}_{qf.filename}")
    qpath = str(BENCH_UPLOADS / fname)
    qf.save(qpath)
    pil_img = Image.open(qpath).convert("RGB")

    labels_db = _load_labels()
    total_with_label = sum(
        1 for v in labels_db.values()
        if v.get("label", "").lower() == query_label.lower()
    )

    # Build Qdrant filter
    query_filter = None
    if filter_by_label:
        query_filter = Filter(must=[
            FieldCondition(key="label", match=MatchValue(value=filter_by_label))
        ])

    fetch_limit = limit + 5
    client = _get_qdrant()
    comparisons = []

    for model_key, model_info in MODEL_REGISTRY.items():
        coll = model_info["collection"]
        try:
            col_info = client.get_collection(coll)
            if col_info.points_count == 0:
                continue
        except Exception:
            continue

        try:
            start = time.time()
            qvec = _encode_single(model_key, pil_img)
            encode_ms = round((time.time() - start) * 1000, 1)

            vram = round(torch.cuda.memory_allocated() / 1024**3, 3) if torch.cuda.is_available() else 0

            resp = client.query_points(
                collection_name=coll, query=qvec.tolist(),
                limit=fetch_limit, with_payload=True,
                query_filter=query_filter,
            )
            results, metrics = _evaluate_results(
                resp.points, query_label, labels_db,
                min_score=min_score,
                exclude_crop_id=exclude_self if exclude_self else None,
            )
            results = results[:limit]
            metrics["encode_time_ms"] = encode_ms

            comparisons.append({
                "model_key": model_key,
                "model_name": model_info["name"],
                "dim": model_info["dim"],
                "vram_gb": vram,
                "metrics": metrics,
                "results": results,
            })
            _unload_model(model_key)

        except Exception as e:
            logger.warning("Compare failed for %s: %s", model_key, e)
            _unload_model(model_key)
            continue

    return jsonify({
        "query_label": query_label,
        "total_with_label": total_with_label,
        "limit": limit,
        "min_score": min_score,
        "filter_by_label": filter_by_label,
        "comparisons": comparisons,
    })


# ---------------------------------------------------------------------------
# Routes — Batch Evaluate (Leave-One-Out)
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/batch_evaluate', methods=['POST'])
def batch_evaluate():
    """Pick N random crops per label as queries, exclude self from results,
    average metrics across all queries. Far more statistically robust than single-query."""
    data = request.get_json(silent=True) or {}
    model_key = data.get("model", "")
    limit = int(data.get("limit", 20))
    min_score = float(data.get("min_score", 0.0))
    queries_per_class = int(data.get("queries_per_class", 3))

    if model_key not in MODEL_REGISTRY:
        return jsonify({"error": f"Unknown model: {model_key}"}), 400

    model_info = MODEL_REGISTRY[model_key]
    client = _get_qdrant()
    coll = model_info["collection"]

    try:
        col_info = client.get_collection(coll)
        if col_info.points_count == 0:
            return jsonify({"error": "No embeddings for this model. Embed first."}), 400
    except Exception:
        return jsonify({"error": "Collection not found. Embed first."}), 400

    labels_db = _load_labels()
    labeled = {k: v for k, v in labels_db.items() if v.get("label")}
    if not labeled:
        return jsonify({"error": "No labeled crops"}), 400

    # Group crops by label
    by_label = {}
    for cid, info in labeled.items():
        lbl = info["label"]
        by_label.setdefault(lbl, []).append(cid)

    import random
    random.seed(42)  # Reproducible

    # Pick query crops
    query_plan = []
    for lbl, crop_ids in by_label.items():
        if len(crop_ids) < 2:
            continue  # Need at least 2 crops to do leave-one-out
        chosen = random.sample(crop_ids, min(queries_per_class, len(crop_ids)))
        for cid in chosen:
            query_plan.append({"crop_id": cid, "label": lbl})

    if not query_plan:
        return jsonify({"error": "Need at least 2 crops per class for batch eval"}), 400

    # Encode all query crops and run search
    all_metrics = []
    confusion = {}  # {query_label: {result_label: count}}
    fetch_limit = limit + 5

    try:
        loaded = _load_model(model_key)
    except Exception as e:
        return jsonify({"error": f"Model loading failed: {e}"}), 500

    for qinfo in query_plan:
        cid = qinfo["crop_id"]
        qlabel = qinfo["label"]
        crop_path = BENCH_CROPS / labeled[cid]["crop_file"]
        if not crop_path.exists():
            continue

        pil_img = Image.open(crop_path).convert("RGB")
        try:
            qvec = _encode_sub_batch(loaded, [pil_img])[0]
        except Exception as e:
            logger.warning("Batch eval encode failed for %s: %s", cid, e)
            continue

        try:
            resp = client.query_points(
                collection_name=coll, query=qvec.tolist(),
                limit=fetch_limit, with_payload=True,
            )
        except Exception as e:
            logger.warning("Batch eval search failed for %s: %s", cid, e)
            continue

        results, metrics = _evaluate_results(
            resp.points, qlabel, labels_db,
            min_score=min_score,
            exclude_crop_id=cid,
        )
        results = results[:limit]
        all_metrics.append(metrics)

        # Build confusion data
        if qlabel not in confusion:
            confusion[qlabel] = {}
        for r in results[:10]:
            rlbl = r["label"]
            confusion[qlabel][rlbl] = confusion[qlabel].get(rlbl, 0) + 1

    _unload_model(model_key)

    if not all_metrics:
        return jsonify({"error": "No successful queries"}), 400

    # Average metrics
    avg = {}
    for key in ["precision_at_5", "precision_at_10", "precision_at_k", "recall",
                 "score_gap", "avg_score_correct", "avg_score_wrong"]:
        vals = [m[key] for m in all_metrics if m.get(key) is not None]
        avg[key] = round(sum(vals) / len(vals), 2) if vals else 0

    avg["total_queries"] = len(all_metrics)
    avg["queries_per_class"] = queries_per_class
    avg["total_classes"] = len(by_label)

    return jsonify({
        "model": model_info["name"],
        "model_key": model_key,
        "avg_metrics": avg,
        "per_query": all_metrics,
        "confusion": confusion,
    })


# ---------------------------------------------------------------------------
# Routes — Stats & Reset
# ---------------------------------------------------------------------------
@benchmark_bp.route('/benchmark/stats', methods=['GET'])
def benchmark_stats():
    labels = _load_labels()
    labeled = {k: v for k, v in labels.items() if v.get("label")}
    class_counts = {}
    for v in labeled.values():
        lbl = v["label"]
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    det_model_counts = {}
    for v in labels.values():
        dm = v.get("detector_model", "yoloe_pf")
        det_model_counts[dm] = det_model_counts.get(dm, 0) + 1

    client = _get_qdrant()
    embedded_models = []
    for key, info in MODEL_REGISTRY.items():
        try:
            col_info = client.get_collection(info["collection"])
            if col_info.points_count > 0:
                embedded_models.append({
                    "model_key": key,
                    "model_name": info["name"],
                    "points": col_info.points_count,
                    "dim": info["dim"],
                })
        except Exception:
            pass

    return jsonify({
        "total_crops": len(labels),
        "labeled_crops": len(labeled),
        "unlabeled_crops": len(labels) - len(labeled),
        "class_counts": class_counts,
        "unique_classes": len(class_counts),
        "det_model_counts": det_model_counts,
        "embedded_models": embedded_models,
    })


@benchmark_bp.route('/benchmark/reset', methods=['POST'])
def reset_benchmark():
    import shutil
    for d in [BENCH_CROPS, BENCH_CROPS_THUMB, BENCH_UPLOADS, BENCH_ANNOTATED]:
        if d.exists():
            shutil.rmtree(d)
            d.mkdir(exist_ok=True)

    try:
        client = _get_qdrant()
        for info in MODEL_REGISTRY.values():
            try:
                client.delete_collection(info["collection"])
            except Exception:
                pass
    except Exception:
        pass

    if BENCH_LABELS_PATH.exists():
        BENCH_LABELS_PATH.unlink()

    global _bench_qdrant
    _bench_qdrant = None

    return jsonify({"ok": True})
