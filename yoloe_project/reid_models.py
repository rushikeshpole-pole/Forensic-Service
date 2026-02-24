"""
ReID Model Wrappers — Unified interface for CLIP-ReID, TransReID, CLIMB-ReID, TF-CLIP,
SOLIDER-REID, and DINOv2-ReID.
Standalone module, does NOT depend on web_app.py internals.
"""

import sys
import os
import logging
import importlib
import contextlib
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from pathlib import Path

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent / "models"
WEIGHTS_DIR = MODELS_DIR / "weights"

# Registry: model_key → metadata
REID_MODEL_REGISTRY = {
    "clip_reid": {
        "name": "CLIP-ReID (ViT-B/16)",
        "type": "image",
        "domains": {
            "person": {
                "weights": "clipreid_market_vit.pth",
                "num_classes": 751, "camera_num": 6, "view_num": 1,
                "input_size": [256, 128],
            },
            "vehicle": {
                "weights": "clipreid_veri_vit.pth",
                "num_classes": 576, "camera_num": 20, "view_num": 8,
                "sie_view": True, "dataset_name": "veri",
                "input_size": [256, 256],
            },
        },
        "embed_dim": 1280,
        "pixel_mean": [0.5, 0.5, 0.5],
        "pixel_std": [0.5, 0.5, 0.5],
    },
    "transreid": {
        "name": "TransReID (ViT-B/16 + JPM)",
        "type": "image",
        "domains": {
            "person": {
                "weights": "transreid_market_vit.pth",
                "num_classes": 751, "camera_num": 6, "view_num": 1,
                "input_size": [256, 128],
            },
            "vehicle": {
                "weights": "transreid_veri_vit.pth",
                "num_classes": 576, "camera_num": 20, "view_num": 8,
                "input_size": [256, 256],
            },
        },
        "embed_dim": 3840,   # 768 * 5 (global + 4 local JPM branches)
        "pixel_mean": [0.5, 0.5, 0.5],
        "pixel_std": [0.5, 0.5, 0.5],
    },
    "climb_reid": {
        "name": "CLIMB-ReID (CLIP + Mamba)",
        "type": "image",
        "domains": {
            "person": {
                "weights": "climb_market.pth",
                "num_classes": 751, "camera_num": 6, "view_num": 1,
                "input_size": [256, 128],
            },
        },
        "embed_dim": 1280,
        "pixel_mean": [0.5, 0.5, 0.5],
        "pixel_std": [0.5, 0.5, 0.5],
    },
    "tf_clip": {
        "name": "TF-CLIP (Video Tracklet)",
        "type": "video",
        "domains": {
            "person": {
                "weights": "tfclip_mars.pth",
                "num_classes": 625, "camera_num": 6, "view_num": 1,
                "input_size": [256, 128],
            },
        },
        "embed_dim": 1280,
        "pixel_mean": [0.5, 0.5, 0.5],
        "pixel_std": [0.5, 0.5, 0.5],
    },
    "solider_reid": {
        "name": "SOLIDER-REID (Swin-Base)",
        "type": "image",
        "domains": {
            "person": {
                "weights": "solider_market_swin_base.pth",
                "num_classes": 751, "camera_num": 0, "view_num": 0,
                "input_size": [384, 128],
            },
        },
        "embed_dim": 1024,
        "pixel_mean": [0.485, 0.456, 0.406],
        "pixel_std": [0.229, 0.224, 0.225],
    },
    "dinov2_reid": {
        "name": "DINOv2-ReID (ViT-B/14)",
        "type": "image",
        "domains": {
            "person": {
                "weights": "__huggingface__",  # auto-downloaded
                "hf_model": "facebook/dinov2-base",
                "input_size": [252, 126],  # divisible by 14 (patch size)
            },
            "vehicle": {
                "weights": "__huggingface__",
                "hf_model": "facebook/dinov2-base",
                "input_size": [252, 126],
            },
        },
        "embed_dim": 768,
        "pixel_mean": [0.485, 0.456, 0.406],
        "pixel_std": [0.229, 0.224, 0.225],
    },
}

# ---------- Global state ----------
_loaded = {
    "model": None,
    "transform": None,
    "model_key": None,
    "domain": None,
    "device": None,
    "embed_dim": None,
}

# Modules that conflict between repos — saved/restored during imports
_CONFLICTING_MODULES = [
    "config", "config.defaults", "config.defaults_base",
    "model", "model.make_model", "model.make_model_clipreid",
    "model.backbones", "model.backbones.vit_pytorch", "model.backbones.resnet",
    "model.backbones.swin_transformer", "model.backbones.resnet_ibn_a",
    "model.clip", "model.clip.clip", "model.clip.model", "model.clip.simple_tokenizer",
    "loss", "loss.metric_learning",
    "solver", "processor", "datasets", "utils",
]


@contextlib.contextmanager
def _repo_imports(repo_path):
    """Context manager that temporarily adds repo to sys.path and isolates its modules."""
    # Save conflicting modules
    saved = {}
    for mod_name in list(sys.modules.keys()):
        for prefix in _CONFLICTING_MODULES:
            if mod_name == prefix or mod_name.startswith(prefix + "."):
                saved[mod_name] = sys.modules.pop(mod_name)
                break

    repo_str = str(repo_path)
    sys.path.insert(0, repo_str)
    try:
        yield
    finally:
        sys.path.remove(repo_str)
        # Remove modules imported from this repo
        for mod_name in list(sys.modules.keys()):
            for prefix in _CONFLICTING_MODULES:
                if mod_name == prefix or mod_name.startswith(prefix + "."):
                    sys.modules.pop(mod_name, None)
                    break
        # Restore previously saved modules
        sys.modules.update(saved)


def list_available_models():
    """Return list of models whose weights exist on disk (or are auto-downloadable)."""
    available = []
    for key, info in REID_MODEL_REGISTRY.items():
        domains_ready = []
        for domain, dinfo in info["domains"].items():
            w = dinfo["weights"]
            if w == "__huggingface__":
                # HuggingFace models are always available (auto-downloaded)
                domains_ready.append(domain)
            else:
                wpath = WEIGHTS_DIR / w
                if wpath.exists():
                    domains_ready.append(domain)
        if domains_ready:
            available.append({
                "key": key,
                "name": info["name"],
                "type": info["type"],
                "embed_dim": info["embed_dim"],
                "domains": domains_ready,
            })
    return available


def load_reid_model(model_key, domain="person", device="cuda"):
    """Load a ReID model. Returns embed_dim."""
    global _loaded

    # Already loaded?
    if _loaded["model"] is not None and _loaded["model_key"] == model_key and _loaded["domain"] == domain:
        return _loaded["embed_dim"]

    # Unload previous
    unload_reid_model()

    if model_key not in REID_MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(REID_MODEL_REGISTRY.keys())}")

    info = REID_MODEL_REGISTRY[model_key]
    if domain not in info["domains"]:
        raise ValueError(f"Model {model_key} doesn't support domain '{domain}'. Available: {list(info['domains'].keys())}")

    dinfo = info["domains"][domain]
    weights_path = None
    if dinfo["weights"] != "__huggingface__":
        weights_path = WEIGHTS_DIR / dinfo["weights"]
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights not found: {weights_path}")

    logger.info("Loading ReID model: %s (%s)", info["name"], domain)

    # Build transform
    transform = T.Compose([
        T.Resize(dinfo["input_size"]),
        T.ToTensor(),
        T.Normalize(mean=info["pixel_mean"], std=info["pixel_std"]),
    ])

    # Build and load model
    if model_key == "clip_reid":
        model = _build_clip_reid(dinfo, str(weights_path), device)
    elif model_key == "transreid":
        model = _build_transreid(dinfo, str(weights_path), device)
    elif model_key == "climb_reid":
        model = _build_climb_reid(dinfo, str(weights_path), device)
    elif model_key == "tf_clip":
        model = _build_tf_clip(dinfo, str(weights_path), device)
    elif model_key == "solider_reid":
        model = _build_solider_reid(dinfo, str(weights_path), device)
    elif model_key == "dinov2_reid":
        model = _build_dinov2_reid(dinfo, device)
    else:
        raise ValueError(f"No builder for {model_key}")

    model.eval()
    model = model.to(device)

    _loaded.update({
        "model": model,
        "transform": transform,
        "model_key": model_key,
        "domain": domain,
        "device": device,
        "embed_dim": info["embed_dim"],
    })

    logger.info("ReID model loaded: %s (%s) -> %d-dim on %s", info["name"], domain, info["embed_dim"], device)
    return info["embed_dim"]


def unload_reid_model():
    """Free VRAM."""
    global _loaded
    if _loaded["model"] is not None:
        logger.info("Unloading ReID model: %s", _loaded["model_key"])
        del _loaded["model"]
        _loaded["model"] = None
        _loaded["model_key"] = None
        _loaded["domain"] = None
        _loaded["transform"] = None
        torch.cuda.empty_cache()
        import gc; gc.collect()


def encode_reid(pil_image):
    """Encode a single PIL image -> normalized numpy vector."""
    if _loaded["model"] is None:
        raise RuntimeError("No ReID model loaded. Call load_reid_model() first.")

    transform = _loaded["transform"]
    device = _loaded["device"]
    model = _loaded["model"]
    model_key = _loaded["model_key"]

    img_tensor = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = _forward_reid(model, model_key, img_tensor, device)
        feat = F.normalize(feat, p=2, dim=1)

    return feat.cpu().numpy().flatten()


def encode_reid_batch(pil_images, batch_size=16):
    """Encode multiple PIL images -> list of normalized numpy vectors."""
    if _loaded["model"] is None:
        raise RuntimeError("No ReID model loaded. Call load_reid_model() first.")

    transform = _loaded["transform"]
    device = _loaded["device"]
    model = _loaded["model"]
    model_key = _loaded["model_key"]

    all_feats = []
    for i in range(0, len(pil_images), batch_size):
        batch_pils = pil_images[i:i + batch_size]
        tensors = torch.stack([transform(img.convert("RGB")) for img in batch_pils]).to(device)

        with torch.no_grad():
            feats = _forward_reid(model, model_key, tensors, device)
            feats = F.normalize(feats, p=2, dim=1)

        all_feats.append(feats.cpu().numpy())

    if not all_feats:
        return []

    combined = np.concatenate(all_feats, axis=0)
    return [combined[i] for i in range(combined.shape[0])]


def compute_similarity(ref_vector, crop_vectors):
    """Cosine similarity between reference and each crop vector."""
    if len(crop_vectors) == 0:
        return []
    ref = np.array(ref_vector).reshape(1, -1)
    crops = np.array(crop_vectors)
    # Already L2-normalized, so dot product = cosine similarity
    sims = (crops @ ref.T).flatten()
    return sims.tolist()


def get_loaded_info():
    """Return info about the currently loaded model."""
    if _loaded["model"] is None:
        return None
    return {
        "model_key": _loaded["model_key"],
        "domain": _loaded["domain"],
        "embed_dim": _loaded["embed_dim"],
        "device": str(_loaded["device"]),
    }


# ============================================================
# Unified forward pass — handles model-specific quirks
# ============================================================

def _forward_reid(model, model_key, img_tensor, device):
    """Run forward pass for any ReID model, return [B, embed_dim] features."""
    if model_key == "transreid":
        bs = img_tensor.shape[0]
        cam = torch.zeros(bs, dtype=torch.long, device=device)
        view = torch.zeros(bs, dtype=torch.long, device=device)
        return model(img_tensor, cam_label=cam, view_label=view)

    if model_key == "solider_reid":
        # SOLIDER returns (feat, featmaps) tuple in eval mode
        out = model(img_tensor)
        return out[0] if isinstance(out, (tuple, list)) else out

    if model_key == "dinov2_reid":
        # DINOv2 returns BaseModelOutputWithPooling; use CLS token
        out = model(pixel_values=img_tensor)
        return out.last_hidden_state[:, 0]  # CLS token

    # Default path: CLIP-ReID, CLIMB-ReID, TF-CLIP, etc.
    return model(img_tensor)


# ============================================================
# Model builders — each uses _repo_imports() for isolation
# ============================================================

def _build_clip_reid(dinfo, weights_path, device):
    """Build CLIP-ReID model from cloned repo."""
    repo = MODELS_DIR / "clip_reid"

    with _repo_imports(repo):
        from config import cfg as clip_reid_cfg
        from model.make_model_clipreid import make_model as make_clip_reid

        # Set config programmatically (don't load YAML — has empty DATASETS
        # section that causes merge errors)
        clip_reid_cfg.defrost()
        clip_reid_cfg.MODEL.NAME = "ViT-B-16"
        clip_reid_cfg.MODEL.STRIDE_SIZE = [12, 12]
        clip_reid_cfg.MODEL.SIE_CAMERA = True
        clip_reid_cfg.MODEL.SIE_VIEW = dinfo.get("sie_view", False)
        clip_reid_cfg.MODEL.SIE_COE = 3.0
        clip_reid_cfg.MODEL.PRETRAIN_CHOICE = "imagenet"
        clip_reid_cfg.INPUT.SIZE_TRAIN = dinfo["input_size"]
        clip_reid_cfg.INPUT.SIZE_TEST = dinfo["input_size"]
        clip_reid_cfg.INPUT.PIXEL_MEAN = [0.5, 0.5, 0.5]
        clip_reid_cfg.INPUT.PIXEL_STD = [0.5, 0.5, 0.5]
        clip_reid_cfg.TEST.NECK_FEAT = "after"
        clip_reid_cfg.TEST.FEAT_NORM = "yes"
        # PromptLearner uses dataset name to choose person vs vehicle prompt
        clip_reid_cfg.DATASETS.NAMES = dinfo.get("dataset_name", "market1501")
        clip_reid_cfg.freeze()

        model = make_clip_reid(
            clip_reid_cfg,
            num_class=dinfo["num_classes"],
            camera_num=dinfo["camera_num"],
            view_num=dinfo["view_num"],
        )
        model.load_param(weights_path)

    return model


def _build_transreid(dinfo, weights_path, device):
    """Build TransReID model from cloned repo."""
    repo = MODELS_DIR / "transreid"

    with _repo_imports(repo):
        from config import cfg as transreid_cfg
        from model import make_model as make_transreid

        # Set config programmatically (same approach as CLIP-ReID)
        transreid_cfg.defrost()
        transreid_cfg.MODEL.NAME = "transformer"
        transreid_cfg.MODEL.TRANSFORMER_TYPE = "vit_base_patch16_224_TransReID"
        transreid_cfg.MODEL.PRETRAIN_CHOICE = "imagenet"
        transreid_cfg.MODEL.PRETRAIN_PATH = str(WEIGHTS_DIR / "jx_vit_base_p16_224-80ecf9dd.pth")
        transreid_cfg.MODEL.STRIDE_SIZE = [12, 12]
        transreid_cfg.MODEL.JPM = True
        transreid_cfg.MODEL.RE_ARRANGE = True
        transreid_cfg.MODEL.SIE_CAMERA = True
        transreid_cfg.MODEL.SIE_COE = 3.0
        transreid_cfg.MODEL.SIE_VIEW = (dinfo["view_num"] > 1)
        transreid_cfg.MODEL.ID_LOSS_TYPE = "softmax"
        transreid_cfg.MODEL.NECK = "bnneck"
        transreid_cfg.INPUT.SIZE_TRAIN = dinfo["input_size"]
        transreid_cfg.INPUT.SIZE_TEST = dinfo["input_size"]
        transreid_cfg.INPUT.PIXEL_MEAN = [0.5, 0.5, 0.5]
        transreid_cfg.INPUT.PIXEL_STD = [0.5, 0.5, 0.5]
        transreid_cfg.TEST.NECK_FEAT = "before"
        transreid_cfg.TEST.FEAT_NORM = "yes"
        transreid_cfg.freeze()

        model = make_transreid(
            transreid_cfg,
            num_class=dinfo["num_classes"],
            camera_num=dinfo["camera_num"],
            view_num=dinfo["view_num"],
        )
        model.load_param(weights_path)

    return model


def _build_climb_reid(dinfo, weights_path, device):
    """Build CLIMB-ReID model (needs Baidu Pan weights)."""
    raise NotImplementedError(
        "CLIMB-ReID weights are only available on Baidu Pan. "
        "Download from https://pan.baidu.com/s/1E2JxBlFkkP-aqdqY3Fxncg?pwd=0708 "
        "and place the .pth file as models/weights/climb_market.pth"
    )


def _build_tf_clip(dinfo, weights_path, device):
    """Build TF-CLIP model (needs Baidu Pan weights)."""
    raise NotImplementedError(
        "TF-CLIP weights are only available on Baidu Pan. "
        "Download from https://pan.baidu.com/s/1k4MR3w6NPiyA49FAB5aRlQ?pwd=1234 "
        "and place the .pth file as models/weights/tfclip_mars.pth"
    )


def _build_solider_reid(dinfo, weights_path, device):
    """Build SOLIDER-REID (Swin-Base) model from cloned repo."""
    repo = MODELS_DIR / "solider_reid"

    with _repo_imports(repo):
        from config import cfg as solider_cfg
        from model.make_model import make_model as make_solider

        solider_cfg.defrost()
        solider_cfg.MODEL.NAME = "transformer"
        solider_cfg.MODEL.TRANSFORMER_TYPE = "swin_base_patch4_window7_224"
        solider_cfg.MODEL.PRETRAIN_CHOICE = "self"
        solider_cfg.MODEL.PRETRAIN_PATH = ""
        solider_cfg.MODEL.STRIDE_SIZE = [16, 16]
        solider_cfg.MODEL.DROP_PATH = 0.1
        solider_cfg.MODEL.DROP_OUT = 0.0
        solider_cfg.MODEL.ATT_DROP_RATE = 0.0
        solider_cfg.MODEL.JPM = False
        solider_cfg.MODEL.SIE_CAMERA = False
        solider_cfg.MODEL.SIE_VIEW = False
        solider_cfg.MODEL.REDUCE_FEAT_DIM = False
        solider_cfg.MODEL.DROPOUT_RATE = 0.0
        solider_cfg.MODEL.ID_LOSS_TYPE = "softmax"
        solider_cfg.MODEL.NECK = "bnneck"
        solider_cfg.MODEL.SEMANTIC_WEIGHT = 0.2
        solider_cfg.INPUT.SIZE_TRAIN = dinfo["input_size"]
        solider_cfg.INPUT.SIZE_TEST = dinfo["input_size"]
        solider_cfg.INPUT.PIXEL_MEAN = [0.485, 0.456, 0.406]
        solider_cfg.INPUT.PIXEL_STD = [0.229, 0.224, 0.225]
        solider_cfg.TEST.NECK_FEAT = "before"
        solider_cfg.TEST.FEAT_NORM = "yes"
        solider_cfg.freeze()

        model = make_solider(
            solider_cfg,
            num_class=dinfo["num_classes"],
            camera_num=dinfo["camera_num"],
            view_num=dinfo["view_num"],
            semantic_weight=solider_cfg.MODEL.SEMANTIC_WEIGHT,
        )
        model.load_param(weights_path)

    return model


def _build_dinov2_reid(dinfo, device):
    """Build DINOv2-ReID using HuggingFace transformers (auto-downloaded)."""
    from transformers import Dinov2Model

    hf_model = dinfo.get("hf_model", "facebook/dinov2-base")
    logger.info("Loading DINOv2 from HuggingFace: %s", hf_model)
    model = Dinov2Model.from_pretrained(hf_model)
    return model
