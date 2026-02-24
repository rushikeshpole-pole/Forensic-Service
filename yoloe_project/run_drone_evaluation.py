"""
Drone Dataset Evaluation — Text-Prompted Models + Prompt-Free
==============================================================
Runs 5 detection tests on 50 DJI drone images with a common object class list.
Then builds a merged 3×2 comparison grid for easy visual comparison.

Tests:
  1. YOLOE Prompt-Free  (conf=0.3) → result_promptfree/
  2. YOLOE Text Prompt   (conf=0.3) → result_text_yoloe/
  3. YOLO-World Text     (conf=0.3) → result_text_yoloworld/
  4. Grounding DINO Text (conf=0.3) → result_text_groundingdino/
  5. OWLv2 Text          (conf=0.3) → result_text_owlv2/
  6. Merged comparison   (3×2 grid) → result_merged_comparison/

Usage:
  python run_drone_evaluation.py
"""

import os
import sys
import gc
import json
import time
import cv2
import numpy as np
from pathlib import Path

import torch

# ── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
BASE_DIR = SCRIPT_DIR / "DJI_Drone_ImageDataset"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ── Common text prompts for ALL drone images ──────────────────────────────
TEXT_CLASSES = [
    # Vehicles
    "car", "bus", "truck", "bike", "motorcycle", "tractor", "van",
    "tanker", "auto rickshaw",
    # Heavy machinery
    "jcb", "crane", "excavator", "mixer", "bulldozer",
    # Structures
    "house", "hut", "building", "factory", "warehouse", "shed",
    "tower", "electric pole", "antenna", "chimney",
    # Infrastructure
    "road", "bridge", "fence", "gate", "wall", "door", "window",
    "construction site", "parking lot", "sidewalk",
    # Signage
    "banner board", "sign board", "traffic light",
    # Nature / Water
    "tree", "mountain", "field", "garden", "river", "lake", "pool",
    # Objects
    "solar panel", "water tank", "container", "box", "pipe", "roof",
    # Large structures
    "stadium", "amusement park", "dock", "playground",
    # People / Aerial
    "person", "drone", "boat",
]

# ── Gather image files ────────────────────────────────────────────────────
image_files = sorted(
    list(BASE_DIR.glob("*.jpeg")) +
    list(BASE_DIR.glob("*.jpg")) +
    list(BASE_DIR.glob("*.png"))
)
print(f"Found {len(image_files)} drone images.")
print(f"Text prompt classes: {len(TEXT_CLASSES)}")


# ── Helpers ───────────────────────────────────────────────────────────────
def draw_detections(img, detections):
    """Draw bounding boxes and labels on image."""
    annotated = img.copy()
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
        (0, 128, 255), (128, 0, 255), (255, 128, 128), (128, 255, 128),
    ]
    for i, det in enumerate(detections):
        color = colors[i % len(colors)]
        bx = det["bbox"]
        cv2.rectangle(annotated, (bx[0], bx[1]), (bx[2], bx[3]), color, 2)
        lbl_text = f"{det['class_name']} {det['confidence']:.2f}"
        (tw, th), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(bx[1] - 6, th + 4)
        cv2.rectangle(annotated, (bx[0], ty - th - 4), (bx[0] + tw + 4, ty + 2), color, -1)
        cv2.putText(annotated, lbl_text, (bx[0] + 2, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return annotated


def add_prompt_banner(img, model_label, num_dets, text_classes=None):
    """Add a top banner with model name, detection count, and text prompts."""
    h, w = img.shape[:2]
    line1 = f"{model_label}: {num_dets} detection(s)"
    banner_h = 32
    if text_classes:
        prompt_str = "Prompts: " + ", ".join(text_classes)
        max_chars = w // 8
        if len(prompt_str) > max_chars:
            prompt_str = prompt_str[:max_chars - 3] + "..."
        banner_h = 58
    banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
    cv2.putText(banner, line1, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0) if num_dets > 0 else (0, 0, 255), 2)
    if text_classes:
        cv2.putText(banner, prompt_str, (8, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return np.vstack([banner, img])


def unload_model(*objects):
    """Delete model objects and free GPU memory."""
    for obj in objects:
        del obj
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def get_gpu_memory_mb():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def reset_gpu_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_peak_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return 0.0


def extract_ultralytics_detections(result):
    """Extract normalized detections from ultralytics result."""
    detections = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        names = result.names
        if isinstance(names, dict):
            cname = names.get(class_id, f"class_{class_id}")
        elif isinstance(names, list) and class_id < len(names):
            cname = names[class_id]
        else:
            cname = f"class_{class_id}"
        bbox = [int(b) for b in box.xyxy[0].tolist()]
        detections.append({
            "class_name": cname,
            "confidence": round(conf, 3),
            "bbox": bbox,
        })
    return detections


def save_report(report, filename):
    path = REPORTS_DIR / filename
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {path}")


def build_summary(per_image_results, model_name, test_type, text_prompted=False):
    total = len(per_image_results)
    total_dets = sum(r["num_detections"] for r in per_image_results)
    images_with_dets = sum(1 for r in per_image_results if r["num_detections"] > 0)
    all_times = [r["inference_time_ms"] for r in per_image_results]
    all_classes = set()
    for r in per_image_results:
        for d in r["detections"]:
            all_classes.add(d["class_name"])

    summary = {
        "model_name": model_name,
        "test_type": test_type,
        "total_images": total,
        "total_detections": total_dets,
        "images_with_detections": images_with_dets,
        "detection_rate": round(images_with_dets / total, 3) if total > 0 else 0,
        "avg_detections_per_image": round(total_dets / total, 2) if total > 0 else 0,
        "avg_inference_ms": round(np.mean(all_times), 1) if all_times else 0,
        "min_inference_ms": round(min(all_times), 1) if all_times else 0,
        "max_inference_ms": round(max(all_times), 1) if all_times else 0,
        "total_inference_ms": round(sum(all_times), 1),
        "classes_found": sorted(all_classes),
        "num_unique_classes": len(all_classes),
        "peak_vram_mb": round(get_gpu_peak_mb(), 1),
    }

    if text_prompted:
        total_prompted = len(TEXT_CLASSES) * total
        total_hit = 0
        for r in per_image_results:
            detected = set(d["class_name"] for d in r["detections"])
            prompted = set(TEXT_CLASSES)
            total_hit += len(prompted & detected)
        summary["total_prompted_classes"] = total_prompted
        summary["total_prompted_hits"] = total_hit
        summary["prompt_hit_rate"] = round(total_hit / total_prompted, 3) if total_prompted > 0 else 0

    return summary


# ══════════════════════════════════════════════════════════════════════════
# TEST 1: YOLOE Prompt-Free
# ══════════════════════════════════════════════════════════════════════════
def run_prompt_free_test():
    print(f"\n{'='*80}")
    print("YOLOE PROMPT-FREE (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_promptfree"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOE
    model_path = SCRIPT_DIR / "yoloe-11s-seg-pf.pt"
    print(f"Loading YOLOE prompt-free model from {model_path} ...")
    reset_gpu_peak()
    model = YOLOE(str(model_path))
    print("Model loaded.\n")

    per_image = []
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  ", end="", flush=True)

        t0 = time.time()
        preds = model.predict(source=str(img_path), save=False, verbose=False, conf=0.3)
        elapsed_ms = (time.time() - t0) * 1000

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        unique_classes = sorted(set(d["class_name"] for d in detections))

        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        output_img = add_prompt_banner(plotted, "YOLOE Prompt-Free", num_dets)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        cls_str = ", ".join(unique_classes[:5])
        if len(unique_classes) > 5:
            cls_str += f" +{len(unique_classes)-5}"
        print(f"dets={num_dets:>3}  classes=[{cls_str}]  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "classes_found": unique_classes,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
        })

    unload_model(model)

    summary = build_summary(per_image, "yoloe-11s-seg-pf.pt", "prompt_free_conf0.3")
    report = {"summary": summary, "per_image": per_image}
    save_report(report, "promptfree_report.json")

    total_dets = sum(r["num_detections"] for r in per_image)
    print(f"  Total detections: {total_dets}, Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 2: YOLOE Text Prompt
# ══════════════════════════════════════════════════════════════════════════
def run_yoloe_text_test():
    print(f"\n{'='*80}")
    print("YOLOE TEXT PROMPT (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_text_yoloe"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOE
    model_path = SCRIPT_DIR / "yoloe-11s-seg.pt"
    print(f"Loading YOLOE text model from {model_path} ...")
    reset_gpu_peak()
    model = YOLOE(str(model_path))
    model.set_classes(TEXT_CLASSES)
    print("Model loaded.\n")

    per_image = []
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  ", end="", flush=True)

        t0 = time.time()
        preds = model.predict(source=str(img_path), save=False, verbose=False, conf=0.3)
        elapsed_ms = (time.time() - t0) * 1000

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))

        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        output_img = add_prompt_banner(plotted, "YOLOE Text", num_dets, TEXT_CLASSES)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(f"dets={num_dets:>3}  classes={detected_classes[:4]}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "detected_classes": detected_classes,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
        })

    unload_model(model)

    summary = build_summary(per_image, "yoloe-11s-seg.pt", "text_prompt_conf0.3",
                            text_prompted=True)
    report = {"summary": summary, "per_image": per_image}
    save_report(report, "text_yoloe_report.json")
    print(f"  Prompt hit rate: {summary.get('prompt_hit_rate', 0):.1%}")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 3: YOLO-World Text
# ══════════════════════════════════════════════════════════════════════════
def run_yoloworld_text_test():
    print(f"\n{'='*80}")
    print("YOLO-WORLD TEXT PROMPT (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_text_yoloworld"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOWorld
    model_path = "yolov8l-worldv2.pt"
    print(f"Loading YOLO-World model ({model_path}) ...")
    reset_gpu_peak()
    model = YOLOWorld(model_path)
    model.set_classes(TEXT_CLASSES)
    print("Model loaded.\n")

    per_image = []
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  ", end="", flush=True)

        t0 = time.time()
        results = model.predict(source=str(img_path), save=False, verbose=False, conf=0.3)
        elapsed_ms = (time.time() - t0) * 1000

        detections = extract_ultralytics_detections(results[0])
        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))

        # Draw filtered detections
        img_cv = cv2.imread(str(img_path))
        annotated = draw_detections(img_cv, detections)
        output_img = add_prompt_banner(annotated, "YOLO-World", num_dets, TEXT_CLASSES)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(f"dets={num_dets:>3}  classes={detected_classes[:4]}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "detected_classes": detected_classes,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
        })

    unload_model(model)

    summary = build_summary(per_image, "yolov8l-worldv2.pt", "text_prompt_conf0.3",
                            text_prompted=True)
    report = {"summary": summary, "per_image": per_image}
    save_report(report, "text_yoloworld_report.json")
    print(f"  Prompt hit rate: {summary.get('prompt_hit_rate', 0):.1%}")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 4: Grounding DINO Text
# ══════════════════════════════════════════════════════════════════════════
def run_groundingdino_text_test():
    print(f"\n{'='*80}")
    print("GROUNDING DINO TEXT PROMPT (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_text_groundingdino"
    result_dir.mkdir(exist_ok=True)

    # Monkey-patch for transformers 5.x compat
    from transformers import BertModel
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

    _orig_get_ext = BertModel.get_extended_attention_mask
    def _patched_get_ext(self, attention_mask, input_shape, dtype_or_device=None):
        if dtype_or_device is not None and not isinstance(dtype_or_device, torch.dtype):
            dtype_or_device = None
        return _orig_get_ext(self, attention_mask, input_shape, dtype_or_device)
    BertModel.get_extended_attention_mask = _patched_get_ext

    from groundingdino.util.inference import load_model as gdino_load, predict as gdino_predict
    from groundingdino.util.inference import load_image as gdino_load_image
    from torchvision.ops import box_convert
    import groundingdino

    pkg_dir = Path(groundingdino.__file__).parent
    config_path = str(pkg_dir / "config" / "GroundingDINO_SwinT_OGC.py")
    ckpt_name = "groundingdino_swint_ogc.pth"
    ckpt_path = str(SCRIPT_DIR / ckpt_name)
    if not Path(ckpt_path).exists():
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id="ShilongLiu/GroundingDINO", filename=ckpt_name)

    print(f"Loading Grounding DINO model ...")
    reset_gpu_peak()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gdino_load(config_path, ckpt_path, device="cpu")
    model = model.to(device)
    print("Model loaded.\n")

    caption = ". ".join(TEXT_CLASSES) + "."

    per_image = []
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  ", end="", flush=True)

        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        _, image_tensor = gdino_load_image(str(img_path))

        t0 = time.time()
        boxes, logits, phrases = gdino_predict(
            model=model, image=image_tensor, caption=caption,
            box_threshold=0.3, text_threshold=0.3, device=device,
        )
        elapsed_ms = (time.time() - t0) * 1000

        detections = []
        if len(boxes) > 0:
            boxes_px = boxes * torch.tensor([w, h, w, h])
            xyxy = box_convert(boxes_px, in_fmt="cxcywh", out_fmt="xyxy").numpy()
            for i in range(len(xyxy)):
                conf = float(logits[i])
                bbox = [int(max(0, b)) for b in xyxy[i]]
                bbox[2] = min(w, bbox[2])
                bbox[3] = min(h, bbox[3])
                cname = phrases[i] if i < len(phrases) else "unknown"
                detections.append({
                    "class_name": cname,
                    "confidence": round(conf, 3),
                    "bbox": bbox,
                })

        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))

        annotated = draw_detections(img, detections)
        output_img = add_prompt_banner(annotated, "Grounding DINO", num_dets, TEXT_CLASSES)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(f"dets={num_dets:>3}  classes={detected_classes[:4]}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "detected_classes": detected_classes,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
        })

    unload_model(model)

    summary = build_summary(per_image, "groundingdino_swint_ogc", "text_prompt_conf0.3",
                            text_prompted=True)
    report = {"summary": summary, "per_image": per_image}
    save_report(report, "text_groundingdino_report.json")
    print(f"  Prompt hit rate: {summary.get('prompt_hit_rate', 0):.1%}")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 5: OWLv2 Text
# ══════════════════════════════════════════════════════════════════════════
def run_owlv2_text_test():
    print(f"\n{'='*80}")
    print("OWLv2 TEXT PROMPT (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_text_owlv2"
    result_dir.mkdir(exist_ok=True)

    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    from PIL import Image

    model_id = "google/owlv2-base-patch16-ensemble"
    print(f"Loading OWLv2 model ({model_id}) ...")
    reset_gpu_peak()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    print("Model loaded.\n")

    per_image = []
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  ", end="", flush=True)

        pil_img = Image.open(str(img_path)).convert("RGB")
        img_cv = cv2.imread(str(img_path))
        h, w = img_cv.shape[:2]

        inputs = processor(text=[TEXT_CLASSES], images=pil_img, return_tensors="pt").to(device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        elapsed_ms = (time.time() - t0) * 1000

        target_sizes = torch.tensor([pil_img.size[::-1]]).to(device)
        post_proc = getattr(processor, 'post_process_object_detection', None) \
            or processor.image_processor.post_process_object_detection
        results = post_proc(outputs=outputs, target_sizes=target_sizes, threshold=0.3)[0]

        detections = []
        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            conf = float(score)
            bbox = [int(b) for b in box.tolist()]
            label_idx = int(label_id)
            cname = TEXT_CLASSES[label_idx] if label_idx < len(TEXT_CLASSES) else f"class_{label_idx}"
            detections.append({
                "class_name": cname,
                "confidence": round(conf, 3),
                "bbox": bbox,
            })

        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))

        annotated = draw_detections(img_cv, detections)
        output_img = add_prompt_banner(annotated, "OWLv2", num_dets, TEXT_CLASSES)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(f"dets={num_dets:>3}  classes={detected_classes[:4]}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "detected_classes": detected_classes,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
        })

    unload_model(model, processor)

    summary = build_summary(per_image, "owlv2-base-patch16-ensemble", "text_prompt_conf0.3",
                            text_prompted=True)
    report = {"summary": summary, "per_image": per_image}
    save_report(report, "text_owlv2_report.json")
    print(f"  Prompt hit rate: {summary.get('prompt_hit_rate', 0):.1%}")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 6: Merged Comparison Grid (3×2)
# ══════════════════════════════════════════════════════════════════════════
GRID_MODELS = [
    (None,                       "Original"),
    ("result_text_yoloe",        "YOLOE Text"),
    ("result_text_yoloworld",    "YOLO-World"),
    ("result_text_groundingdino","Grounding DINO"),
    ("result_text_owlv2",       "OWLv2"),
    ("result_promptfree",        "YOLOE Prompt-Free"),
]


def _make_cell(img, label, cell_w, cell_h, banner_h=32):
    """Resize image to exact cell size (preserving aspect via padding) and add label banner."""
    h, w = img.shape[:2]
    scale = min(cell_w / w, cell_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    y_off = (cell_h - new_h) // 2
    x_off = (cell_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    banner = np.zeros((banner_h, cell_w, 3), dtype=np.uint8)
    cv2.putText(banner, label, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.vstack([banner, canvas])


def build_merged_comparison():
    print(f"\n{'='*80}")
    print("MERGED COMPARISON GRID (3×2)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_merged_comparison"
    result_dir.mkdir(exist_ok=True)

    # Pre-load detection counts from reports
    det_counts = {}
    report_name_map = {
        "result_text_yoloe": "text_yoloe_report.json",
        "result_text_yoloworld": "text_yoloworld_report.json",
        "result_text_groundingdino": "text_groundingdino_report.json",
        "result_text_owlv2": "text_owlv2_report.json",
        "result_promptfree": "promptfree_report.json",
    }
    for folder_name, _ in GRID_MODELS:
        if folder_name is None:
            continue
        det_counts[folder_name] = {}
        rpt_name = report_name_map.get(folder_name)
        if rpt_name and (REPORTS_DIR / rpt_name).exists():
            with open(REPORTS_DIR / rpt_name) as f:
                data = json.load(f)
            for item in data.get("per_image", []):
                s = item["image_name"].replace(".jpg", "")
                det_counts[folder_name][s] = item.get("num_detections", 0)

    BANNER_H = 32
    SEP = 3
    # Cap cell size for very high-res drone images to keep grid manageable
    MAX_CELL_W, MAX_CELL_H = 960, 720

    count = 0
    for idx, img_path in enumerate(image_files, 1):
        stem = img_path.stem

        orig_img = cv2.imread(str(img_path))
        if orig_img is None:
            print(f"  [{idx:02d}/{len(image_files)}] {stem}  SKIP (cannot read)")
            continue

        # Use original dims but cap to MAX to avoid giant composites
        oh, ow = orig_img.shape[:2]
        scale = min(MAX_CELL_W / ow, MAX_CELL_H / oh, 1.0)
        cell_w = int(ow * scale)
        cell_h = int(oh * scale)

        cells = []
        for folder_name, model_label in GRID_MODELS:
            if folder_name is None:
                cell = _make_cell(orig_img, "Original", cell_w, cell_h, BANNER_H)
            else:
                result_path = BASE_DIR / folder_name / f"{stem}.jpg"
                model_img = cv2.imread(str(result_path)) if result_path.exists() else orig_img.copy()
                if model_img is None:
                    model_img = orig_img.copy()
                n_dets = det_counts.get(folder_name, {}).get(stem, "?")
                label = f"{model_label} ({n_dets} dets)"
                cell = _make_cell(model_img, label, cell_w, cell_h, BANNER_H)
            cells.append(cell)

        cell_total_h = cell_h + BANNER_H
        sep_v = np.ones((cell_total_h, SEP, 3), dtype=np.uint8) * 80
        row1 = np.hstack([cells[0], sep_v, cells[1], sep_v, cells[2]])
        row2 = np.hstack([cells[3], sep_v, cells[4], sep_v, cells[5]])
        grid_w = row1.shape[1]
        sep_h = np.ones((SEP, grid_w, 3), dtype=np.uint8) * 80
        grid = np.vstack([row1, sep_h, row2])

        # Top banner with a subset of text prompts (full list is too long)
        prompt_str = "Common Prompts: " + ", ".join(TEXT_CLASSES[:15]) + f" ... (+{len(TEXT_CLASSES)-15} more)"
        max_chars = grid_w // 10
        if len(prompt_str) > max_chars:
            prompt_str = prompt_str[:max_chars - 3] + "..."
        top_banner_h = 40
        top_banner = np.zeros((top_banner_h, grid_w, 3), dtype=np.uint8)
        cv2.putText(top_banner, prompt_str, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        composite = np.vstack([top_banner, grid])

        cv2.imwrite(str(result_dir / f"{stem}.jpg"), composite,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        count += 1
        print(f"  [{idx:02d}/{len(image_files)}] {stem}  saved ({composite.shape[1]}x{composite.shape[0]})")

    print(f"  Saved {count} merged comparison images to: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    total_start = time.time()

    print("=" * 80)
    print("DRONE DATASET EVALUATION — TEXT-PROMPTED MODELS")
    print("=" * 80)
    print(f"Images: {len(image_files)}")
    print(f"Text classes: {len(TEXT_CLASSES)}")
    print(f"Reports directory: {REPORTS_DIR}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    # Test 1: Prompt-Free
    run_prompt_free_test()

    # Test 2: YOLOE Text
    run_yoloe_text_test()

    # Test 3: YOLO-World Text
    run_yoloworld_text_test()

    # Test 4: Grounding DINO Text
    run_groundingdino_text_test()

    # Test 5: OWLv2 Text
    run_owlv2_text_test()

    # Test 6: Merged comparison grid
    build_merged_comparison()

    # ── Final Summary ──────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE")
    print(f"{'='*80}")
    print(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"Reports: {REPORTS_DIR}/")

    reports = sorted(REPORTS_DIR.glob("*.json"))
    print(f"\nGenerated {len(reports)} reports:")
    for r in reports:
        with open(r) as f:
            data = json.load(f)
        s = data.get("summary", {})
        print(f"  {r.name:40s}  dets={s.get('total_detections', '?'):>4}  "
              f"rate={s.get('detection_rate', 0):.1%}  "
              f"avg_ms={s.get('avg_inference_ms', 0):.0f}")

    print(f"\nResult folders in {BASE_DIR}/:")
    for d in sorted(BASE_DIR.iterdir()):
        if d.is_dir() and d.name.startswith("result_"):
            count = len(list(d.glob("*.jpg")))
            print(f"  {d.name:40s}  {count} images")


if __name__ == "__main__":
    main()
