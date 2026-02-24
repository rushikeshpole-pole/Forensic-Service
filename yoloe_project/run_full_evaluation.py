"""
Comprehensive Model Evaluation on YOLOE Test Images
=====================================================
Runs 7 detection tests across multiple models and modes on 36 test images.
Saves annotated result images and JSON reports with timing/resource/accuracy metrics.

Tests:
  1. YOLOE Visual Prompt (conf=0.2)    → result_visual_conf02/
  2. YOLOE Visual Prompt (conf=0.001)  → result_visual_conf0001/
  3. YOLOE Prompt-Free   (conf=0.3)    → result_promptfree_conf02/
  4. YOLOE Text Prompt   (conf=0.3)    → result_text_yoloe/
  5. YOLO-World Text     (conf=0.3)    → result_text_yoloworld/
  6. Grounding DINO Text (conf=0.3)    → result_text_groundingdino/
  7. OWLv2 Text          (conf=0.3)    → result_text_owlv2/
  8. Merged comparison   (3x2 grid)    → result_merged_comparison/
  9. Visual self-prompt   (auto crop)  → result_visual_self_prompt/

Usage:
  python run_full_evaluation.py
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
BASE_DIR = SCRIPT_DIR / "YOLOE_TEST_IMAGES"
CROP_DIR = BASE_DIR / "Crop_test"
TARGET_DIR = BASE_DIR / "test_image"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# ── Per-image text prompts (mapped by last 4 digits of filename) ──────────
IMAGE_TEXT_PROMPTS = {
    "0001": ["car", "truck", "tyre", "meter", "tree", "mirror"],
    "0016": ["bat", "helmet", "shoes", "belt", "gloves"],
    "0019": ["cow", "trees"],
    "0057": ["bat", "tshirt", "ball", "shoes", "pant"],
    "0069": ["woman", "man", "glass", "bottle", "computer", "wine"],
    "0080": ["zebra", "grass"],
    "0090": ["cow", "trees", "house"],
    "0106": ["owl", "stand"],
    "0108": ["tram", "bridge", "fence"],
    "0128": ["elephant", "tree"],
    "0251": ["skating", "waves"],
    "0275": ["clothes", "chair", "plant", "mirror"],
    "0318": ["car", "bike", "woman", "children"],
    "0549": ["pipe", "tree", "house", "fire hydrant"],
    "0809": ["helmet", "window"],
    "0851": ["cat", "dog", "jar"],
    "0870": ["giraffe", "sun"],
    "0979": ["bike", "tree"],
    "1124": ["traffic light", "building"],
    "1127": ["car", "pole", "traffic light"],
    "1194": ["bed", "chair", "table"],
    "1198": ["cactus plant", "bottle", "utensil", "basket"],
    "1242": ["bottle", "wash basin"],
    "1357": ["television", "man", "bottle"],
    "1367": ["skate", "tshirt"],
    "1492": ["bike", "helmet", "shoes", "lights", "meter"],
    "1494": ["green truck", "pole"],
    "1650": ["woman", "man", "laptop", "mobile"],
    "1657": ["wash basin", "mirror"],
    "1956": ["bowl", "cake", "tshirt", "knife", "pancake"],
    "2032": ["bat", "helmet", "blue board"],
    "2343": ["kite", "girl", "bag", "mountain"],
    "2439": ["chilly", "burger", "tomato", "glass", "spoon"],
    "2488": ["pink umbrella", "tree", "shoes"],
    "2954": ["bicycle", "helmet"],
    "3367": ["chair", "clock", "bed", "table"],
}


def get_stem_key(stem):
    """Extract last 4 significant digits from stem like '000000000057' -> '0057'."""
    num = str(int(stem))  # strip leading zeros: '000000000057' -> '57'
    return num.zfill(4)   # pad back to 4: '57' -> '0057'


def get_text_classes(stem):
    """Get text prompt classes for a given image stem."""
    key = get_stem_key(stem)
    return IMAGE_TEXT_PROMPTS.get(key, [])


# ── Gather test image / crop pairs ────────────────────────────────────────
target_files = sorted(TARGET_DIR.glob("*.jpg"))
crop_map = {p.stem: p for p in CROP_DIR.glob("*.png")}
print(f"Found {len(target_files)} test images, {len(crop_map)} reference crops.\n")


# ── Helper: side-by-side image ────────────────────────────────────────────
def make_side_by_side(ref_img, plotted, banner_left_text, banner_right_text):
    """Create side-by-side: reference (left) | result (right) with banners."""
    target_h, target_w = plotted.shape[:2]

    if ref_img is not None:
        scale = target_h / ref_img.shape[0]
        ref_resized = cv2.resize(ref_img, (int(ref_img.shape[1] * scale), target_h))

        banner_h = 32
        ref_banner = np.zeros((banner_h, ref_resized.shape[1], 3), dtype=np.uint8)
        cv2.putText(ref_banner, banner_left_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        result_banner = np.zeros((banner_h, target_w, 3), dtype=np.uint8)
        cv2.putText(result_banner, banner_right_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        left = np.vstack([ref_banner, ref_resized])
        right = np.vstack([result_banner, plotted])

        max_h = max(left.shape[0], right.shape[0])
        if left.shape[0] < max_h:
            pad = np.zeros((max_h - left.shape[0], left.shape[1], 3), dtype=np.uint8)
            left = np.vstack([left, pad])
        if right.shape[0] < max_h:
            pad = np.zeros((max_h - right.shape[0], right.shape[1], 3), dtype=np.uint8)
            right = np.vstack([right, pad])

        sep = np.ones((max_h, 3, 3), dtype=np.uint8) * 128
        return np.hstack([left, sep, right])
    else:
        banner_h = 32
        result_banner = np.zeros((banner_h, target_w, 3), dtype=np.uint8)
        cv2.putText(result_banner, banner_right_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        return np.vstack([result_banner, plotted])


def draw_detections(img, detections):
    """Draw bounding boxes and labels on image (for non-ultralytics models)."""
    annotated = img.copy()
    colors = [
        (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    ]
    for i, det in enumerate(detections):
        color = colors[i % len(colors)]
        bx = det["bbox"]
        cv2.rectangle(annotated, (bx[0], bx[1]), (bx[2], bx[3]), color, 2)
        lbl_text = f"{det['class_name']} {det['confidence']:.2f}"
        # Background for text
        (tw, th), _ = cv2.getTextSize(lbl_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(bx[1] - 6, th + 4)
        cv2.rectangle(annotated, (bx[0], ty - th - 4), (bx[0] + tw + 4, ty + 2), color, -1)
        cv2.putText(annotated, lbl_text, (bx[0] + 2, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return annotated


def add_prompt_banner(img, model_label, num_dets, text_classes=None):
    """Add a top banner with model name, detection count, and text prompts."""
    h, w = img.shape[:2]
    # Line 1: model + detection count
    line1 = f"{model_label}: {num_dets} detection(s)"
    banner_h = 32
    if text_classes:
        # Line 2: text prompts
        prompt_str = "Prompts: " + ", ".join(text_classes)
        # Truncate if too long for image width
        max_chars = w // 8  # rough estimate
        if len(prompt_str) > max_chars:
            prompt_str = prompt_str[:max_chars - 3] + "..."
        banner_h = 58  # two lines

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
    """Get current GPU memory allocated in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 * 1024)
    return 0.0


def reset_gpu_peak():
    """Reset peak GPU memory tracker."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_peak_mb():
    """Get peak GPU memory in MB since last reset."""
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
    """Save JSON report to reports directory."""
    path = REPORTS_DIR / filename
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved: {path}")


def build_summary(per_image_results, model_name, test_type, text_prompted=False):
    """Build summary section from per-image results."""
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
        total_prompted = 0
        total_hit = 0
        for r in per_image_results:
            if "prompted_classes" in r:
                prompted = set(r["prompted_classes"])
                detected = set(d["class_name"] for d in r["detections"])
                total_prompted += len(prompted)
                hits = len(prompted & detected)
                total_hit += hits
        summary["total_prompted_classes"] = total_prompted
        summary["total_prompted_hits"] = total_hit
        summary["prompt_hit_rate"] = round(total_hit / total_prompted, 3) if total_prompted > 0 else 0

    return summary


# ══════════════════════════════════════════════════════════════════════════
# TEST 1 & 2: YOLOE Visual Prompt
# ══════════════════════════════════════════════════════════════════════════
def run_visual_prompt_test(conf_threshold, result_folder_name, report_name):
    """Run YOLOE visual prompt detection on all image/crop pairs."""
    print(f"\n{'='*80}")
    print(f"YOLOE VISUAL PROMPT (conf={conf_threshold})")
    print(f"{'='*80}")

    result_dir = BASE_DIR / result_folder_name
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    model_path = SCRIPT_DIR / "yoloe-11s-seg.pt"
    print(f"Loading YOLOE model from {model_path} ...")
    reset_gpu_peak()
    model = YOLOE(str(model_path))
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        crop_path = crop_map.get(stem)
        print(f"  [{idx:02d}/{len(target_files)}] {stem}  ", end="", flush=True)

        if not crop_path or not crop_path.exists():
            print("SKIP (no matching crop)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_crop",
            })
            continue

        ref_img = cv2.imread(str(crop_path))
        if ref_img is None:
            print("SKIP (cannot read crop)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "error_reading_crop",
            })
            continue

        h, w = ref_img.shape[:2]
        visual_prompts = dict(
            bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
            cls=np.array([0], dtype=np.int32),
        )

        t0 = time.time()
        preds = model.predict(
            source=str(target_path),
            refer_image=str(crop_path),
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor,
            save=False,
            verbose=False,
            conf=conf_threshold,
        )
        elapsed_ms = (time.time() - t0) * 1000

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        max_conf = max((d["confidence"] for d in detections), default=0.0)

        # Save annotated image
        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        banner_right = f"VISUAL: {num_dets} det(s), max conf {max_conf:.1%}"
        combined = make_side_by_side(ref_img, plotted, "REFERENCE (crop)", banner_right)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), combined)

        status = "DETECTED" if num_dets > 0 else "MISSED"
        print(f"{status:>8}  dets={num_dets}  max_conf={max_conf:.3f}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "num_detections": num_dets,
            "detections": detections,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
            "status": status.lower(),
        })

    # Cleanup
    unload_model(model)

    summary = build_summary(per_image, "yoloe-11s-seg.pt", f"visual_prompt_conf{conf_threshold}")
    report = {"summary": summary, "per_image": per_image}
    save_report(report, report_name)

    detected = sum(1 for r in per_image if r["num_detections"] > 0)
    print(f"  Detection rate: {detected}/{len(per_image)} ({detected/len(per_image)*100:.1f}%)")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 3: YOLOE Prompt-Free
# ══════════════════════════════════════════════════════════════════════════
def run_prompt_free_test():
    """Run YOLOE prompt-free detection on all test images."""
    print(f"\n{'='*80}")
    print("YOLOE PROMPT-FREE (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_promptfree_conf02"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOE

    model_path = SCRIPT_DIR / "yoloe-11s-seg-pf.pt"
    print(f"Loading YOLOE prompt-free model from {model_path} ...")
    reset_gpu_peak()
    model = YOLOE(str(model_path))
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        print(f"  [{idx:02d}/{len(target_files)}] {stem}  ", end="", flush=True)

        t0 = time.time()
        preds = model.predict(
            source=str(target_path),
            save=False,
            verbose=False,
            conf=0.3,
        )
        elapsed_ms = (time.time() - t0) * 1000

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        unique_classes = sorted(set(d["class_name"] for d in detections))

        # Save annotated image — target only, no reference crop
        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        output_img = add_prompt_banner(plotted, "YOLOE Prompt-Free", num_dets)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img)

        cls_str = ", ".join(unique_classes[:4])
        if len(unique_classes) > 4:
            cls_str += f" +{len(unique_classes)-4}"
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
    save_report(report, "promptfree_conf02_report.json")

    total_dets = sum(r["num_detections"] for r in per_image)
    print(f"  Total detections: {total_dets}, Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 4: YOLOE Text Prompt
# ══════════════════════════════════════════════════════════════════════════
def run_yoloe_text_test():
    """Run YOLOE text prompt detection with per-image class lists."""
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
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        text_classes = get_text_classes(stem)
        print(f"  [{idx:02d}/{len(target_files)}] {stem} prompts={text_classes}  ", end="", flush=True)

        if not text_classes:
            print("SKIP (no prompts)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "prompted_classes": [],
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_prompts",
            })
            continue

        # YOLOE text prompt: set class names then predict
        model.set_classes(text_classes)

        t0 = time.time()
        preds = model.predict(
            source=str(target_path),
            save=False,
            verbose=False,
            conf=0.3,
        )
        elapsed_ms = (time.time() - t0) * 1000

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))
        prompted_set = set(text_classes)
        hit_classes = prompted_set & set(detected_classes)

        # Save annotated image — target only with text prompt label, no reference crop
        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        output_img = add_prompt_banner(plotted, "YOLOE Text", num_dets, text_classes)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img)

        print(f"dets={num_dets}  hit={len(hit_classes)}/{len(text_classes)}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "prompted_classes": text_classes,
            "detected_classes": detected_classes,
            "hit_classes": sorted(hit_classes),
            "num_detections": num_dets,
            "detections": detections,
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
# TEST 5: YOLO-World Text
# ══════════════════════════════════════════════════════════════════════════
def run_yoloworld_text_test():
    """Run YOLO-World text prompt detection."""
    print(f"\n{'='*80}")
    print("YOLO-WORLD TEXT PROMPT (conf=0.3)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_text_yoloworld"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOWorld

    # Gather all unique classes upfront — calling set_classes() repeatedly
    # causes a CLIP device mismatch (CPU tokens vs CUDA embeddings after
    # the first predict moves the model to GPU). Set once with the union.
    all_classes = sorted(set(
        c for classes in IMAGE_TEXT_PROMPTS.values() for c in classes
    ))
    print(f"  All unique classes ({len(all_classes)}): {all_classes[:10]}...")

    model_path = "yolov8l-worldv2.pt"
    print(f"Loading YOLO-World model ({model_path}) ...")
    reset_gpu_peak()
    model = YOLOWorld(model_path)
    model.set_classes(all_classes)
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        text_classes = get_text_classes(stem)
        print(f"  [{idx:02d}/{len(target_files)}] {stem} prompts={text_classes}  ", end="", flush=True)

        if not text_classes:
            print("SKIP (no prompts)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "prompted_classes": [],
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_prompts",
            })
            continue

        t0 = time.time()
        results = model.predict(
            source=str(target_path),
            save=False,
            verbose=False,
            conf=0.3,
        )
        elapsed_ms = (time.time() - t0) * 1000

        # Extract all detections, then filter to only this image's prompted classes
        all_detections = extract_ultralytics_detections(results[0])
        prompted_lower = set(c.lower() for c in text_classes)
        detections = [d for d in all_detections
                      if d["class_name"].lower() in prompted_lower]
        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))
        prompted_set = set(text_classes)
        hit_classes = prompted_set & set(detected_classes)

        # Draw only the filtered detections — target only with prompt label
        img_cv = cv2.imread(str(target_path))
        annotated = draw_detections(img_cv, detections)
        output_img = add_prompt_banner(annotated, "YOLO-World", num_dets, text_classes)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img)

        print(f"dets={num_dets}  hit={len(hit_classes)}/{len(text_classes)}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "prompted_classes": text_classes,
            "detected_classes": detected_classes,
            "hit_classes": sorted(hit_classes),
            "num_detections": num_dets,
            "detections": detections,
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
# TEST 6: Grounding DINO Text
# ══════════════════════════════════════════════════════════════════════════
def run_groundingdino_text_test():
    """Run Grounding DINO text prompt detection."""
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

    # Download checkpoint if needed
    ckpt_path = str(SCRIPT_DIR / ckpt_name)
    if not Path(ckpt_path).exists():
        print(f"Downloading GroundingDINO checkpoint...")
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(
            repo_id="ShilongLiu/GroundingDINO",
            filename=ckpt_name,
        )

    print(f"Loading Grounding DINO model ...")
    reset_gpu_peak()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gdino_load(config_path, ckpt_path, device="cpu")
    model = model.to(device)
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        text_classes = get_text_classes(stem)
        print(f"  [{idx:02d}/{len(target_files)}] {stem} prompts={text_classes}  ", end="", flush=True)

        if not text_classes:
            print("SKIP (no prompts)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "prompted_classes": [],
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_prompts",
            })
            continue

        img = cv2.imread(str(target_path))
        h, w = img.shape[:2]
        caption = ". ".join(text_classes) + "."
        _, image_tensor = gdino_load_image(str(target_path))

        t0 = time.time()
        boxes, logits, phrases = gdino_predict(
            model=model,
            image=image_tensor,
            caption=caption,
            box_threshold=0.3,
            text_threshold=0.3,
            device=device,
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
        prompted_set = set(c.lower() for c in text_classes)
        detected_lower = set(c.lower() for c in detected_classes)
        hit_classes = prompted_set & detected_lower

        # Draw annotations — target only with prompt label, no reference crop
        annotated = draw_detections(img, detections)
        output_img = add_prompt_banner(annotated, "Grounding DINO", num_dets, text_classes)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img)

        print(f"dets={num_dets}  hit={len(hit_classes)}/{len(text_classes)}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "prompted_classes": text_classes,
            "detected_classes": detected_classes,
            "hit_classes": sorted(hit_classes),
            "num_detections": num_dets,
            "detections": detections,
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
# TEST 7: OWLv2 Text
# ══════════════════════════════════════════════════════════════════════════
def run_owlv2_text_test():
    """Run OWLv2 text prompt detection."""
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
    model = Owlv2ForObjectDetection.from_pretrained(
        model_id, torch_dtype=dtype
    ).to(device)
    model.eval()
    print("Model loaded.\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        text_classes = get_text_classes(stem)
        print(f"  [{idx:02d}/{len(target_files)}] {stem} prompts={text_classes}  ", end="", flush=True)

        if not text_classes:
            print("SKIP (no prompts)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "prompted_classes": [],
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_prompts",
            })
            continue

        pil_img = Image.open(str(target_path)).convert("RGB")
        img_cv = cv2.imread(str(target_path))
        h, w = img_cv.shape[:2]
        texts = [text_classes]  # OWLv2 expects list of list

        inputs = processor(text=texts, images=pil_img, return_tensors="pt").to(device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model(**inputs)
        elapsed_ms = (time.time() - t0) * 1000

        target_sizes = torch.tensor([pil_img.size[::-1]]).to(device)
        post_proc = getattr(processor, 'post_process_object_detection', None) \
            or processor.image_processor.post_process_object_detection
        results = post_proc(
            outputs=outputs, target_sizes=target_sizes, threshold=0.3
        )[0]

        detections = []
        for score, label_id, box in zip(results["scores"], results["labels"], results["boxes"]):
            conf = float(score)
            bbox = [int(b) for b in box.tolist()]
            label_idx = int(label_id)
            cname = text_classes[label_idx] if label_idx < len(text_classes) else f"class_{label_idx}"
            detections.append({
                "class_name": cname,
                "confidence": round(conf, 3),
                "bbox": bbox,
            })

        num_dets = len(detections)
        detected_classes = sorted(set(d["class_name"] for d in detections))
        prompted_set = set(text_classes)
        hit_classes = prompted_set & set(detected_classes)

        # Draw annotations — target only with prompt label, no reference crop
        annotated = draw_detections(img_cv, detections)
        output_img = add_prompt_banner(annotated, "OWLv2", num_dets, text_classes)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), output_img)

        print(f"dets={num_dets}  hit={len(hit_classes)}/{len(text_classes)}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "prompted_classes": text_classes,
            "detected_classes": detected_classes,
            "hit_classes": sorted(hit_classes),
            "num_detections": num_dets,
            "detections": detections,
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
# TEST 8: Merged Comparison Grid (3×2)
# ══════════════════════════════════════════════════════════════════════════

# Map: result folder name → label used in grid cell
GRID_MODELS = [
    # Row 1
    (None,                       "Original"),
    ("result_text_yoloe",        "YOLOE Text"),
    ("result_text_yoloworld",    "YOLO-World"),
    # Row 2
    ("result_text_groundingdino","Grounding DINO"),
    ("result_text_owlv2",       "OWLv2"),
    ("result_promptfree_conf02", "YOLOE Prompt-Free"),
]


def _make_cell(img, label, cell_w, cell_h, banner_h=32):
    """Resize image to exact cell size (preserving aspect via padding) and add label banner."""
    h, w = img.shape[:2]
    # Scale to fit within cell_w x cell_h, preserving aspect ratio
    scale = min(cell_w / w, cell_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    # Pad to exact cell size (center the image)
    canvas = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
    y_off = (cell_h - new_h) // 2
    x_off = (cell_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    # Add label banner
    banner = np.zeros((banner_h, cell_w, 3), dtype=np.uint8)
    cv2.putText(banner, label, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return np.vstack([banner, canvas])


def build_merged_comparison():
    """Build 3×2 grid composite images from existing model results (full resolution)."""
    print(f"\n{'='*80}")
    print("MERGED COMPARISON GRID (3×2)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_merged_comparison"
    result_dir.mkdir(exist_ok=True)

    # Pre-load detection counts from reports for labelling
    det_counts = {}  # {folder_name: {stem: count}}
    report_name_map = {
        "result_text_yoloe": "text_yoloe_report.json",
        "result_text_yoloworld": "text_yoloworld_report.json",
        "result_text_groundingdino": "text_groundingdino_report.json",
        "result_text_owlv2": "text_owlv2_report.json",
        "result_promptfree_conf02": "promptfree_conf02_report.json",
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

    BANNER_H = 32   # per-cell label height
    SEP = 3         # separator thickness

    count = 0
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        text_classes = get_text_classes(stem)

        # Load original image to determine cell size
        orig_img = cv2.imread(str(target_path))
        if orig_img is None:
            print(f"  [{idx:02d}/{len(target_files)}] {stem}  SKIP (cannot read)")
            continue

        # Use the original image dimensions as cell size — no downscaling
        cell_w, cell_h = orig_img.shape[1], orig_img.shape[0]

        cells = []
        for folder_name, model_label in GRID_MODELS:
            if folder_name is None:
                # Original image — no detections, use directly
                label = "Original"
                cell = _make_cell(orig_img, label, cell_w, cell_h, BANNER_H)
            else:
                # Load annotated result from the model's folder
                result_path = BASE_DIR / folder_name / f"{stem}.jpg"
                if result_path.exists():
                    model_img = cv2.imread(str(result_path))
                    if model_img is None:
                        model_img = orig_img.copy()
                else:
                    model_img = orig_img.copy()

                n_dets = det_counts.get(folder_name, {}).get(stem, "?")
                label = f"{model_label} ({n_dets} dets)"
                cell = _make_cell(model_img, label, cell_w, cell_h, BANNER_H)

            cells.append(cell)

        # Build 3×2 grid
        cell_total_h = cell_h + BANNER_H
        sep_v = np.ones((cell_total_h, SEP, 3), dtype=np.uint8) * 80
        row1 = np.hstack([cells[0], sep_v, cells[1], sep_v, cells[2]])
        row2 = np.hstack([cells[3], sep_v, cells[4], sep_v, cells[5]])
        grid_w = row1.shape[1]
        sep_h = np.ones((SEP, grid_w, 3), dtype=np.uint8) * 80
        grid = np.vstack([row1, sep_h, row2])

        # Common text prompt banner at the very top
        if text_classes:
            prompt_str = "Text Prompts: " + ", ".join(text_classes)
        else:
            prompt_str = "Text Prompts: (none)"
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
        print(f"  [{idx:02d}/{len(target_files)}] {stem}  saved ({composite.shape[1]}x{composite.shape[0]})")

    print(f"  Saved {count} merged comparison images to: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# TEST 9: YOLOE Visual Self-Prompt (auto-crop from prompt-free)
# ══════════════════════════════════════════════════════════════════════════
def run_visual_self_prompt_test():
    """
    For each image:
    1. Run YOLOE prompt-free → get all detections
    2. Take the highest-confidence detection → crop from target image
    3. Use that crop as visual prompt to run YOLOE visual prompt on same image
    4. Save side-by-side result (auto-crop | visual prompt detections)
    """
    print(f"\n{'='*80}")
    print("YOLOE VISUAL SELF-PROMPT (auto-crop from prompt-free)")
    print(f"{'='*80}")

    result_dir = BASE_DIR / "result_visual_self_prompt"
    result_dir.mkdir(exist_ok=True)

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    # ── Step 1: Run prompt-free to get best crop per image ────────────
    pf_model_path = SCRIPT_DIR / "yoloe-11s-seg-pf.pt"
    print(f"Loading YOLOE prompt-free model from {pf_model_path} ...")
    reset_gpu_peak()
    pf_model = YOLOE(str(pf_model_path))
    print("Model loaded. Running prompt-free to find best crops...\n")

    best_crops = {}  # stem → {"crop": np.array, "class_name": str, "confidence": float, "bbox": list}
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        print(f"  [PF {idx:02d}/{len(target_files)}] {stem}  ", end="", flush=True)

        preds = pf_model.predict(
            source=str(target_path),
            save=False,
            verbose=False,
            conf=0.3,
        )
        result = preds[0]
        detections = extract_ultralytics_detections(result)

        if not detections:
            print("no detections → skip")
            continue

        # Pick highest confidence detection
        best = max(detections, key=lambda d: d["confidence"])
        bbox = best["bbox"]  # [x1, y1, x2, y2]

        img = cv2.imread(str(target_path))
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if (x2 - x1) < 10 or (y2 - y1) < 10:
            print(f"crop too small ({x2-x1}x{y2-y1}) → skip")
            continue

        crop = img[y1:y2, x1:x2].copy()
        best_crops[stem] = {
            "crop": crop,
            "class_name": best["class_name"],
            "confidence": best["confidence"],
            "bbox": [x1, y1, x2, y2],
        }
        print(f"best={best['class_name']} conf={best['confidence']:.3f} "
              f"bbox=[{x1},{y1},{x2},{y2}]")

    unload_model(pf_model)
    print(f"\n  Got crops for {len(best_crops)}/{len(target_files)} images.")

    # ── Step 2: Run visual prompt using auto-crops ────────────────────
    vp_model_path = SCRIPT_DIR / "yoloe-11s-seg.pt"
    print(f"\nLoading YOLOE visual-prompt model from {vp_model_path} ...")
    reset_gpu_peak()
    vp_model = YOLOE(str(vp_model_path))
    print("Model loaded. Running visual prompt with auto-crops...\n")

    per_image = []
    for idx, target_path in enumerate(target_files, 1):
        stem = target_path.stem
        print(f"  [VP {idx:02d}/{len(target_files)}] {stem}  ", end="", flush=True)

        if stem not in best_crops:
            print("SKIP (no auto-crop)")
            per_image.append({
                "image_name": f"{stem}.jpg",
                "num_detections": 0,
                "detections": [],
                "inference_time_ms": 0,
                "gpu_memory_mb": 0,
                "status": "skipped_no_crop",
                "auto_crop_class": None,
            })
            continue

        crop_info = best_crops[stem]
        ref_crop = crop_info["crop"]
        crop_h, crop_w = ref_crop.shape[:2]

        visual_prompts = dict(
            bboxes=np.array([[0, 0, crop_w, crop_h]], dtype=np.float32),
            cls=np.array([0], dtype=np.int32),
        )

        # Save crop to a temp file for the model
        crop_tmp_path = result_dir / f"_tmp_crop_{stem}.png"
        cv2.imwrite(str(crop_tmp_path), ref_crop)

        t0 = time.time()
        preds = vp_model.predict(
            source=str(target_path),
            refer_image=str(crop_tmp_path),
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor,
            save=False,
            verbose=False,
            conf=0.2,
        )
        elapsed_ms = (time.time() - t0) * 1000

        # Remove temp crop file
        crop_tmp_path.unlink(missing_ok=True)

        result = preds[0]
        detections = extract_ultralytics_detections(result)
        num_dets = len(detections)
        max_conf = max((d["confidence"] for d in detections), default=0.0)

        # Save annotated image — side-by-side (auto-crop | result)
        plotted = result.plot(labels=True, boxes=True, masks=False, conf=True,
                             font_size=0.5, line_width=2)
        banner_left = f"Auto-crop: {crop_info['class_name']} ({crop_info['confidence']:.2f})"
        banner_right = f"Self-Prompt: {num_dets} det(s), max conf {max_conf:.1%}"
        combined = make_side_by_side(ref_crop, plotted, banner_left, banner_right)
        cv2.imwrite(str(result_dir / f"{stem}.jpg"), combined)

        status = "DETECTED" if num_dets > 0 else "MISSED"
        print(f"{status:>8}  crop={crop_info['class_name']}  dets={num_dets}  "
              f"max_conf={max_conf:.3f}  time={elapsed_ms:.0f}ms")

        per_image.append({
            "image_name": f"{stem}.jpg",
            "auto_crop_class": crop_info["class_name"],
            "auto_crop_confidence": crop_info["confidence"],
            "auto_crop_bbox": crop_info["bbox"],
            "num_detections": num_dets,
            "detections": detections,
            "inference_time_ms": round(elapsed_ms, 1),
            "gpu_memory_mb": round(get_gpu_memory_mb(), 1),
            "status": status.lower(),
        })

    unload_model(vp_model)

    summary = build_summary(per_image, "yoloe-11s-seg.pt", "visual_self_prompt_conf0.2")
    # Add self-prompt-specific metrics
    crops_used = sum(1 for r in per_image if r.get("auto_crop_class"))
    re_detected = sum(1 for r in per_image if r.get("num_detections", 0) > 0 and r.get("auto_crop_class"))
    summary["crops_used"] = crops_used
    summary["re_detection_rate"] = round(re_detected / crops_used, 3) if crops_used > 0 else 0

    report = {"summary": summary, "per_image": per_image}
    save_report(report, "visual_self_prompt_report.json")

    print(f"  Re-detection rate: {re_detected}/{crops_used} ({re_detected/crops_used*100:.1f}%)" if crops_used > 0 else "  No crops available")
    print(f"  Results in: {result_dir}/")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    total_start = time.time()

    print("=" * 80)
    print("COMPREHENSIVE MODEL EVALUATION ON YOLOE TEST IMAGES")
    print("=" * 80)
    print(f"Test images: {len(target_files)}")
    print(f"Reference crops: {len(crop_map)}")
    print(f"Reports directory: {REPORTS_DIR}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    # Test 1: YOLOE Visual Prompt conf=0.2
    run_visual_prompt_test(0.2, "result_visual_conf02", "visual_conf02_report.json")

    # Test 2: YOLOE Visual Prompt conf=0.001
    run_visual_prompt_test(0.001, "result_visual_conf0001", "visual_conf0001_report.json")

    # Test 3: YOLOE Prompt-Free conf=0.3
    run_prompt_free_test()

    # Test 4: YOLOE Text Prompt
    run_yoloe_text_test()

    # Test 5: YOLO-World Text
    run_yoloworld_text_test()

    # Test 6: Grounding DINO Text
    run_groundingdino_text_test()

    # Test 7: OWLv2 Text
    run_owlv2_text_test()

    # Test 8: Merged comparison grid (reads from existing result folders)
    build_merged_comparison()

    # Test 9: Visual self-prompt (auto-crop from prompt-free)
    run_visual_self_prompt_test()

    # ── Final Summary ──────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'='*80}")
    print("ALL TESTS COMPLETE")
    print(f"{'='*80}")
    print(f"Total time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")
    print(f"Reports: {REPORTS_DIR}/")

    # List all reports
    reports = sorted(REPORTS_DIR.glob("*.json"))
    print(f"\nGenerated {len(reports)} reports:")
    for r in reports:
        with open(r) as f:
            data = json.load(f)
        s = data.get("summary", {})
        print(f"  {r.name:40s}  dets={s.get('total_detections', '?'):>4}  "
              f"rate={s.get('detection_rate', 0):.1%}  "
              f"avg_ms={s.get('avg_inference_ms', 0):.0f}")

    # List all result folders
    print(f"\nResult folders in {BASE_DIR}/:")
    for d in sorted(BASE_DIR.iterdir()):
        if d.is_dir() and d.name.startswith("result_"):
            count = len(list(d.glob("*.jpg")))
            print(f"  {d.name:40s}  {count} images")


if __name__ == "__main__":
    main()
