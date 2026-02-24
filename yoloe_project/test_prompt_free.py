"""
YOLOE Prompt-Free Detection Test
=================================
Runs prompt-free detection (4,585 built-in classes) on all test images.
Saves annotated result images with bounding boxes and class labels.

Output: YOLOE_TEST_IMAGES/result_image_promptfree/
"""

import time
import cv2
import numpy as np
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent / "YOLOE_TEST_IMAGES"
CROP_DIR = BASE_DIR / "Crop_test"
TARGET_DIR = BASE_DIR / "test_image"
RESULT_DIR = BASE_DIR / "result_image_promptfree"
RESULT_DIR.mkdir(exist_ok=True)

# ── Load YOLOE prompt-free model ─────────────────────────────────────
from ultralytics import YOLOE

MODEL_PATH = Path(__file__).parent / "yoloe-11s-seg-pf.pt"
print(f"Loading YOLOE prompt-free model from {MODEL_PATH} ...")
model = YOLOE(str(MODEL_PATH))
print("Model loaded.\n")

CONF_THRESHOLD = 0.25

# ── Gather test images (same set as visual prompt test) ──────────────
target_files = sorted(TARGET_DIR.glob("*.jpg"))
# Also load matching crops for side-by-side display
crop_map = {p.stem: p for p in CROP_DIR.glob("*.png")}

print(f"Found {len(target_files)} test images.\n")
print("=" * 80)

# ── Run prompt-free detection ────────────────────────────────────────
results_summary = []

for idx, target_path in enumerate(target_files, 1):
    stem = target_path.stem
    print(f"[{idx:02d}/{len(target_files)}] {stem}  ", end="", flush=True)

    # Run inference
    t0 = time.time()
    preds = model.predict(
        source=str(target_path),
        save=False,
        verbose=False,
        conf=CONF_THRESHOLD,
    )
    elapsed = time.time() - t0

    result = preds[0]
    num_detections = len(result.boxes)

    # Extract class names and confidences
    det_info = []
    for box in result.boxes:
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        names = result.names
        if isinstance(names, dict):
            class_name = names.get(class_id, f"class_{class_id}")
        elif isinstance(names, list) and class_id < len(names):
            class_name = names[class_id]
        else:
            class_name = f"class_{class_id}"
        det_info.append((class_name, conf))

    det_info.sort(key=lambda x: x[1], reverse=True)
    max_conf = det_info[0][1] if det_info else 0.0
    unique_classes = sorted(set(d[0] for d in det_info))

    # ── Draw result image with bounding boxes ────────────────────────
    plotted = result.plot(
        labels=True,
        boxes=True,
        masks=False,
        conf=True,
        font_size=0.5,
        line_width=2,
    )

    # ── Create side-by-side with reference crop if available ─────────
    crop_path = crop_map.get(stem)
    if crop_path:
        ref_img = cv2.imread(str(crop_path))
        target_h, target_w = plotted.shape[:2]

        # Resize reference to match target height
        scale = target_h / ref_img.shape[0]
        ref_resized = cv2.resize(ref_img, (int(ref_img.shape[1] * scale), target_h))

        # Banners
        banner_h = 32
        ref_banner = np.zeros((banner_h, ref_resized.shape[1], 3), dtype=np.uint8)
        cv2.putText(ref_banner, "REFERENCE (crop)", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        result_banner = np.zeros((banner_h, target_w, 3), dtype=np.uint8)
        det_text = f"PROMPT-FREE: {num_detections} det(s), classes: {', '.join(unique_classes[:4])}"
        if len(unique_classes) > 4:
            det_text += f" +{len(unique_classes)-4} more"
        cv2.putText(result_banner, det_text, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0) if num_detections > 0 else (0, 0, 255), 2)

        left = np.vstack([ref_banner, ref_resized])
        right = np.vstack([result_banner, plotted])

        # Pad shorter column
        max_h = max(left.shape[0], right.shape[0])
        if left.shape[0] < max_h:
            pad = np.zeros((max_h - left.shape[0], left.shape[1], 3), dtype=np.uint8)
            left = np.vstack([left, pad])
        if right.shape[0] < max_h:
            pad = np.zeros((max_h - right.shape[0], right.shape[1], 3), dtype=np.uint8)
            right = np.vstack([right, pad])

        sep = np.ones((max_h, 3, 3), dtype=np.uint8) * 128
        combined = np.hstack([left, sep, right])
    else:
        combined = plotted

    # Save
    out_path = RESULT_DIR / f"{stem}.jpg"
    cv2.imwrite(str(out_path), combined)

    classes_str = ", ".join(unique_classes[:5])
    if len(unique_classes) > 5:
        classes_str += f" +{len(unique_classes)-5}"
    print(f"detections={num_detections:>3}  max_conf={max_conf:.3f}  time={elapsed:.2f}s  classes=[{classes_str}]")

    results_summary.append({
        'stem': stem,
        'num_detections': num_detections,
        'max_conf': max_conf,
        'classes': unique_classes,
        'all_dets': det_info,
    })

# ── Print summary ────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("PROMPT-FREE DETECTION SUMMARY")
print("=" * 80)

total = len(results_summary)
detected = sum(1 for r in results_summary if r['num_detections'] > 0)
missed = total - detected
total_dets = sum(r['num_detections'] for r in results_summary)
all_confs = [r['max_conf'] for r in results_summary if r['num_detections'] > 0]
all_classes = set()
for r in results_summary:
    all_classes.update(r['classes'])

print(f"Total images tested:      {total}")
print(f"Images with detections:   {detected}  ({detected/total*100:.1f}%)")
print(f"Images with 0 detections: {missed}  ({missed/total*100:.1f}%)")
print(f"Total detections:         {total_dets}")
print(f"Avg detections/image:     {total_dets/total:.1f}")
if all_confs:
    print(f"Avg max confidence:       {np.mean(all_confs):.3f}")
    print(f"Min max confidence:       {min(all_confs):.3f}")
    print(f"Max max confidence:       {max(all_confs):.3f}")
print(f"Unique classes found:     {len(all_classes)}")
print(f"Confidence threshold:     {CONF_THRESHOLD}")
print(f"\nAll classes detected: {sorted(all_classes)}")
print(f"\nResults saved to: {RESULT_DIR}/")

# ── Per-image breakdown ──────────────────────────────────────────────
print("\n" + "-" * 80)
print("PER-IMAGE BREAKDOWN")
print("-" * 80)
for r in results_summary:
    top_dets = r['all_dets'][:5]
    top_str = ", ".join(f"{name}({conf:.0%})" for name, conf in top_dets)
    print(f"  {r['stem']}  dets={r['num_detections']:>3}  [{top_str}]")

print("\nDone.")
