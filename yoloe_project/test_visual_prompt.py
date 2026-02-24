"""
YOLOE Visual Prompt Accuracy Test
==================================
Uses crop images as visual prompts (references) to detect matching objects
in target images. Saves annotated result images with bounding boxes and
a side-by-side comparison (reference | result).

Folder structure:
  YOLOE_TEST_IMAGES/
    Crop_test/       - reference crop images (PNG)
    test_image/      - target images (JPG)
    result_image/    - output folder (created by this script)
"""

import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent / "YOLOE_TEST_IMAGES"
CROP_DIR = BASE_DIR / "Crop_test"
TARGET_DIR = BASE_DIR / "test_image"
RESULT_DIR = BASE_DIR / os.environ.get("RESULT_FOLDER", "result_image")
RESULT_DIR.mkdir(exist_ok=True)

# ── Load YOLOE model ──────────────────────────────────────────────────
from ultralytics import YOLOE
from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

MODEL_PATH = Path(__file__).parent / "yoloe-11s-seg.pt"
print(f"Loading YOLOE model from {MODEL_PATH} ...")
model = YOLOE(str(MODEL_PATH))
print("Model loaded.\n")

# ── Gather matching pairs ────────────────────────────────────────────
crop_files = sorted(CROP_DIR.glob("*.png"))
pairs = []
for crop_path in crop_files:
    stem = crop_path.stem  # e.g. "000000000001"
    target_path = TARGET_DIR / f"{stem}.jpg"
    if target_path.exists():
        pairs.append((crop_path, target_path, stem))
    else:
        print(f"WARNING: No matching target for {crop_path.name}")

print(f"Found {len(pairs)} matching pairs.\n")
print("=" * 80)

# ── Run visual prompt detection on each pair ─────────────────────────
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.25"))
results_summary = []

for idx, (crop_path, target_path, stem) in enumerate(pairs, 1):
    print(f"[{idx:02d}/{len(pairs)}] {stem}  ", end="", flush=True)

    # Read reference crop dimensions
    ref_img = cv2.imread(str(crop_path))
    if ref_img is None:
        print("SKIP (cannot read crop)")
        results_summary.append((stem, 0, 0.0, "error"))
        continue
    h, w = ref_img.shape[:2]

    # Visual prompt = entire reference image
    visual_prompts = dict(
        bboxes=np.array([[0, 0, w, h]], dtype=np.float32),
        cls=np.array([0], dtype=np.int32),
    )

    # Run inference
    t0 = time.time()
    preds = model.predict(
        source=str(target_path),
        refer_image=str(crop_path),
        visual_prompts=visual_prompts,
        predictor=YOLOEVPSegPredictor,
        save=False,
        verbose=False,
        conf=CONF_THRESHOLD,
    )
    elapsed = time.time() - t0

    result = preds[0]
    num_detections = len(result.boxes)
    max_conf = float(result.boxes.conf.max()) if num_detections > 0 else 0.0

    # ── Draw result image with bounding boxes ────────────────────────
    plotted = result.plot(
        labels=True,
        boxes=True,
        masks=False,
        conf=True,
        font_size=0.5,
        line_width=2,
    )

    # ── Create side-by-side: reference (left) | result (right) ───────
    target_h, target_w = plotted.shape[:2]

    # Resize reference to match target height
    scale = target_h / ref_img.shape[0]
    ref_resized = cv2.resize(ref_img, (int(ref_img.shape[1] * scale), target_h))

    # Add label banners
    banner_h = 32
    ref_banner = np.zeros((banner_h, ref_resized.shape[1], 3), dtype=np.uint8)
    cv2.putText(ref_banner, "REFERENCE (crop)", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    result_banner = np.zeros((banner_h, target_w, 3), dtype=np.uint8)
    det_text = f"RESULT: {num_detections} detection(s), max conf {max_conf:.1%}"
    cv2.putText(result_banner, det_text, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if num_detections > 0 else (0, 0, 255), 2)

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

    # Separator line
    sep = np.ones((max_h, 3, 3), dtype=np.uint8) * 128
    combined = np.hstack([left, sep, right])

    # Save
    out_path = RESULT_DIR / f"{stem}.jpg"
    cv2.imwrite(str(out_path), combined)

    status = "DETECTED" if num_detections > 0 else "MISSED"
    print(f"{status:>8}  detections={num_detections}  max_conf={max_conf:.3f}  time={elapsed:.2f}s")

    results_summary.append((stem, num_detections, max_conf, status))

# ── Print summary ────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

total = len(results_summary)
detected = sum(1 for _, n, _, _ in results_summary if n > 0)
missed = total - detected
avg_conf = np.mean([c for _, n, c, _ in results_summary if n > 0]) if detected > 0 else 0
all_confs = [c for _, n, c, _ in results_summary if n > 0]

print(f"Total pairs tested:    {total}")
print(f"Detected (>=1 box):    {detected}  ({detected/total*100:.1f}%)")
print(f"Missed (0 boxes):      {missed}  ({missed/total*100:.1f}%)")
print(f"Avg max confidence:    {avg_conf:.3f}")
if all_confs:
    print(f"Min max confidence:    {min(all_confs):.3f}")
    print(f"Max max confidence:    {max(all_confs):.3f}")
print(f"\nConfidence threshold:  {CONF_THRESHOLD}")
print(f"Results saved to:      {RESULT_DIR}/")

# ── List misses ──────────────────────────────────────────────────────
misses = [(s, n, c, st) for s, n, c, st in results_summary if st == "MISSED"]
if misses:
    print(f"\nMISSED images ({len(misses)}):")
    for stem, _, _, _ in misses:
        print(f"  - {stem}")

print("\nDone.")
