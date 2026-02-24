"""
ReID Experiment Blueprint — Standalone visual search using ReID models.
Flow: upload reference image + target image/frame → detect objects → crop → ReID encode → match → visual output.
"""

import os
import io
import time
import logging
import tempfile
import uuid
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
from flask import Blueprint, request, jsonify, render_template, send_file

logger = logging.getLogger(__name__)

reid_bp = Blueprint('reid', __name__, template_folder='templates')

# Globals set by init_reid()
_detect_fn = None
_class_name_fn = None
_gpu_lock = None

REID_OUTPUT_DIR = Path(__file__).parent / "reid_output"
REID_OUTPUT_DIR.mkdir(exist_ok=True)

# Custom PP-YOLOE+ ONNX detector
ONNX_MODEL_PATH = Path(__file__).parent / "model.onnx"
ONNX_CLASS_NAMES = ["Person", "Person", "Vehicle", "Vehicle", "Vehicle",
                    "Vehicle", "Vehicle", "Vehicle", "Vehicle", "Vehicle"]
_onnx_session = None


def init_reid(detect_fn, class_name_fn, gpu_lock):
    """Initialize blueprint with references from main app."""
    global _detect_fn, _class_name_fn, _gpu_lock
    _detect_fn = detect_fn
    _class_name_fn = class_name_fn
    _gpu_lock = gpu_lock


def _get_onnx_session():
    """Lazy-load the PP-YOLOE+ ONNX session."""
    global _onnx_session
    if _onnx_session is None:
        import onnxruntime as ort
        _onnx_session = ort.InferenceSession(
            str(ONNX_MODEL_PATH),
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        logger.info("Loaded ONNX detector from %s (providers: %s)",
                     ONNX_MODEL_PATH, _onnx_session.get_providers())
    return _onnx_session


def _detect_onnx(image_path, conf_thres=0.25):
    """
    Run PP-YOLOE+ Large ONNX detection on an image.
    Model: PaddlePaddle PP-YOLOE+ (PIR export), 10 classes, 640x640 input.
    Preprocessing: BGR→RGB, letterbox resize to 640x640, raw 0-255 float32.
    Output 0: [N, 6] = [class_id, confidence, x1, y1, x2, y2] (class-grouped, NMS built-in).
    Output 1: [1] int32 = num_valid detections.
    Returns: (detections_list, info_str, None) — same 3-tuple contract as _detect_fn.
    """
    img = cv2.imread(image_path)
    if img is None:
        return [], "Failed to read image", None
    orig_h, orig_w = img.shape[:2]

    # BGR → RGB (PaddlePaddle models expect RGB input)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Letterbox resize to 640x640 (bottom-right padding)
    target_size = 640
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    resized = cv2.resize(img_rgb, (new_w, new_h))

    # Pad to 640x640 with gray (114)
    padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    padded[:new_h, :new_w] = resized

    # CHW, float32, batch dim — raw 0-255, no normalization
    blob = padded.astype(np.float32).transpose(2, 0, 1)[np.newaxis]

    # Run inference under GPU lock (lazy-load session inside lock for thread safety)
    with _gpu_lock:
        session = _get_onnx_session()
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: blob})

    # Output 0: [N, 6] = [class_id, conf, x1, y1, x2, y2] (grouped by class, not sorted by conf)
    # Output 1: [1] int32 = number of valid detections (rest are padding)
    raw = outputs[0]
    if raw.ndim == 3:
        raw = raw[0]
    num_valid = int(outputs[1][0]) if len(outputs) > 1 else len(raw)
    raw = raw[:num_valid]  # slice to valid detections only

    if num_valid == 0:
        return [], f"ONNX PP-YOLOE+: 0 detections (conf>{conf_thres})", None

    detections = []
    for row in raw:
        cls_id, conf, x1, y1, x2, y2 = row
        if conf < conf_thres:
            continue
        cls_id = int(cls_id)
        # Rescale coords from 640x640 letterbox back to original image
        x1 = int(x1 / scale)
        y1 = int(y1 / scale)
        x2 = int(x2 / scale)
        y2 = int(y2 / scale)
        # Clamp to image bounds
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))
        class_name = ONNX_CLASS_NAMES[cls_id] if cls_id < len(ONNX_CLASS_NAMES) else f"class_{cls_id}"
        detections.append({
            "class": class_name,
            "confidence": float(conf),
            "bbox": [x1, y1, x2, y2],
        })

    info = f"ONNX PP-YOLOE+: {len(detections)} detections from {num_valid} candidates (conf>{conf_thres})"
    logger.info(info)
    return detections, info, None


@reid_bp.route('/reid')
def reid_page():
    return render_template('reid.html')


@reid_bp.route('/reid/models', methods=['GET'])
def reid_models():
    """List available ReID models with weight status."""
    from reid_models import list_available_models, get_loaded_info
    available = list_available_models()
    loaded = get_loaded_info()
    return jsonify({"models": available, "loaded": loaded})


@reid_bp.route('/reid/load', methods=['POST'])
def reid_load():
    """Load a specific ReID model."""
    from reid_models import load_reid_model, get_loaded_info
    data = request.json or {}
    model_key = data.get('model_key', 'clip_reid')
    domain = data.get('domain', 'person')

    try:
        with _gpu_lock:
            embed_dim = load_reid_model(model_key, domain=domain)
        return jsonify({"status": "ok", "embed_dim": embed_dim, "loaded": get_loaded_info()})
    except Exception as e:
        logger.exception("Failed to load ReID model %s", model_key)
        return jsonify({"status": "error", "message": str(e)}), 400


@reid_bp.route('/reid/unload', methods=['POST'])
def reid_unload():
    """Unload current ReID model to free VRAM."""
    from reid_models import unload_reid_model
    with _gpu_lock:
        unload_reid_model()
    return jsonify({"status": "ok"})


@reid_bp.route('/reid/match', methods=['POST'])
def reid_match():
    """
    Main ReID matching endpoint.
    Accepts: reference image + target image + model config
    Returns: annotated image + JSON results with similarity scores
    """
    from reid_models import load_reid_model, encode_reid, encode_reid_batch, compute_similarity, unload_reid_model

    # Parse form data
    logger.info("ReID match request: files=%s, form=%s", list(request.files.keys()), list(request.form.keys()))

    if 'reference' not in request.files or 'target' not in request.files:
        missing = []
        if 'reference' not in request.files:
            missing.append('reference')
        if 'target' not in request.files:
            missing.append('target')
        return jsonify({"error": f"Missing file(s): {', '.join(missing)}. Got: {list(request.files.keys())}"}), 400

    ref_file = request.files['reference']
    target_file = request.files['target']

    if ref_file.filename == '' or target_file.filename == '':
        return jsonify({"error": "Empty filename — please select both images"}), 400
    model_key = request.form.get('model_key', 'clip_reid')
    domain = request.form.get('domain', 'person')
    threshold = float(request.form.get('threshold', 0.5))
    conf_thres = float(request.form.get('conf_thres', 0.25))
    detection_mode = request.form.get('detection_mode', 'prompt_free')
    text_classes = request.form.get('text_classes', '')
    text_classes_list = [c.strip() for c in text_classes.split(',') if c.strip()] if text_classes else None
    unload_after = request.form.get('unload_after', 'false').lower() == 'true'

    t0 = time.time()

    # Save uploads to temp files
    ref_path = _save_upload(ref_file, "ref")
    target_path = _save_upload(target_file, "target")

    try:
        # Step 1: Run detection on target image
        # NOTE: _detect_fn already acquires _gpu_lock internally — do NOT wrap in _gpu_lock here
        # or it will deadlock (threading.Lock is not reentrant)
        logger.info("ReID match: step 1 — running detection (mode=%s, conf=%s)", detection_mode, conf_thres)
        t_det = time.time()
        if detection_mode == 'onnx':
            detections, det_info, raw_results = _detect_onnx(target_path, conf_thres=conf_thres)
        else:
            detections, det_info, raw_results = _detect_fn(
                target_path, conf_thres=conf_thres,
                detection_mode=detection_mode,
                text_classes=text_classes_list,
            )
        det_time = time.time() - t_det
        logger.info("ReID match: detection done in %.1fs — %d objects found", det_time, len(detections))

        if not detections:
            # No detections — return target image as-is with message
            return jsonify({
                "status": "no_detections",
                "message": "No objects detected in target image",
                "detection_time": round(det_time, 3),
            })

        # Step 2: Crop detected objects from target
        target_img = cv2.imread(target_path)
        h, w = target_img.shape[:2]
        crops = []
        valid_detections = []
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            crop_bgr = target_img[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            crops.append(Image.fromarray(crop_rgb))
            valid_detections.append(det)

        if not crops:
            return jsonify({
                "status": "no_valid_crops",
                "message": "All detected crops are too small",
                "detections": len(detections),
            })

        # Step 3: Load ReID model and encode
        logger.info("ReID match: step 3 — loading %s (%s) and encoding %d crops", model_key, domain, len(crops))
        t_reid = time.time()
        with _gpu_lock:
            load_reid_model(model_key, domain=domain)

            # Encode reference image
            ref_pil = Image.open(ref_path).convert("RGB")
            ref_vector = encode_reid(ref_pil)

            # Encode all crops in batch
            crop_vectors = encode_reid_batch(crops)

        reid_time = time.time() - t_reid

        # Step 4: Compute similarities
        similarities = compute_similarity(ref_vector, crop_vectors)

        # Step 5: Build results and annotated image
        results = []
        annotated = target_img.copy()

        for i, (det, sim) in enumerate(zip(valid_detections, similarities)):
            is_match = sim >= threshold
            x1, y1, x2, y2 = det["bbox"]
            results.append({
                "index": i,
                "class": det["class"],
                "confidence": round(det["confidence"], 3),
                "bbox": det["bbox"],
                "similarity": round(float(sim), 4),
                "match": is_match,
            })

            # Draw bbox: green = match, red = no match
            color = (0, 200, 0) if is_match else (0, 0, 200)
            thickness = 3 if is_match else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label with class + similarity
            label = f"{det['class']} c:{det['confidence']:.2f} s:{sim:.2f}"
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 8), (x1 + label_size[0] + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Sort results: matches first, then by similarity descending
        results.sort(key=lambda r: (-r["match"], -r["similarity"]))

        # Save annotated image
        out_id = str(uuid.uuid4())[:12]
        out_filename = f"reid_match_{out_id}.jpg"
        out_path = REID_OUTPUT_DIR / out_filename
        cv2.imwrite(str(out_path), annotated)

        # Save individual match crops
        match_crops = []
        for r in results:
            if r["match"]:
                idx = r["index"]
                crop_filename = f"reid_crop_{out_id}_{idx}.jpg"
                crop_path = REID_OUTPUT_DIR / crop_filename
                crops[idx].save(str(crop_path))
                match_crops.append(f"/reid/output/{crop_filename}")

        total_time = time.time() - t0

        # Optionally unload model after matching
        if unload_after:
            with _gpu_lock:
                unload_reid_model()

        return jsonify({
            "status": "ok",
            "annotated_image": f"/reid/output/{out_filename}",
            "match_crops": match_crops,
            "results": results,
            "summary": {
                "total_detections": len(valid_detections),
                "matches": sum(1 for r in results if r["match"]),
                "best_similarity": round(max(similarities), 4) if similarities else 0,
                "threshold": threshold,
                "model": model_key,
                "domain": domain,
            },
            "timing": {
                "detection": round(det_time, 3),
                "reid": round(reid_time, 3),
                "total": round(total_time, 3),
            },
        })

    except Exception as e:
        logger.exception("ReID match failed")
        return jsonify({"error": f"ReID match failed: {str(e)}"}), 500

    finally:
        # Clean up temp files
        _cleanup(ref_path)
        _cleanup(target_path)


@reid_bp.route('/reid/compare', methods=['POST'])
def reid_compare():
    """
    1:1 comparison — encode two images and return similarity score.
    Useful for comparing two cropped images directly.
    """
    from reid_models import load_reid_model, encode_reid, compute_similarity, unload_reid_model

    if 'image_a' not in request.files or 'image_b' not in request.files:
        return jsonify({"error": "Both 'image_a' and 'image_b' files required"}), 400

    file_a = request.files['image_a']
    file_b = request.files['image_b']
    model_key = request.form.get('model_key', 'clip_reid')
    domain = request.form.get('domain', 'person')
    unload_after = request.form.get('unload_after', 'false').lower() == 'true'

    path_a = _save_upload(file_a, "cmp_a")
    path_b = _save_upload(file_b, "cmp_b")

    try:
        t0 = time.time()
        with _gpu_lock:
            load_reid_model(model_key, domain=domain)
            pil_a = Image.open(path_a).convert("RGB")
            pil_b = Image.open(path_b).convert("RGB")
            vec_a = encode_reid(pil_a)
            vec_b = encode_reid(pil_b)

        similarity = float(compute_similarity(vec_a, [vec_b])[0])
        elapsed = time.time() - t0

        if unload_after:
            with _gpu_lock:
                unload_reid_model()

        return jsonify({
            "status": "ok",
            "similarity": round(similarity, 4),
            "model": model_key,
            "domain": domain,
            "time": round(elapsed, 3),
        })

    except Exception as e:
        logger.exception("ReID compare failed")
        return jsonify({"error": f"ReID compare failed: {str(e)}"}), 500

    finally:
        _cleanup(path_a)
        _cleanup(path_b)


@reid_bp.route('/reid/match_video', methods=['POST'])
def reid_match_video():
    """
    Match reference across video frames.
    Returns per-frame annotated images + match crops + JSON results.
    """
    from reid_models import load_reid_model, encode_reid, encode_reid_batch, compute_similarity, unload_reid_model

    if 'reference' not in request.files or 'video' not in request.files:
        return jsonify({"error": "Both 'reference' and 'video' files required"}), 400

    ref_file = request.files['reference']
    video_file = request.files['video']
    model_key = request.form.get('model_key', 'clip_reid')
    domain = request.form.get('domain', 'person')
    threshold = float(request.form.get('threshold', 0.5))
    conf_thres = float(request.form.get('conf_thres', 0.25))
    detection_mode = request.form.get('detection_mode', 'prompt_free')
    sample_fps = float(request.form.get('sample_fps', 1.0))
    max_frames = int(request.form.get('max_frames', 50))
    unload_after = request.form.get('unload_after', 'false').lower() == 'true'

    ref_path = _save_upload(ref_file, "vref")
    video_path = _save_upload(video_file, "vid", ext=".mp4")

    try:
        t0 = time.time()
        run_id = uuid.uuid4().hex[:10]

        # Load ReID model
        logger.info("ReID video: loading model %s (%s)", model_key, domain)
        with _gpu_lock:
            load_reid_model(model_key, domain=domain)
            ref_pil = Image.open(ref_path).convert("RGB")
            ref_vector = encode_reid(ref_pil)

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return jsonify({"error": "Cannot open video file"}), 400

        raw_fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        # Validate FPS — OpenCV returns garbage for some codecs
        # If FPS is unreasonable, probe actual FPS from duration
        if raw_fps <= 0 or raw_fps > 120:
            # Try to get duration from backend
            duration_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            # Seek to end to get duration
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total_frames - 1))
            cap.read()
            end_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            if end_ms > 0 and total_frames > 0:
                video_fps = total_frames / (end_ms / 1000.0)
                logger.info("ReID video: raw FPS=%.1f unreliable, probed=%.1f from duration %.1fs",
                            raw_fps, video_fps, end_ms / 1000.0)
            else:
                # Count actual frames to determine true count
                actual_count = 0
                while True:
                    ret, _ = cap.read()
                    if not ret:
                        break
                    actual_count += 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                total_frames = actual_count
                # Assume 30fps if we can't determine
                video_fps = 30.0
                logger.info("ReID video: raw FPS=%.1f unreliable, counted %d frames, assuming %.1f fps",
                            raw_fps, actual_count, video_fps)
        else:
            video_fps = raw_fps

        # Compute sample frame indices using seek (much faster than sequential read)
        frame_interval = max(1, int(video_fps / sample_fps))
        sample_indices = list(range(0, total_frames, frame_interval))[:max_frames]

        logger.info("ReID video: %d total frames, fps=%.1f, interval=%d, sampling %d frames",
                     total_frames, video_fps, frame_interval, len(sample_indices))

        frame_results = []
        processed = 0

        for frame_idx in sample_indices:
            # Seek to target frame directly
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                logger.warning("ReID video: failed to read frame %d, skipping", frame_idx)
                continue

            processed += 1
            timestamp = frame_idx / video_fps
            h, w = frame.shape[:2]

            # Save frame temporarily for detection
            frame_tmp = os.path.join(tempfile.gettempdir(), f"reid_vframe_{uuid.uuid4().hex[:8]}.jpg")
            cv2.imwrite(frame_tmp, frame)

            try:
                # Detect (no _gpu_lock — _detect_fn/_detect_onnx acquire it internally)
                if detection_mode == 'onnx':
                    detections, _, _ = _detect_onnx(frame_tmp, conf_thres=conf_thres)
                else:
                    detections, _, _ = _detect_fn(frame_tmp, conf_thres=conf_thres)

                # Build annotated frame for ALL processed frames (even no detections)
                annotated = frame.copy()
                frame_det_results = []
                match_crop_urls = []

                if detections:
                    # Crop and encode
                    crops = []
                    valid_dets = []
                    for det in detections:
                        x1, y1, x2, y2 = det["bbox"]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if (x2 - x1) < 10 or (y2 - y1) < 10:
                            continue
                        crop_bgr = frame[y1:y2, x1:x2]
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                        crops.append(Image.fromarray(crop_rgb))
                        valid_dets.append({**det, "bbox": [x1, y1, x2, y2]})

                    if crops:
                        with _gpu_lock:
                            crop_vectors = encode_reid_batch(crops)
                        similarities = compute_similarity(ref_vector, crop_vectors)

                        for i, (det, sim) in enumerate(zip(valid_dets, similarities)):
                            is_match = sim >= threshold
                            x1, y1, x2, y2 = det["bbox"]

                            # Draw bbox on annotated frame
                            color = (0, 200, 0) if is_match else (0, 0, 200)
                            thickness = 3 if is_match else 1
                            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

                            label = f"{det['class']} c:{det['confidence']:.2f} s:{sim:.2f}"
                            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 6),
                                          (x1 + label_size[0] + 4, y1), color, -1)
                            cv2.putText(annotated, label, (x1 + 2, y1 - 3),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                            frame_det_results.append({
                                "class": det["class"],
                                "confidence": round(det["confidence"], 3),
                                "bbox": det["bbox"],
                                "similarity": round(float(sim), 4),
                                "match": is_match,
                            })

                            # Save matched crops
                            if is_match:
                                crop_fname = f"reid_vcrop_{run_id}_f{frame_idx}_{i}.jpg"
                                crops[i].save(str(REID_OUTPUT_DIR / crop_fname))
                                match_crop_urls.append(f"/reid/output/{crop_fname}")

                # Save annotated frame
                frame_fname = f"reid_vframe_{run_id}_f{frame_idx}.jpg"
                cv2.imwrite(str(REID_OUTPUT_DIR / frame_fname), annotated)

                has_matches = any(r["match"] for r in frame_det_results)
                frame_results.append({
                    "frame_index": frame_idx,
                    "timestamp": round(timestamp, 2),
                    "annotated_image": f"/reid/output/{frame_fname}",
                    "detections": len(frame_det_results),
                    "matches_count": sum(1 for r in frame_det_results if r["match"]),
                    "has_matches": has_matches,
                    "results": frame_det_results,
                    "match_crops": match_crop_urls,
                })
            finally:
                _cleanup(frame_tmp)

        cap.release()
        total_time = time.time() - t0

        if unload_after:
            with _gpu_lock:
                unload_reid_model()

        logger.info("ReID video: done — %d frames processed, %d with matches, %.1fs",
                     processed, sum(1 for f in frame_results if f["has_matches"]), total_time)

        return jsonify({
            "status": "ok",
            "frames_processed": processed,
            "frames_with_matches": sum(1 for f in frame_results if f["has_matches"]),
            "total_frames": total_frames,
            "video_fps": round(video_fps, 1),
            "sample_fps": sample_fps,
            "frame_results": frame_results,
            "threshold": threshold,
            "model": model_key,
            "domain": domain,
            "time": round(total_time, 3),
        })

    except Exception as e:
        logger.exception("ReID video match failed")
        return jsonify({"error": f"ReID video match failed: {str(e)}"}), 500

    finally:
        _cleanup(ref_path)
        _cleanup(video_path)


@reid_bp.route('/reid/output/<filename>')
def reid_output(filename):
    """Serve annotated result images."""
    path = REID_OUTPUT_DIR / filename
    if not path.exists():
        return "Not found", 404
    return send_file(str(path), mimetype='image/jpeg')


# ---- Helpers ----

def _save_upload(file_obj, prefix, ext=".jpg"):
    """Save an uploaded file to a temp path."""
    tmp = os.path.join(tempfile.gettempdir(), f"reid_{prefix}_{uuid.uuid4().hex[:8]}{ext}")
    file_obj.save(tmp)
    return tmp


def _cleanup(path):
    """Remove a temp file if it exists."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
