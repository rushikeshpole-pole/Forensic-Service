import argparse
import json
import math
import re
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from reid_models import (
    compute_similarity,
    encode_reid,
    encode_reid_batch,
    load_reid_model,
    unload_reid_model,
)


ONNX_CLASS_NAMES = [
    "Person",
    "Person",
    "Vehicle",
    "Vehicle",
    "Vehicle",
    "Vehicle",
    "Vehicle",
    "Vehicle",
    "Vehicle",
    "Vehicle",
]

DEFAULT_MODELS = ["clip_reid", "transreid", "dinov2_reid"]
PANEL_SIZE = (960, 540)
TEXT_COLOR = (255, 255, 255)
HEADER_BG = (40, 40, 40)


def _read_image(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def _pad_to_canvas(image: np.ndarray, size=PANEL_SIZE, bg=(20, 20, 20)):
    target_w, target_h = size
    h, w = image.shape[:2]
    if w == 0 or h == 0:
        return np.full((target_h, target_w, 3), bg, dtype=np.uint8)
    # Keep quality: never upscale small images while fitting into panel.
    scale = min(1.0, min(target_w / w, target_h / h))
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    canvas = np.full((target_h, target_w, 3), bg, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _add_header(panel: np.ndarray, title: str, subtitle: str):
    # Keep panel image fully visible by placing header outside the image area.
    header_h = 72
    out = np.full((panel.shape[0] + header_h, panel.shape[1], 3), HEADER_BG, dtype=np.uint8)
    cv2.putText(out, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2)
    cv2.putText(out, subtitle, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, TEXT_COLOR, 2)
    out[header_h:, :] = panel
    return out


class OnnxDetector:
    def __init__(self, model_path: Path):
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image_bgr: np.ndarray, domain: str, conf_thres: float = 0.25):
        orig_h, orig_w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        target = 640
        scale = min(target / orig_w, target / orig_h)
        new_w, new_h = int(orig_w * scale), int(orig_h * scale)
        resized = cv2.resize(rgb, (new_w, new_h))
        padded = np.full((target, target, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        blob = padded.astype(np.float32).transpose(2, 0, 1)[np.newaxis]

        outputs = self.session.run(None, {self.input_name: blob})
        raw = outputs[0]
        if raw.ndim == 3:
            raw = raw[0]
        num_valid = int(outputs[1][0]) if len(outputs) > 1 else len(raw)
        raw = raw[:num_valid]

        wanted_class = "Vehicle" if domain == "vehicle" else "Person"
        detections = []
        for row in raw:
            cls_id, conf, x1, y1, x2, y2 = row
            if conf < conf_thres:
                continue
            cls_id = int(cls_id)
            class_name = (
                ONNX_CLASS_NAMES[cls_id] if cls_id < len(ONNX_CLASS_NAMES) else f"class_{cls_id}"
            )
            if class_name != wanted_class:
                continue
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)
            x1 = max(0, min(x1, orig_w))
            y1 = max(0, min(y1, orig_h))
            x2 = max(0, min(x2, orig_w))
            y2 = max(0, min(y2, orig_h))
            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue
            detections.append(
                {
                    "class": class_name,
                    "confidence": float(conf),
                    "bbox": [x1, y1, x2, y2],
                }
            )
        return detections


def _make_crops(image_bgr: np.ndarray, detections):
    crops = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        crop_bgr = image_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            continue
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        crops.append(Image.fromarray(crop_rgb))
    return crops


def _build_model_panel(target_bgr, detections, match_results, model_name):
    vis = target_bgr.copy()
    kept = match_results or []

    if kept:
        colors = [
            (0, 220, 0),
            (255, 180, 0),
            (0, 180, 255),
            (180, 0, 255),
            (255, 80, 80),
            (80, 255, 180),
        ]
        for i, r in enumerate(kept):
            x1, y1, x2, y2 = r["bbox"]
            color = colors[i % len(colors)]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            label = f"{r['query_name']} s:{r['similarity']:.3f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            lx2 = min(vis.shape[1] - 1, x1 + tw + 8)
            ly1 = max(0, y1 - 30)
            cv2.rectangle(vis, (x1, ly1), (lx2, y1), color, -1)
            cv2.putText(vis, label, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 2)
        best_sim = max(r["similarity"] for r in kept)
        subtitle = f"matches={len(kept)} best={best_sim:.3f}"
    else:
        subtitle = "no query match above thresholds"

    panel = _pad_to_canvas(vis)
    return _add_header(panel, model_name, subtitle)


def _build_reference_strip(query_preview_paths, target_height):
    strip_w = 320
    strip = np.full((target_height, strip_w, 3), 25, dtype=np.uint8)
    cv2.rectangle(strip, (0, 0), (strip_w, 56), HEADER_BG, -1)
    cv2.putText(
        strip,
        f"References ({len(query_preview_paths)})",
        (10, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        TEXT_COLOR,
        2,
    )
    if not query_preview_paths:
        return strip

    cols = 2
    thumb_w = 140
    thumb_h = 90
    x_margin = 16
    y_start = 70
    y_step = 110
    x_step = 148

    for i, qpath in enumerate(query_preview_paths):
        r = i // cols
        c = i % cols
        x0 = x_margin + c * x_step
        y0 = y_start + r * y_step
        if y0 + thumb_h + 16 > target_height:
            break
        if not qpath.exists():
            continue
        qimg = _read_image(qpath)
        thumb = _pad_to_canvas(qimg, size=(thumb_w, thumb_h))
        strip[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = thumb
        label = qpath.stem[:16]
        cv2.putText(strip, label, (x0, y0 + thumb_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_COLOR, 1)
    return strip


def _build_reference_panel(query_path: Path, panel_title="reference"):
    ref = _read_image(query_path)
    panel = _pad_to_canvas(ref)
    subtitle = query_path.name
    return _add_header(panel, panel_title, subtitle[:40])


def _assemble_cluster(panels, query_preview_paths, out_path: Path, title: str, include_reference_strip=True):
    if not panels:
        return
    h = panels[0].shape[0]
    w = panels[0].shape[1]

    if len(panels) == 1:
        cluster = panels[0]
    elif len(panels) == 2:
        cluster = np.hstack(panels)
    else:
        cols = 2
        rows = math.ceil(len(panels) / cols)
        canvas = np.full((rows * h, cols * w, 3), 20, dtype=np.uint8)
        for i, p in enumerate(panels):
            r = i // cols
            c = i % cols
            canvas[r * h : (r + 1) * h, c * w : (c + 1) * w] = p
        cluster = canvas

    if include_reference_strip and query_preview_paths:
        qpanel = _build_reference_strip(query_preview_paths, cluster.shape[0])
        cluster = np.hstack([qpanel, cluster])

    # Put global title in a dedicated top bar so it never overlays model headers.
    title_h = 56
    titled = np.full((cluster.shape[0] + title_h, cluster.shape[1], 3), 10, dtype=np.uint8)
    cv2.rectangle(titled, (0, 0), (titled.shape[1], title_h), (0, 0, 0), -1)
    cv2.putText(titled, title, (14, 37), cv2.FONT_HERSHEY_SIMPLEX, 1.0, TEXT_COLOR, 2)
    titled[title_h:, :] = cluster

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), titled, [cv2.IMWRITE_JPEG_QUALITY, 98])


def _model_process_single_target(
    model_key,
    domain,
    query_items,
    target_bgr,
    detections,
    min_query_similarity=None,
):
    load_reid_model(model_key, domain=domain)
    try:
        query_vectors = {}
        for q in query_items:
            qvec = encode_reid(Image.open(q).convert("RGB"))
            query_vectors[q.name] = qvec
        return _process_target_with_query_vectors(
            model_key=model_key,
            query_vectors=query_vectors,
            target_bgr=target_bgr,
            detections=detections,
            min_query_similarity=min_query_similarity,
        )
    finally:
        unload_reid_model()


def _process_target_with_query_vectors(
    model_key,
    query_vectors,
    target_bgr,
    detections,
    min_query_similarity=None,
    extra_query_similarity=None,
):
    crops = _make_crops(target_bgr, detections)
    if not crops:
        panel = _build_model_panel(target_bgr, detections, [], model_key)
        return {
            "best_overall": None,
            "query_best": [],
            "kept_query_matches": [],
            "display_matches": [],
        }, panel

    crop_vectors = encode_reid_batch(crops)

    query_best = []
    for qname, qvec in query_vectors.items():
        sims = compute_similarity(qvec, crop_vectors)
        if not sims:
            continue
        i = int(np.argmax(sims))
        sim = float(sims[i])
        candidate = {
            "query_name": qname,
            "crop_index": i,
            "similarity": sim,
            "bbox": detections[i]["bbox"],
        }
        query_best.append(candidate)

    kept_query_matches = [
        r
        for r in query_best
        if (min_query_similarity is None or r["similarity"] >= min_query_similarity)
    ]
    best_overall = max(query_best, key=lambda x: x["similarity"]) if query_best else None

    # Display logic:
    # 1) keep each query's best match if >= min_query_similarity (e.g., 0.3)
    # 2) also keep any additional objects for the query if >= extra_query_similarity (e.g., 0.55)
    display_matches = []
    for qname, qvec in query_vectors.items():
        sims = compute_similarity(qvec, crop_vectors)
        if not sims:
            continue
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if min_query_similarity is None or best_sim >= min_query_similarity:
            display_matches.append(
                {
                    "query_name": qname,
                    "crop_index": best_idx,
                    "similarity": best_sim,
                    "bbox": detections[best_idx]["bbox"],
                }
            )
        if extra_query_similarity is not None:
            for i, sim in enumerate(sims):
                sim = float(sim)
                if i == best_idx:
                    continue
                if sim >= extra_query_similarity:
                    display_matches.append(
                        {
                            "query_name": qname,
                            "crop_index": i,
                            "similarity": sim,
                            "bbox": detections[i]["bbox"],
                        }
                    )

    # De-duplicate query+crop duplicates.
    dedup = {}
    for m in display_matches:
        key = (m["query_name"], m["crop_index"])
        prev = dedup.get(key)
        if prev is None or m["similarity"] > prev["similarity"]:
            dedup[key] = m
    display_matches = list(dedup.values())

    panel = _build_model_panel(
        target_bgr,
        detections,
        display_matches,
        model_key,
    )
    return {
        "best_overall": best_overall,
        "query_best": query_best,
        "kept_query_matches": kept_query_matches,
        "display_matches": display_matches,
    }, panel


def _pick_existing_dir(root: Path, candidates):
    for name in candidates:
        p = root / name
        if p.exists() and p.is_dir():
            return p
    return None


def run_vehicle_image_task(
    detector,
    dataset_root: Path,
    out_root: Path,
    models,
    conf_thres,
    threshold,
    vehicle_query_min_sim=0.25,
    vehicle_query_extra_sim=0.55,
):
    query_dir = _pick_existing_dir(dataset_root, ["query_image", "query_vehicle"])
    target_dir = _pick_existing_dir(dataset_root, ["target_image", "target_vehicle", "target_vehicles"])
    out_dir = out_root / "vehicle_image"
    out_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir = out_dir / "clusters"
    cluster_dir.mkdir(exist_ok=True)

    if query_dir is None or target_dir is None:
        return []

    query_items = sorted(query_dir.glob("*"))
    target_items = sorted([p for p in target_dir.glob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]])
    summary = []

    targets = []
    for target_path in target_items:
        target_bgr = _read_image(target_path)
        detections = detector.detect(target_bgr, domain="vehicle", conf_thres=conf_thres)
        targets.append(
            {
                "target_path": target_path,
                "target_bgr": target_bgr,
                "detections": detections,
                "panels": [],
                "model_rows": [],
            }
        )

    for model_key in models:
        load_reid_model(model_key, domain="vehicle")
        try:
            query_vectors = {}
            for q in query_items:
                query_vectors[q.name] = encode_reid(Image.open(q).convert("RGB"))

            for t in targets:
                model_result, panel = _process_target_with_query_vectors(
                    model_key=model_key,
                    query_vectors=query_vectors,
                    target_bgr=t["target_bgr"],
                    detections=t["detections"],
                    min_query_similarity=vehicle_query_min_sim,
                    extra_query_similarity=vehicle_query_extra_sim,
                )
                t["panels"].append(panel)
                best = model_result["best_overall"]
                t["model_rows"].append(
                    {
                        "model": model_key,
                        "best_similarity": None if best is None else round(best["similarity"], 4),
                        "best_query": None if best is None else best["query_name"],
                        "is_match": False if best is None else best["similarity"] >= threshold,
                        "query_matches_above_min_sim": len(model_result["kept_query_matches"]),
                        "drawn_matches": len(model_result["display_matches"]),
                    }
                )
        finally:
            unload_reid_model()

    for t in targets:
        target_path = t["target_path"]
        _assemble_cluster(
            panels=t["panels"],
            query_preview_paths=query_items,
            out_path=cluster_dir / f"{target_path.stem}_cluster.jpg",
            title=f"Vehicle ReID (all refs) | target={target_path.name}",
            include_reference_strip=True,
        )
        summary.append(
            {
                "target": target_path.name,
                "detections": len(t["detections"]),
                "models": t["model_rows"],
            }
        )

    return summary


def run_person_task(detector, dataset_root: Path, out_root: Path, models, conf_thres, threshold):
    query_dir = dataset_root / "query_person"
    target_dir = dataset_root / "target_person"
    out_dir = out_root / "person_image"
    out_dir.mkdir(parents=True, exist_ok=True)
    cluster_dir = out_dir / "clusters"
    cluster_dir.mkdir(exist_ok=True)

    query_map = {p.name: p for p in query_dir.glob("*")}
    target_items = sorted([p for p in target_dir.glob("*") if p.name in query_map])
    summary = []

    targets = []
    for target_path in target_items:
        query_path = query_map[target_path.name]
        target_bgr = _read_image(target_path)
        detections = detector.detect(target_bgr, domain="person", conf_thres=conf_thres)
        targets.append(
            {
                "target_path": target_path,
                "query_path": query_path,
                "target_bgr": target_bgr,
                "detections": detections,
                "panels": [_build_reference_panel(query_path, panel_title="reference")],
                "model_rows": [],
            }
        )

    for model_key in models:
        load_reid_model(model_key, domain="person")
        try:
            qvec_cache = {}
            for t in targets:
                qpath = t["query_path"]
                if qpath not in qvec_cache:
                    qvec_cache[qpath] = encode_reid(Image.open(qpath).convert("RGB"))
                query_vectors = {qpath.name: qvec_cache[qpath]}
                model_result, panel = _process_target_with_query_vectors(
                    model_key=model_key,
                    query_vectors=query_vectors,
                    target_bgr=t["target_bgr"],
                    detections=t["detections"],
                    min_query_similarity=None,
                )
                best = model_result["best_overall"]
                t["panels"].append(panel)
                t["model_rows"].append(
                    {
                        "model": model_key,
                        "similarity": None if best is None else round(best["similarity"], 4),
                        "match": False if best is None else best["similarity"] >= threshold,
                    }
                )
        finally:
            unload_reid_model()

    for t in targets:
        target_path = t["target_path"]
        _assemble_cluster(
            panels=t["panels"],
            query_preview_paths=[],
            out_path=cluster_dir / f"{target_path.stem}_cluster.jpg",
            title=f"Person ReID | pair={target_path.name}",
            include_reference_strip=False,
        )
        summary.append(
            {
                "pair": target_path.name,
                "detections": len(t["detections"]),
                "models": t["model_rows"],
            }
        )

    return summary


def _video_prefix(name: str):
    m = re.match(r"^(\d+)", name)
    return m.group(1) if m else None


def run_video_task(detector, dataset_root: Path, out_root: Path, models, conf_thres, threshold, sample_fps, max_frames):
    query_dir = dataset_root / "query_video"
    target_dir = dataset_root / "target_video"
    out_dir = out_root / "video"
    out_dir.mkdir(parents=True, exist_ok=True)

    refs_by_id = {}
    for qp in sorted(query_dir.glob("*")):
        pfx = _video_prefix(qp.stem)
        if pfx:
            refs_by_id.setdefault(pfx, []).append(qp)

    videos = sorted(
        [p for p in target_dir.glob("*") if p.suffix.lower() in [".mp4", ".webm", ".avi", ".mov", ".mkv"]]
    )
    summary = []

    for video_path in videos:
        vid = _video_prefix(video_path.stem)
        if not vid or vid not in refs_by_id:
            continue

        refs = refs_by_id[vid]
        video_out = out_dir / vid
        video_out.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            summary.append({"video": video_path.name, "error": "cannot_open"})
            continue

        raw_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        effective_fps = raw_fps if (0 < raw_fps <= 120) else 30.0
        frame_interval = max(1, int(effective_fps / sample_fps))
        sample_indices = list(range(0, total_frames, frame_interval))[:max_frames]
        cap.release()

        model_stats = []
        for model_key in models:
            load_reid_model(model_key, domain="vehicle")
            try:
                ref_vecs = [encode_reid(Image.open(r).convert("RGB")) for r in refs]
                model_out = video_out / model_key
                model_out.mkdir(parents=True, exist_ok=True)

                cap2 = cv2.VideoCapture(str(video_path))
                processed = 0
                matched = 0
                best_sim = -1.0
                for frame_idx in sample_indices:
                    cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap2.read()
                    if not ok:
                        continue
                    processed += 1
                    detections = detector.detect(frame, domain="vehicle", conf_thres=conf_thres)
                    crops = _make_crops(frame, detections)
                    if not crops:
                        continue
                    crop_vecs = encode_reid_batch(crops)
                    frame_best = None
                    frame_bbox = None
                    for rv in ref_vecs:
                        sims = compute_similarity(rv, crop_vecs)
                        if not sims:
                            continue
                        i = int(np.argmax(sims))
                        sim = float(sims[i])
                        if frame_best is None or sim > frame_best:
                            frame_best = sim
                            frame_bbox = detections[i]["bbox"]
                    if frame_best is None:
                        continue
                    best_sim = max(best_sim, frame_best)
                    if frame_best >= threshold:
                        matched += 1
                        vis = frame.copy()
                        x1, y1, x2, y2 = frame_bbox
                        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 3)
                        lbl = f"{model_key} sim:{frame_best:.3f}"
                        cv2.rectangle(vis, (x1, max(0, y1 - 30)), (x1 + 340, y1), (0, 220, 0), -1)
                        cv2.putText(vis, lbl, (x1 + 4, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)
                        cv2.imwrite(str(model_out / f"frame_{frame_idx:06d}.jpg"), vis)
                cap2.release()
            finally:
                unload_reid_model()

            model_stats.append(
                {
                    "model": model_key,
                    "frames_processed": len(sample_indices),
                    "matched_frames": matched,
                    "best_similarity": None if best_sim < 0 else round(best_sim, 4),
                }
            )

        summary.append(
            {
                "video": video_path.name,
                "video_id": vid,
                "references": [r.name for r in refs],
                "sampled_frames": len(sample_indices),
                "models": model_stats,
            }
        )

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run ReID benchmark over custom dataset folders.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/workspace/multimodal_detection/test_dataset_reid"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/workspace/multimodal_detection/test_dataset_reid"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Exact output directory. If set, timestamp folder is not created.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If output directory exists, remove it first.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model keys from reid_models.py registry",
    )
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--vehicle-query-min-sim", type=float, default=0.25)
    parser.add_argument("--vehicle-query-extra-sim", type=float, default=0.55)
    parser.add_argument("--skip-vehicle", action="store_true")
    parser.add_argument("--skip-person", action="store_true")
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()

    if args.output_dir is not None:
        out_root = args.output_dir
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_root = args.output_root / f"reid_benchmark_output_{ts}"
    if out_root.exists() and args.overwrite:
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    detector = OnnxDetector(Path(__file__).parent / "model.onnx")
    start = time.time()

    if args.skip_vehicle:
        vehicle_summary = []
    else:
        vehicle_summary = run_vehicle_image_task(
            detector=detector,
            dataset_root=args.dataset_root,
            out_root=out_root,
            models=args.models,
            conf_thres=args.conf_thres,
            threshold=args.threshold,
            vehicle_query_min_sim=args.vehicle_query_min_sim,
            vehicle_query_extra_sim=args.vehicle_query_extra_sim,
        )
    if args.skip_person:
        person_summary = []
    else:
        person_summary = run_person_task(
            detector=detector,
            dataset_root=args.dataset_root,
            out_root=out_root,
            models=args.models,
            conf_thres=args.conf_thres,
            threshold=args.threshold,
        )
    if args.skip_video:
        video_summary = []
    else:
        video_summary = run_video_task(
            detector=detector,
            dataset_root=args.dataset_root,
            out_root=out_root,
            models=args.models,
            conf_thres=args.conf_thres,
            threshold=args.threshold,
            sample_fps=args.sample_fps,
            max_frames=args.max_frames,
        )

    report = {
        "dataset_root": str(args.dataset_root),
        "models": args.models,
        "threshold": args.threshold,
        "conf_thres": args.conf_thres,
        "sample_fps": args.sample_fps,
        "max_frames": args.max_frames,
        "vehicle_query_min_sim": args.vehicle_query_min_sim,
        "vehicle_query_extra_sim": args.vehicle_query_extra_sim,
        "elapsed_sec": round(time.time() - start, 2),
        "vehicle_image": vehicle_summary,
        "person_image": person_summary,
        "video": video_summary,
    }

    with open(out_root / "results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(str(out_root))
    print(f"elapsed_sec={report['elapsed_sec']}")


if __name__ == "__main__":
    main()
