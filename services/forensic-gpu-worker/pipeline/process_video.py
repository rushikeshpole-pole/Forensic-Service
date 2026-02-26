from __future__ import annotations
import logging
import os
import threading
from typing import Callable, List, Optional, Tuple

import numpy as np

from models.base_models import Detection
from models.detectors.yoloe_detector import VEHICLE_CLASSES
from models.model_manager import ModelManager
from pipeline.georef_math import crop_from_bbox, normalize_bbox, pixel_to_gps
from storage.mongodb_client import MongoDBClient
from storage.qdrant_client import (
    PERSON_REID_COLLECTION,
    VEHICLE_REID_COLLECTION,
    QdrantStorageClient,
)
from utils.ffmpeg_utils import extract_srt, stream_frames, _get_video_dimensions
from utils.srt_parser import SrtFrame, find_nearest_srt

logger = logging.getLogger(__name__)

VIDEO_BATCH_SIZE = int(os.environ.get("VIDEO_BATCH_SIZE", "8"))
PROGRESS_UPDATE_INTERVAL = 50  # publish progress every N frames


def _process_batch(
    task: dict,
    models: ModelManager,
    qdrant: QdrantStorageClient,
    frames_batch: List[np.ndarray],
    timestamps_batch: List[float],
    srt_frames: List[SrtFrame],
    config: dict,
    thumbnail_url: str,
    stats: dict,
) -> None:
    """
    Process one batch of video frames:
      - detect_batch
      - normalize + GPS per detection
      - encode frame embeddings (CLIP)
      - ReID encode (OSNet)
      - Qdrant upserts

    Mutates stats dict in-place.
    """
    if not frames_batch:
        return

    metadata = task.get("metadata", {})
    run_detection = config.get("run_detection", True)
    run_reid = config.get("run_reid", True)
    reid_type = config.get("reid_type", "both")
    run_frame_embedding = config.get("run_frame_embedding", True)

    # -- Detection batch --
    all_detections: List[List[Detection]] = []
    if run_detection and models.detector is not None:
        all_detections = models.detector.detect_batch(frames_batch)
    else:
        all_detections = [[] for _ in frames_batch]

    # -- Normalize bboxes and compute per-detection GPS --
    for i, (frame, dets, t_s) in enumerate(zip(frames_batch, all_detections, timestamps_batch)):
        img_h, img_w = frame.shape[:2]
        srt_f = find_nearest_srt(srt_frames, t_s)

        # Build metadata for GPS calc from SRT or static metadata
        geo_meta = dict(metadata)
        geo_meta["img_width"] = img_w
        geo_meta["img_height"] = img_h
        if srt_f is not None:
            geo_meta["lat"] = srt_f.lat
            geo_meta["lon"] = srt_f.lon
            geo_meta["alt"] = srt_f.alt
            geo_meta["gimbal_yaw"] = srt_f.gimbal_yaw
            geo_meta["gimbal_pitch"] = srt_f.gimbal_pitch
            geo_meta["gimbal_roll"] = 0.0

        for det in dets:
            det.bbox_norm = normalize_bbox(det.bbox_px, frame.shape)
            cx = (det.bbox_px[0] + det.bbox_px[2]) / 2.0
            cy = (det.bbox_px[1] + det.bbox_px[3]) / 2.0
            det.gps = pixel_to_gps(cx, cy, geo_meta)

        stats["detections_found"] += len(dets)
        stats["persons_found"] += sum(1 for d in dets if d.class_name == "person")
        stats["vehicles_found"] += sum(1 for d in dets if d.class_name in VEHICLE_CLASSES)

    # -- CLIP frame embeddings batch --
    if run_frame_embedding and models.frame_embedder is not None:
        frame_vectors = models.frame_embedder.encode_image_batch(frames_batch)  # (N, 512)
        qdrant.upsert_frame_batch(
            task=task,
            frame_vectors=frame_vectors.tolist(),
            detections_list=all_detections,
            timestamps=timestamps_batch,
            srt_frames=[find_nearest_srt(srt_frames, t) for t in timestamps_batch],
            thumbnail_url=thumbnail_url,
        )
        stats["embeddings_stored"] += len(frames_batch)

    # -- ReID batch per frame --
    if run_reid:
        for i, (frame, dets, t_s) in enumerate(
            zip(frames_batch, all_detections, timestamps_batch)
        ):
            srt_f = find_nearest_srt(srt_frames, t_s)

            # Person ReID
            if models.person_reid is not None and reid_type in ("person", "both"):
                person_dets = [d for d in dets if d.class_name == "person"]
                if person_dets:
                    crops = [crop_from_bbox(frame, d.bbox_px) for d in person_dets]
                    vecs = models.person_reid.encode_batch(crops)
                    qdrant.upsert_reid_batch(
                        task=task,
                        detections=person_dets,
                        reid_vectors=vecs.tolist(),
                        t_s=t_s,
                        collection_name=PERSON_REID_COLLECTION,
                        srt_frame=srt_f,
                        thumbnail_url=thumbnail_url,
                    )
                    stats["embeddings_stored"] += len(person_dets)

            # Vehicle ReID
            if models.vehicle_reid is not None and reid_type in ("vehicle", "both"):
                vehicle_dets = [d for d in dets if d.class_name in VEHICLE_CLASSES]
                if vehicle_dets:
                    crops = [crop_from_bbox(frame, d.bbox_px) for d in vehicle_dets]
                    vecs = models.vehicle_reid.encode_batch(crops)
                    qdrant.upsert_reid_batch(
                        task=task,
                        detections=vehicle_dets,
                        reid_vectors=vecs.tolist(),
                        t_s=t_s,
                        collection_name=VEHICLE_REID_COLLECTION,
                        srt_frame=srt_f,
                        thumbnail_url=thumbnail_url,
                    )
                    stats["embeddings_stored"] += len(vehicle_dets)

    stats["frames_processed"] += len(frames_batch)


def process_video(
    task: dict,
    models: ModelManager,
    qdrant: QdrantStorageClient,
    mongodb: MongoDBClient,
    redis_client,
    status_pub: Callable[[dict], None],
) -> None:
    """
    Full processing pipeline for a drone video.

    Steps:
        1. Extract SRT telemetry (with Redis caching)
        2. Get video dimensions via ffprobe
        3. Stream frames at sample_fps via ffmpeg subprocess
        4. Process in batches of VIDEO_BATCH_SIZE
        5. Publish progress every PROGRESS_UPDATE_INTERVAL frames
        6. Upsert all vectors to Qdrant
        7. Update MongoDB
        8. Publish final status
    """
    task_id = task["task_id"]
    job_id = task["job_id"]
    media_id = task["media_id"]
    data_url = task["data_url"]
    thumbnail_url = task.get("thumbnail_url", data_url)
    metadata = task.get("metadata", {})
    config = task.get("config", {})
    org_id = task.get("org_id", "")
    sample_fps = float(config.get("video_sample_fps", 2))

    stats = {
        "detections_found": 0,
        "persons_found": 0,
        "vehicles_found": 0,
        "frames_processed": 0,
        "embeddings_stored": 0,
    }

    def publish_status(stage: str, pct: int, status: str = "processing", error=None):
        status_pub({
            "job_id": job_id,
            "task_id": task_id,
            "media_id": media_id,
            "status": status,
            "stage": stage,
            "progress_pct": pct,
            "stats": dict(stats),
            "error": error,
        })

    try:
        publish_status("detecting", 5)

        # ---------------------------------------------------------------
        # Step 1: Extract SRT in background thread
        # ---------------------------------------------------------------
        srt_result: List[SrtFrame] = []
        srt_event = threading.Event()

        def fetch_srt():
            try:
                frames = extract_srt(data_url, media_id, redis_client)
                srt_result.extend(frames)
                logger.info(f"SRT loaded: {len(srt_result)} frames")
            except Exception as e:
                logger.warning(f"SRT extraction failed (non-fatal): {e}")
            finally:
                srt_event.set()

        srt_thread = threading.Thread(target=fetch_srt, daemon=True)
        srt_thread.start()

        # ---------------------------------------------------------------
        # Step 2: Get video dimensions
        # ---------------------------------------------------------------
        logger.info(f"Getting video dimensions for media_id={media_id}")
        try:
            vid_w, vid_h = _get_video_dimensions(data_url)
        except Exception as e:
            logger.warning(f"Could not get video dims, using metadata: {e}")
            vid_w = int(metadata.get("img_width", 1920))
            vid_h = int(metadata.get("img_height", 1080))

        logger.info(f"Video dimensions: {vid_w}x{vid_h}, sample_fps={sample_fps}")

        # Wait for SRT (max 30s) before starting frames to ensure GPS availability
        srt_event.wait(timeout=30)

        # ---------------------------------------------------------------
        # Step 3+4: Stream frames and process in batches
        # ---------------------------------------------------------------
        frames_batch: List[np.ndarray] = []
        timestamps_batch: List[float] = []

        frame_gen = stream_frames(data_url, sample_fps, vid_w, vid_h)

        for frame_rgb, t_s in frame_gen:
            frames_batch.append(frame_rgb)
            timestamps_batch.append(t_s)

            if len(frames_batch) >= VIDEO_BATCH_SIZE:
                _process_batch(
                    task=task,
                    models=models,
                    qdrant=qdrant,
                    frames_batch=frames_batch,
                    timestamps_batch=timestamps_batch,
                    srt_frames=srt_result,
                    config=config,
                    thumbnail_url=thumbnail_url,
                    stats=stats,
                )
                frames_batch = []
                timestamps_batch = []

                # Progress update every N frames
                if stats["frames_processed"] % PROGRESS_UPDATE_INTERVAL == 0:
                    pct = min(90, int(stats["frames_processed"] / max(1, sample_fps * 60) * 90))
                    publish_status("detecting", pct)

        # Process remaining frames in last partial batch
        if frames_batch:
            _process_batch(
                task=task,
                models=models,
                qdrant=qdrant,
                frames_batch=frames_batch,
                timestamps_batch=timestamps_batch,
                srt_frames=srt_result,
                config=config,
                thumbnail_url=thumbnail_url,
                stats=stats,
            )

        logger.info(f"Video processing complete: frames={stats['frames_processed']} "
                    f"detections={stats['detections_found']} embedded={stats['embeddings_stored']}")

        # ---------------------------------------------------------------
        # Step 7: Update MongoDB
        # ---------------------------------------------------------------
        publish_status("storing", 95)
        mongodb.update_job_status(job_id, inc_done=1)
        mongodb.set_media_indexed(media_id, org_id, stats)

        publish_status("storing", 100, status="done")

    except Exception as e:
        logger.exception(f"process_video failed: task_id={task_id} error={e}")
        mongodb.update_job_status(job_id, inc_failed=1, error=str(e))
        mongodb.mark_media_failed(media_id, str(e))
        publish_status("storing", 0, status="failed", error=str(e))
