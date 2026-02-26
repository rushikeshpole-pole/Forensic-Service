from __future__ import annotations
import io
import logging
import time
from typing import Callable, Optional

import numpy as np
import requests
from PIL import Image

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

logger = logging.getLogger(__name__)


def _download_image(url: str) -> np.ndarray:
    """
    Download an image from a presigned URL and return as RGB numpy array.
    No disk writes -- fully in-memory using BytesIO.
    """
    logger.info(f"Downloading image: {url[:80]}...")
    headers = {"User-Agent": "ForensicGPUWorker/1.0"}
    resp = requests.get(url, timeout=60, headers=headers)
    resp.raise_for_status()
    img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    return np.array(img, dtype=np.uint8)


def process_image(
    task: dict,
    models: ModelManager,
    qdrant: QdrantStorageClient,
    mongodb: MongoDBClient,
    status_pub: Callable[[dict], None],
) -> None:
    """
    Full processing pipeline for a single drone image.

    Steps:
        1. Download image from presigned URL (no S3 access)
        2. Run YOLO detection
        3. Normalize bboxes, compute per-detection GPS
        4. Run CLIP frame embedding
        5. Run OSNet ReID for persons and vehicles
        6. Upsert all vectors to Qdrant
        7. Update MongoDB job status
        8. Publish final status message
    """
    task_id = task["task_id"]
    job_id = task["job_id"]
    media_id = task["media_id"]
    data_url = task["data_url"]
    thumbnail_url = task.get("thumbnail_url", data_url)
    metadata = task.get("metadata", {})
    config = task.get("config", {})
    org_id = task.get("org_id", "")

    run_detection = config.get("run_detection", True)
    run_reid = config.get("run_reid", True)
    reid_type = config.get("reid_type", "both")  # "person", "vehicle", "both"
    run_frame_embedding = config.get("run_frame_embedding", True)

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
            "stats": stats,
            "error": error,
        })

    try:
        # ----------------------------------------------------------------
        # Step 1: Download image
        # ----------------------------------------------------------------
        publish_status("downloading", 5)
        image_rgb = _download_image(data_url)
        img_h, img_w = image_rgb.shape[:2]
        logger.info(f"Image downloaded: {img_w}x{img_h} for media_id={media_id}")

        # ----------------------------------------------------------------
        # Step 2: Detect objects
        # ----------------------------------------------------------------
        detections = []
        if run_detection and models.detector is not None:
            publish_status("detecting", 20)
            detections = models.detector.detect(image_rgb)
            logger.info(f"Detection: {len(detections)} objects found")

        # ----------------------------------------------------------------
        # Step 3: Normalize bboxes + compute GPS per detection
        # ----------------------------------------------------------------
        person_detections = []
        vehicle_detections = []

        for det in detections:
            det.bbox_norm = normalize_bbox(det.bbox_px, image_rgb.shape)

            # Compute GPS at bbox center
            cx_px = (det.bbox_px[0] + det.bbox_px[2]) / 2.0
            cy_px = (det.bbox_px[1] + det.bbox_px[3]) / 2.0
            det.gps = pixel_to_gps(cx_px, cy_px, {
                **metadata,
                "img_width": img_w,
                "img_height": img_h,
            })

            if det.class_name == "person":
                person_detections.append(det)
            elif det.class_name in VEHICLE_CLASSES:
                vehicle_detections.append(det)

        stats["detections_found"] = len(detections)
        stats["persons_found"] = len(person_detections)
        stats["vehicles_found"] = len(vehicle_detections)

        # ----------------------------------------------------------------
        # Step 4: CLIP frame embedding
        # ----------------------------------------------------------------
        frame_vector = None
        if run_frame_embedding and models.frame_embedder is not None:
            publish_status("embedding_clip", 50)
            frame_vector = models.frame_embedder.encode_image(image_rgb)
            logger.info(f"CLIP frame embedding computed, shape={frame_vector.shape}")

        # ----------------------------------------------------------------
        # Step 5: Upsert frame point to Qdrant
        # ----------------------------------------------------------------
        if frame_vector is not None:
            qdrant.upsert_frame_point(
                task=task,
                frame_vector=frame_vector.tolist(),
                detections=detections,
                t_s=None,  # None for images
                srt_frame=None,
                thumbnail_url=thumbnail_url,
            )
            stats["embeddings_stored"] += 1
            logger.info(f"Frame point upserted to Qdrant frames collection")

        # ----------------------------------------------------------------
        # Step 6: ReID for persons
        # ----------------------------------------------------------------
        publish_status("embedding_reid", 70)

        if run_reid and models.person_reid is not None:
            reid_run = reid_type in ("person", "both")
            if reid_run and person_detections:
                person_crops = [
                    crop_from_bbox(image_rgb, d.bbox_px)
                    for d in person_detections
                ]
                reid_vectors = models.person_reid.encode_batch(person_crops)
                qdrant.upsert_reid_batch(
                    task=task,
                    detections=person_detections,
                    reid_vectors=reid_vectors.tolist(),
                    t_s=None,
                    collection_name=PERSON_REID_COLLECTION,
                    srt_frame=None,
                    thumbnail_url=thumbnail_url,
                )
                stats["embeddings_stored"] += len(person_detections)
                logger.info(f"Person ReID: {len(person_detections)} embeddings upserted")

        # ----------------------------------------------------------------
        # Step 7: ReID for vehicles
        # ----------------------------------------------------------------
        if run_reid and models.vehicle_reid is not None:
            reid_run = reid_type in ("vehicle", "both")
            if reid_run and vehicle_detections:
                vehicle_crops = [
                    crop_from_bbox(image_rgb, d.bbox_px)
                    for d in vehicle_detections
                ]
                reid_vectors = models.vehicle_reid.encode_batch(vehicle_crops)
                qdrant.upsert_reid_batch(
                    task=task,
                    detections=vehicle_detections,
                    reid_vectors=reid_vectors.tolist(),
                    t_s=None,
                    collection_name=VEHICLE_REID_COLLECTION,
                    srt_frame=None,
                    thumbnail_url=thumbnail_url,
                )
                stats["embeddings_stored"] += len(vehicle_detections)
                logger.info(f"Vehicle ReID: {len(vehicle_detections)} embeddings upserted")

        stats["frames_processed"] = 1

        # ----------------------------------------------------------------
        # Step 8: Update MongoDB
        # ----------------------------------------------------------------
        publish_status("storing", 90)
        mongodb.update_job_status(job_id, inc_done=1)
        mongodb.set_media_indexed(media_id, org_id, stats)

        # ----------------------------------------------------------------
        # Done
        # ----------------------------------------------------------------
        publish_status("storing", 100, status="done")
        logger.info(f"Image processing complete: media_id={media_id} stats={stats}")

    except Exception as e:
        logger.exception(f"process_image failed: task_id={task_id} error={e}")
        mongodb.update_job_status(job_id, inc_failed=1, error=str(e))
        mongodb.mark_media_failed(media_id, str(e))
        publish_status("storing", 0, status="failed", error=str(e))
