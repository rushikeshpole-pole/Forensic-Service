from __future__ import annotations
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

from qdrant_client import QdrantClient as _QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
)

from models.base_models import Detection
from utils.srt_parser import SrtFrame

logger = logging.getLogger(__name__)

FRAMES_COLLECTION = os.environ.get("FRAMES_COLLECTION", "frames")
PERSON_REID_COLLECTION = os.environ.get("PERSON_REID_COLLECTION", "person_reid")
VEHICLE_REID_COLLECTION = os.environ.get("VEHICLE_REID_COLLECTION", "vehicle_reid")


class QdrantStorageClient:
    """
    Qdrant client for the forensic worker.
    Supports both local Docker (http://qdrant:6333) and Qdrant Cloud (https://...) via env URL.

    Collections:
        frames:        named vector "clip", size=512, Distance.COSINE
        person_reid:   named vector "reid", size=512, Distance.COSINE
        vehicle_reid:  named vector "reid", size=512, Distance.COSINE

    All upserts use wait=False for non-blocking async behavior.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        qdrant_url = url or os.environ["QDRANT_URL"]
        qdrant_key = api_key or os.environ.get("QDRANT_API_KEY") or None
        self._client = _QdrantClient(
            url=qdrant_url,
            api_key=qdrant_key if qdrant_key else None,
        )
        logger.info("Qdrant client initialized")

    # ------------------------------------------------------------------
    # Frame upserts
    # ------------------------------------------------------------------

    def upsert_frame_point(
        self,
        task: dict,
        frame_vector: List[float],
        detections: List[Detection],
        t_s: Optional[float],
        srt_frame: Optional[SrtFrame],
        thumbnail_url: str,
    ) -> None:
        """
        Upsert a single frame embedding point into the frames collection.
        """
        metadata = task.get("metadata", {})
        org_id = task.get("org_id", "")
        media_id = task["media_id"]

        # Use SRT GPS for video frames if available
        if srt_frame is not None:
            drone_lat = srt_frame.lat
            drone_lon = srt_frame.lon
            drone_alt = srt_frame.alt
        else:
            drone_lat = metadata.get("lat", 0.0)
            drone_lon = metadata.get("lon", 0.0)
            drone_alt = metadata.get("alt", 0.0)

        det_list = []
        for d in detections:
            det_list.append({
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "bbox": [round(v, 6) for v in d.bbox_norm],
                "gps": d.gps,
            })

        source_type = "image" if task.get("file_type") == "image" else "video_frame"

        payload = {
            "media_id": media_id,
            "org_id": org_id,
            "source_type": source_type,
            "t_s": t_s,
            "detections": det_list,
            "thumbnail_url": thumbnail_url,
            "drone_lat": drone_lat,
            "drone_lon": drone_lon,
            "drone_alt": drone_alt,
            "capture_timestamp": metadata.get("capture_timestamp"),
        }

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector={"clip": [float(v) for v in frame_vector]},
            payload=payload,
        )

        self._client.upsert(
            collection_name=FRAMES_COLLECTION,
            points=[point],
            wait=False,
        )

    def upsert_frame_batch(
        self,
        task: dict,
        frame_vectors: List[List[float]],
        detections_list: List[List[Detection]],
        timestamps: List[Optional[float]],
        srt_frames: List[Optional[SrtFrame]],
        thumbnail_url: str,
    ) -> None:
        """
        Batch upsert multiple frame points. More efficient than single upserts.
        """
        if not frame_vectors:
            return

        metadata = task.get("metadata", {})
        org_id = task.get("org_id", "")
        media_id = task["media_id"]
        source_type = "image" if task.get("file_type") == "image" else "video_frame"

        points = []
        for i, (vec, dets, t_s, srt_f) in enumerate(
            zip(frame_vectors, detections_list, timestamps, srt_frames)
        ):
            if srt_f is not None:
                drone_lat, drone_lon, drone_alt = srt_f.lat, srt_f.lon, srt_f.alt
            else:
                drone_lat = metadata.get("lat", 0.0)
                drone_lon = metadata.get("lon", 0.0)
                drone_alt = metadata.get("alt", 0.0)

            det_list = []
            for d in dets:
                det_list.append({
                    "class_name": d.class_name,
                    "confidence": round(d.confidence, 4),
                    "bbox": [round(v, 6) for v in d.bbox_norm],
                    "gps": d.gps,
                })

            payload = {
                "media_id": media_id,
                "org_id": org_id,
                "source_type": source_type,
                "t_s": t_s,
                "detections": det_list,
                "thumbnail_url": thumbnail_url,
                "drone_lat": drone_lat,
                "drone_lon": drone_lon,
                "drone_alt": drone_alt,
                "capture_timestamp": metadata.get("capture_timestamp"),
            }
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector={"clip": [float(v) for v in vec]},
                payload=payload,
            ))

        self._client.upsert(
            collection_name=FRAMES_COLLECTION,
            points=points,
            wait=False,
        )

    # ------------------------------------------------------------------
    # ReID upserts
    # ------------------------------------------------------------------

    def upsert_reid_point(
        self,
        task: dict,
        det: Detection,
        reid_vector: List[float],
        t_s: Optional[float],
        collection_name: str,
        srt_frame: Optional[SrtFrame],
        thumbnail_url: str,
    ) -> None:
        """
        Upsert a single ReID embedding point.
        """
        metadata = task.get("metadata", {})
        org_id = task.get("org_id", "")

        if srt_frame is not None:
            drone_lat, drone_lon = srt_frame.lat, srt_frame.lon
        else:
            drone_lat = metadata.get("lat", 0.0)
            drone_lon = metadata.get("lon", 0.0)

        payload = {
            "media_id": task["media_id"],
            "org_id": org_id,
            "t_s": t_s,
            "bbox": [round(v, 6) for v in det.bbox_norm],
            "gps": det.gps,
            "confidence": round(det.confidence, 4),
            "thumbnail_url": thumbnail_url,
            "drone_lat": drone_lat,
            "drone_lon": drone_lon,
        }

        point = PointStruct(
            id=str(uuid.uuid4()),
            vector={"reid": [float(v) for v in reid_vector]},
            payload=payload,
        )

        self._client.upsert(
            collection_name=collection_name,
            points=[point],
            wait=False,
        )

    def upsert_reid_batch(
        self,
        task: dict,
        detections: List[Detection],
        reid_vectors: List[List[float]],
        t_s: Optional[float],
        collection_name: str,
        srt_frame: Optional[SrtFrame],
        thumbnail_url: str,
    ) -> None:
        """
        Batch upsert multiple ReID points for one frame.
        """
        if not detections:
            return

        metadata = task.get("metadata", {})
        org_id = task.get("org_id", "")

        if srt_frame is not None:
            drone_lat, drone_lon = srt_frame.lat, srt_frame.lon
        else:
            drone_lat = metadata.get("lat", 0.0)
            drone_lon = metadata.get("lon", 0.0)

        points = []
        for det, reid_vec in zip(detections, reid_vectors):
            payload = {
                "media_id": task["media_id"],
                "org_id": org_id,
                "t_s": t_s,
                "bbox": [round(v, 6) for v in det.bbox_norm],
                "gps": det.gps,
                "confidence": round(det.confidence, 4),
                "thumbnail_url": thumbnail_url,
                "drone_lat": drone_lat,
                "drone_lon": drone_lon,
            }
            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector={"reid": [float(v) for v in reid_vec]},
                payload=payload,
            ))

        self._client.upsert(
            collection_name=collection_name,
            points=points,
            wait=False,
        )

    def count(self, collection_name: str) -> int:
        """Return number of points in a collection (for testing)."""
        try:
            result = self._client.count(collection_name)
            return result.count
        except Exception as e:
            logger.warning(f"Qdrant count error: {e}")
            return -1
