from __future__ import annotations
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from pymongo import MongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)


class MongoDBClient:
    """
    MongoDB client for the forensic worker.
    Supports both local Docker (mongodb://) and Atlas (mongodb+srv://) via env URL.
    Updates job status and marks media as indexed after processing.
    """

    def __init__(self, mongodb_url: Optional[str] = None):
        url = mongodb_url or os.environ["MONGODB_URL"]
        self._client = MongoClient(url, serverSelectionTimeoutMS=10000)
        self._db = self._client["forensic_gallery"]
        self._jobs = self._db["indexing_jobs"]
        self._media = self._db["indexed_media"]
        logger.info("MongoDB client initialized")

    def update_job_status(
        self,
        job_id: str,
        inc_done: int = 0,
        inc_failed: int = 0,
        error: Optional[str] = None,
    ) -> None:
        """
        Increment done/failed counters on an indexing job document.
        Sets job status to 'completed' or 'failed' when total is reached.
        """
        try:
            update: Dict[str, Any] = {
                "$inc": {},
                "$set": {"updated_at": datetime.now(timezone.utc)},
            }
            if inc_done > 0:
                update["$inc"]["tasks_done"] = inc_done
            if inc_failed > 0:
                update["$inc"]["tasks_failed"] = inc_failed
                update["$set"]["last_error"] = error or "unknown error"

            self._jobs.update_one({"job_id": job_id}, update, upsert=False)

        except PyMongoError as e:
            logger.error(f"MongoDB update_job_status failed job_id={job_id}: {e}")

    def set_media_indexed(
        self,
        media_id: str,
        org_id: str,
        stats: dict,
    ) -> None:
        """
        Upsert an indexed_media document recording what was found and stored.
        """
        try:
            doc = {
                "$set": {
                    "media_id": media_id,
                    "org_id": org_id,
                    "indexed_at": datetime.now(timezone.utc),
                    "stats": stats,
                    "status": "indexed",
                }
            }
            self._media.update_one({"media_id": media_id}, doc, upsert=True)
        except PyMongoError as e:
            logger.error(f"MongoDB set_media_indexed failed media_id={media_id}: {e}")

    def mark_media_failed(self, media_id: str, error: str) -> None:
        """Mark a media item as failed in the indexed_media collection."""
        try:
            self._media.update_one(
                {"media_id": media_id},
                {
                    "$set": {
                        "status": "failed",
                        "error": error,
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
                upsert=True,
            )
        except PyMongoError as e:
            logger.error(f"MongoDB mark_media_failed failed media_id={media_id}: {e}")

    def ping(self) -> bool:
        """Health check."""
        try:
            self._client.admin.command("ping")
            return True
        except Exception:
            return False
