from __future__ import annotations
import json
import logging
import os
import pickle
from typing import Any, List, Optional

import redis

from utils.srt_parser import SrtFrame

logger = logging.getLogger(__name__)

SRT_CACHE_TTL = 3600 * 24  # 24 hours


class RedisClient:
    """
    Thin wrapper around redis-py for the forensic worker.
    Supports both local Docker (redis://) and cloud TLS (rediss://) via env URL.
    """

    def __init__(self, redis_url: Optional[str] = None):
        url = redis_url or os.environ["REDIS_URL"]
        self._client = redis.from_url(url, decode_responses=False)
        logger.info("Redis client initialized")

    def get(self, key: str) -> Optional[bytes]:
        """Get raw bytes value by key. Returns None if not found."""
        try:
            return self._client.get(key)
        except Exception as e:
            logger.warning(f"Redis GET error key={key}: {e}")
            return None

    def set(self, key: str, value: Any, ex: Optional[int] = None) -> None:
        """Set a key. value can be str, bytes, or anything pickle-able."""
        try:
            if isinstance(value, (str, bytes)):
                self._client.set(key, value, ex=ex)
            else:
                self._client.set(key, pickle.dumps(value), ex=ex)
        except Exception as e:
            logger.warning(f"Redis SET error key={key}: {e}")

    def setex(self, key: str, ttl: int, value: Any) -> None:
        """Set with expiry in seconds."""
        self.set(key, value, ex=ttl)

    def delete(self, key: str) -> None:
        try:
            self._client.delete(key)
        except Exception as e:
            logger.warning(f"Redis DELETE error key={key}: {e}")

    # --- SRT cache helpers ---

    def get_srt_cache(self, media_id: str) -> Optional[List[SrtFrame]]:
        """Return cached SRT frames for a media_id, or None if not cached."""
        key = f"srt:{media_id}"
        raw = self.get(key)
        if raw is None:
            return None
        try:
            return pickle.loads(raw)
        except Exception as e:
            logger.warning(f"Could not deserialize SRT cache for {media_id}: {e}")
            return None

    def set_srt_cache(self, media_id: str, frames: List[SrtFrame]) -> None:
        """Cache SRT frames for a media_id with 24h TTL."""
        key = f"srt:{media_id}"
        try:
            self._client.setex(key, SRT_CACHE_TTL, pickle.dumps(frames))
            logger.debug(f"Cached {len(frames)} SRT frames for media_id={media_id}")
        except Exception as e:
            logger.warning(f"Could not cache SRT for {media_id}: {e}")

    def ping(self) -> bool:
        """Health check. Returns True if connected."""
        try:
            return self._client.ping()
        except Exception:
            return False
