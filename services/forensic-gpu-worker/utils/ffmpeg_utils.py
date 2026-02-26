from __future__ import annotations
import io
import json
import logging
import subprocess
from typing import Generator, List, Optional, Tuple

import numpy as np
import requests

from utils.srt_parser import SrtFrame, parse_dji_srt

logger = logging.getLogger(__name__)


def _get_video_dimensions(data_url: str) -> Tuple[int, int]:
    """
    Use ffprobe to get video width and height from a URL.
    Returns (width, height).
    """
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        data_url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    info = json.loads(result.stdout)
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            return int(stream["width"]), int(stream["height"])
    raise RuntimeError(f"No video stream found in: {data_url}")


def extract_srt(
    data_url: str,
    media_id: str,
    redis_client=None,
) -> List[SrtFrame]:
    """
    Extract DJI SRT subtitle stream from a video URL using ffmpeg.
    Caches result in Redis under key "srt:{media_id}".

    Args:
        data_url: Presigned URL to the video file
        media_id: Unique media identifier for cache key
        redis_client: Optional RedisClient instance for caching

    Returns:
        List of SrtFrame objects (may be empty if no subtitle stream)
    """
    # Check cache first
    if redis_client is not None:
        cached = redis_client.get_srt_cache(media_id)
        if cached is not None:
            logger.info(f"SRT cache hit for media_id={media_id}")
            return cached

    logger.info(f"Extracting SRT from video: media_id={media_id}")

    cmd = [
        "ffmpeg", "-i", data_url,
        "-map", "0:s:0",          # select first subtitle stream
        "-f", "srt",               # output format
        "-",                       # pipe to stdout
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        srt_text = result.stdout
    except subprocess.TimeoutExpired:
        logger.warning(f"SRT extraction timed out for media_id={media_id}")
        return []
    except Exception as e:
        logger.warning(f"SRT extraction failed: {e}")
        return []

    if not srt_text.strip():
        logger.info(f"No SRT subtitle stream found for media_id={media_id}")
        return []

    frames = parse_dji_srt(srt_text)
    logger.info(f"Extracted {len(frames)} SRT frames for media_id={media_id}")

    # Cache in Redis
    if redis_client is not None:
        try:
            redis_client.set_srt_cache(media_id, frames)
        except Exception as e:
            logger.warning(f"Could not cache SRT in Redis: {e}")

    return frames


def stream_frames(
    data_url: str,
    sample_fps: float,
    width: int,
    height: int,
) -> Generator[Tuple[np.ndarray, float], None, None]:
    """
    Stream video frames as RGB numpy arrays using ffmpeg subprocess.
    Yields (frame_rgb, timestamp_seconds) tuples.

    No disk writes. Frames are piped in-memory via rawvideo rgb24 format.

    Args:
        data_url: Presigned URL to the video file
        sample_fps: Target frames per second to sample (e.g. 1, 2)
        width: Video width in pixels
        height: Video height in pixels

    Yields:
        (frame_rgb, t_s): HxWx3 uint8 numpy array and float seconds
    """
    frame_size = width * height * 3  # bytes per frame (RGB24)

    # Build ffmpeg command to output rawvideo rgb24
    cmd = [
        "ffmpeg",
        "-i", data_url,
        "-vf", f"fps={sample_fps}",   # sample at target FPS
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-an",                          # no audio
        "-",                            # pipe to stdout
    ]

    logger.info(f"Starting ffmpeg frame stream: fps={sample_fps} size={width}x{height}")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=frame_size * 4,
    )

    frame_index = 0
    try:
        while True:
            raw = proc.stdout.read(frame_size)
            if len(raw) < frame_size:
                break  # end of stream

            frame_rgb = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            t_s = frame_index / sample_fps

            yield frame_rgb, t_s
            frame_index += 1

    except Exception as e:
        logger.error(f"Error streaming frames: {e}")
    finally:
        proc.stdout.close()
        proc.wait()
        logger.info(f"Frame stream complete. Total frames yielded: {frame_index}")
