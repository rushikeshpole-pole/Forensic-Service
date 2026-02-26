from __future__ import annotations
import bisect
import logging
import re
from dataclasses import dataclass
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SrtFrame:
    """
    Parsed metadata from a single DJI SRT subtitle entry.
    Represents telemetry at a specific video timestamp.
    """
    t_s: float              # timestamp in seconds from video start
    lat: float              # latitude decimal degrees
    lon: float              # longitude decimal degrees
    alt: float              # relative altitude in meters
    gimbal_yaw: float       # degrees (0=North, 90=East)
    gimbal_pitch: float     # degrees (-90=nadir)
    gimbal_roll: float = 0.0  # always 0.0 for DJI


# DJI SRT line example:
# [latitude: 18.5610000] [longitude: 73.6980000] [rel_alt: 98.100m abs_alt: 613.800m]
# [gb_yaw: 88.7 gb_pitch: -89.9 gb_roll: 0.0] [iso: 100] [shutter: 1/2000.0] ...
_LAT_RE = re.compile(r'\[latitude:\s*([-\d.]+)\]')
_LON_RE = re.compile(r'\[longitude:\s*([-\d.]+)\]')
_ALT_RE = re.compile(r'\[rel_alt:\s*([-\d.]+)m')
_YAW_RE = re.compile(r'gb_yaw:\s*([-\d.]+)')
_PITCH_RE = re.compile(r'gb_pitch:\s*([-\d.]+)')
_ROLL_RE = re.compile(r'gb_roll:\s*([-\d.]+)')

# Timecode: HH:MM:SS,mmm --> HH:MM:SS,mmm
_TC_RE = re.compile(r'(\d{2}):(\d{2}):(\d{2})[,\.](\d+)\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,\.](\d+)')


def _tc_to_seconds(h: str, m: str, s: str, ms: str) -> float:
    """Convert SRT timecode components to float seconds."""
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_dji_srt(srt_text: str) -> List[SrtFrame]:
    """
    Parse DJI-format SRT subtitle text into a list of SrtFrame objects.
    Entries without valid GPS data are skipped.

    DJI SRT block format:
        1
        00:00:00,000 --> 00:00:00,033
        [latitude: 18.561] [longitude: 73.698] [rel_alt: 100.0m abs_alt: 615.7m]
        [gb_yaw: 88.7 gb_pitch: -89.9 gb_roll: 0.0] ...

    Returns:
        List of SrtFrame sorted by t_s ascending.
    """
    frames: List[SrtFrame] = []
    blocks = srt_text.strip().split("\n\n")

    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue

        # Find timecode line
        tc_line = None
        for line in lines:
            m = _TC_RE.search(line)
            if m:
                tc_line = m
                break

        if tc_line is None:
            continue

        # Use start timecode
        t_s = _tc_to_seconds(
            tc_line.group(1), tc_line.group(2),
            tc_line.group(3), tc_line.group(4)
        )

        # Join remaining lines as data
        data = " ".join(lines[2:])

        m_lat = _LAT_RE.search(data)
        m_lon = _LON_RE.search(data)
        m_alt = _ALT_RE.search(data)
        m_yaw = _YAW_RE.search(data)
        m_pitch = _PITCH_RE.search(data)
        m_roll = _ROLL_RE.search(data)

        if not (m_lat and m_lon):
            continue  # skip blocks without GPS

        frames.append(SrtFrame(
            t_s=t_s,
            lat=float(m_lat.group(1)),
            lon=float(m_lon.group(1)),
            alt=float(m_alt.group(1)) if m_alt else 0.0,
            gimbal_yaw=float(m_yaw.group(1)) if m_yaw else 0.0,
            gimbal_pitch=float(m_pitch.group(1)) if m_pitch else -90.0,
            gimbal_roll=0.0,  # always 0 for DJI
        ))

    frames.sort(key=lambda f: f.t_s)
    logger.debug(f"Parsed {len(frames)} SRT frames")
    return frames


def find_nearest_srt(frames: List[SrtFrame], t_s: float) -> Optional[SrtFrame]:
    """
    Find the SrtFrame with the closest timestamp to t_s using binary search.
    Assumes frames is sorted by t_s ascending.

    Args:
        frames: Sorted list of SrtFrame objects
        t_s: Target timestamp in seconds

    Returns:
        Nearest SrtFrame or None if list is empty
    """
    if not frames:
        return None

    times = [f.t_s for f in frames]
    idx = bisect.bisect_left(times, t_s)

    if idx == 0:
        return frames[0]
    if idx >= len(frames):
        return frames[-1]

    # Compare neighbors
    before = frames[idx - 1]
    after = frames[idx]
    if (t_s - before.t_s) <= (after.t_s - t_s):
        return before
    return after
