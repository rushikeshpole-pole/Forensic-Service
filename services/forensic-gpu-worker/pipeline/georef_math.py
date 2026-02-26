from __future__ import annotations
import math
from typing import List

import numpy as np


def pixel_to_gps(px: float, py: float, metadata: dict) -> dict:
    """
    Convert pixel coordinates to GPS lat/lon using DJI gimbal angles.

    Uses ZYX Euler rotation: Yaw (Z) -> Pitch (Y) -> Roll (X).
    Roll is always 0.0 for DJI drones.
    Assumes flat ground at drone altitude below.

    Args:
        px: Pixel x coordinate (column)
        py: Pixel y coordinate (row)
        metadata: dict with keys:
            dfov_deg (float): Diagonal field of view in degrees
            img_width (int): Image width in pixels
            img_height (int): Image height in pixels
            lat (float): Drone latitude in decimal degrees
            lon (float): Drone longitude in decimal degrees
            alt (float): Drone altitude in meters AGL
            gimbal_yaw (float): Gimbal yaw in degrees (0=North, 90=East)
            gimbal_pitch (float): Gimbal pitch in degrees (-90=nadir)
            gimbal_roll (float): Gimbal roll in degrees (always 0.0 for DJI)

    Returns:
        dict with "lat" and "lon" keys (float)
    """
    img_w = float(metadata["img_width"])
    img_h = float(metadata["img_height"])
    dfov_deg = float(metadata["dfov_deg"])
    drone_lat = float(metadata["lat"])
    drone_lon = float(metadata["lon"])
    drone_alt = float(metadata["alt"])
    yaw_deg = float(metadata.get("gimbal_yaw", 0.0))
    pitch_deg = float(metadata.get("gimbal_pitch", -90.0))
    # roll always 0.0 for DJI
    roll_deg = 0.0

    # --- Step 1: Compute HFOV and VFOV from DFOV and aspect ratio ---
    aspect = img_w / img_h
    dfov_rad = math.radians(dfov_deg)
    # dfov = 2 * atan(sqrt(tan(hfov/2)^2 + tan(vfov/2)^2))
    # Using: tan(dfov/2)^2 = tan(hfov/2)^2 + tan(vfov/2)^2
    #        tan(hfov/2) = aspect * tan(vfov/2)
    # => tan(dfov/2)^2 = (aspect^2 + 1) * tan(vfov/2)^2
    tan_vfov_half = math.tan(dfov_rad / 2.0) / math.sqrt(aspect ** 2 + 1.0)
    tan_hfov_half = aspect * tan_vfov_half

    # --- Step 2: Normalize pixel to [-1, 1] centered range ---
    # px=0 -> -1 (left), px=img_w -> +1 (right)
    # py=0 -> +1 (top), py=img_h -> -1 (bottom)  [image y inverted vs camera y]
    nx = (px - img_w / 2.0) / (img_w / 2.0)
    ny = -(py - img_h / 2.0) / (img_h / 2.0)

    # --- Step 3: Ray in camera coordinate frame ---
    # Camera: +X right, +Y up, -Z forward (into scene)
    rx = nx * tan_hfov_half
    ry = ny * tan_vfov_half
    rz = -1.0  # forward direction
    ray_cam = np.array([rx, ry, rz], dtype=np.float64)

    # --- Step 4: ZYX rotation matrix (Yaw -> Pitch -> Roll) ---
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)  # always 0

    # Rotation matrices (intrinsic, applied right-to-left for ZYX)
    # Rz (yaw around Z)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rz = np.array([
        [ cy, -sy, 0],
        [ sy,  cy, 0],
        [  0,   0, 1],
    ], dtype=np.float64)

    # Ry (pitch around Y)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([
        [ cp, 0, sp],
        [  0, 1,  0],
        [-sp, 0, cp],
    ], dtype=np.float64)

    # Rx (roll around X -- identity since roll=0)
    cr, sr = math.cos(roll), math.sin(roll)
    Rx = np.array([
        [1,   0,    0],
        [0,  cr,  -sr],
        [0,  sr,   cr],
    ], dtype=np.float64)

    # Combined rotation: R = Rz @ Ry @ Rx
    R = Rz @ Ry @ Rx

    # --- Step 5: Rotate ray to world NED frame ---
    # World frame: +X = North, +Y = East, +Z = Down
    # Camera frame to NED: camera +Z is forward (pitch dependent), etc.
    # We use the gimbal rotation to bring ray from camera to NED.
    ray_world = R @ ray_cam

    # --- Step 6: Find ground intersection ---
    # The ground plane is at Z = drone_alt (down = positive in NED)
    # Ray origin is drone position (0,0,0 relative).
    # Parametric: P = t * ray_world
    # Ground at P[2] = drone_alt (since Z-down and alt > 0)
    if abs(ray_world[2]) < 1e-9:
        # Ray nearly horizontal -- no ground intersection
        return {"lat": drone_lat, "lon": drone_lon}

    t = drone_alt / ray_world[2]

    if t < 0:
        # Ray points upward -- no ground intersection below
        return {"lat": drone_lat, "lon": drone_lon}

    # Ground offset in meters (North, East)
    north_m = t * ray_world[0]
    east_m = t * ray_world[1]

    # --- Step 7: Convert meter offset to GPS offset ---
    # 1 degree latitude ~ 111320 meters
    # 1 degree longitude ~ 111320 * cos(lat) meters
    delta_lat = north_m / 111320.0
    delta_lon = east_m / (111320.0 * math.cos(math.radians(drone_lat)))

    return {
        "lat": drone_lat + delta_lat,
        "lon": drone_lon + delta_lon,
    }


def normalize_bbox(det_bbox_px: List[float], img_shape: tuple) -> List[float]:
    """
    Convert pixel bbox [x1, y1, x2, y2] to normalized [0-1] coordinates.

    Args:
        det_bbox_px: [x1_px, y1_px, x2_px, y2_px] in pixel space
        img_shape: (height, width) or (height, width, channels) tuple

    Returns:
        [x1n, y1n, x2n, y2n] all in range [0.0, 1.0]
    """
    h, w = img_shape[0], img_shape[1]
    x1, y1, x2, y2 = det_bbox_px
    return [
        float(max(0.0, min(1.0, x1 / w))),
        float(max(0.0, min(1.0, y1 / h))),
        float(max(0.0, min(1.0, x2 / w))),
        float(max(0.0, min(1.0, y2 / h))),
    ]


def crop_from_bbox(image_rgb: np.ndarray, bbox_px: List[float]) -> np.ndarray:
    """
    Extract a crop from an image using pixel bbox.
    Returns a copy of the cropped region.
    """
    h, w = image_rgb.shape[:2]
    x1 = max(0, int(bbox_px[0]))
    y1 = max(0, int(bbox_px[1]))
    x2 = min(w, int(bbox_px[2]))
    y2 = min(h, int(bbox_px[3]))
    if x2 <= x1 or y2 <= y1:
        return image_rgb[0:1, 0:1].copy()
    return image_rgb[y1:y2, x1:x2].copy()
