"""
Georeferencing utilities for drone frame analysis.
===================================================
Maps image pixels to real-world lat/lon coordinates using the pinhole camera model,
drone attitude, gimbal orientation, and camera intrinsics.

Coordinate systems:
  - NED (North-East-Down): Drone body frame when level and heading North.
  - ENU (East-North-Up): Local tangent plane used for ground intersection math.
  - Camera (OpenCV): X=right, Y=down, Z=forward (optical axis).

Assumptions:
  - Flat terrain (ground plane at z=0 in ENU, no DEM).
  - focal_eq values in CAMERA_SPECS are 35mm-equivalent focal lengths.
  - DJI-standard angle conventions: yaw CW from North, pitch nose-up positive,
    roll right-wing-down positive, gimbal pitch -90 = nadir.
"""

import math
import numpy as np

# ── Camera specifications per drone model ────────────────────────────────
# width/height: native sensor resolution in pixels
# sensor_w/sensor_h: physical sensor dimensions in mm
# focal_eq: 35mm-equivalent focal length in mm
CAMERA_SPECS = {
    "DJI Matrice 3D (Wide)":       {"width": 5280, "height": 3956, "sensor_w": 17.3, "sensor_h": 13.0, "focal_eq": 24.0},
    "DJI Matrice 3D (Tele)":       {"width": 4000, "height": 3000, "sensor_w": 6.4,  "sensor_h": 4.8,  "focal_eq": 162.0},
    "DJI Matrice 4TD (Wide)":      {"width": 8064, "height": 6048, "sensor_w": 17.3, "sensor_h": 13.0, "focal_eq": 24.0},
    "DJI Matrice 4TD (Tele)":      {"width": 4000, "height": 3000, "sensor_w": 6.4,  "sensor_h": 4.8,  "focal_eq": 113.0},
    "DJI Matrice 30T (Wide)":      {"width": 8000, "height": 6000, "sensor_w": 6.4,  "sensor_h": 4.8,  "focal_eq": 24.0},
    "DJI Matrice 30T (Tele)":      {"width": 8000, "height": 6000, "sensor_w": 6.4,  "sensor_h": 4.8,  "focal_eq": 113.0},  # Base for zoom range 113-405mm
    "DJI Matrice 30T (Thermal)":   {"width": 640,  "height": 512,  "sensor_w": 12.0, "sensor_h": 9.6,  "focal_eq": 40.0},   # Fixed focal, ignore zoom_factor
    "DJI Matrice 350 RTK (Wide)":  {"width": 8064, "height": 6048, "sensor_w": 13.2, "sensor_h": 8.8,  "focal_eq": 24.0},   # H30 wide approx
    "DJI Matrice 350 RTK (Tele)":  {"width": 4000, "height": 3000, "sensor_w": 6.4,  "sensor_h": 4.8,  "focal_eq": 113.0},  # H30 zoom base
}

# Diagonal of a 35mm (full-frame) sensor: sqrt(36^2 + 24^2) = 43.27mm
_FF_DIAGONAL = math.sqrt(36.0**2 + 24.0**2)

# Camera CV frame → drone body NED frame (at gimbal neutral: pitch=0, yaw=0, roll=0)
# Camera: Z=forward, X=right, Y=down  →  Body NED: X=forward, Y=right, Z=down
_R_CAM2BODY = np.array([
    [0.0, 0.0, 1.0],   # body_X (forward) = cam_Z (optical axis)
    [1.0, 0.0, 0.0],   # body_Y (right)   = cam_X (right)
    [0.0, 1.0, 0.0],   # body_Z (down)    = cam_Y (down)
], dtype=np.float64)

# NED → ENU conversion
_R_NED2ENU = np.array([
    [0.0, 1.0,  0.0],  # ENU_X (East)  = NED_Y
    [1.0, 0.0,  0.0],  # ENU_Y (North) = NED_X
    [0.0, 0.0, -1.0],  # ENU_Z (Up)    = -NED_Z
], dtype=np.float64)

# Meters per degree latitude (approximate, constant)
_M_PER_DEG_LAT = 111320.0


def _euler_zyx(yaw_deg, pitch_deg, roll_deg):
    """Build a 3x3 rotation matrix from ZYX Euler angles (in degrees).

    Rotation order: Rz(yaw) * Ry(pitch) * Rx(roll).
    This takes vectors from the rotated frame to the reference frame.
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    Rz = np.array([[cy, -sy, 0.0],
                    [sy,  cy, 0.0],
                    [0.0, 0.0, 1.0]])

    Ry = np.array([[ cp, 0.0, sp],
                    [0.0, 1.0, 0.0],
                    [-sp, 0.0, cp]])

    Rx = np.array([[1.0, 0.0, 0.0],
                    [0.0,  cr, -sr],
                    [0.0,  sr,  cr]])

    return Rz @ Ry @ Rx


# ── Public API ────────────────────────────────────────────────────────────

def build_intrinsic_matrix(camera_spec, zoom_factor, img_w, img_h):
    """Build 3x3 camera intrinsic matrix K.

    Converts the 35mm-equivalent focal length to an actual focal length
    using the sensor crop factor, applies the zoom multiplier, then
    computes pixel-based focal lengths scaled to the actual image size
    (which may differ from the camera's native resolution).

    Args:
        camera_spec: dict from CAMERA_SPECS with sensor_w, sensor_h, focal_eq.
        zoom_factor: optical zoom multiplier (1.0 = no zoom).
        img_w: actual uploaded image width in pixels.
        img_h: actual uploaded image height in pixels.

    Returns:
        3x3 numpy array (float64).
    """
    sensor_w = camera_spec["sensor_w"]
    sensor_h = camera_spec["sensor_h"]
    focal_eq = camera_spec["focal_eq"]

    # 35mm equivalent → actual focal length
    sensor_diag = math.sqrt(sensor_w**2 + sensor_h**2)
    crop_factor = _FF_DIAGONAL / sensor_diag
    actual_focal = focal_eq / crop_factor

    # Apply zoom (effective focal length in mm)
    effective_focal = actual_focal * zoom_factor

    # Pixel focal lengths (scales correctly if image is resized vs spec resolution)
    fx = effective_focal * img_w / sensor_w
    fy = effective_focal * img_h / sensor_h
    cx = img_w / 2.0
    cy = img_h / 2.0

    return np.array([
        [fx,  0.0, cx],
        [0.0, fy,  cy],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def build_rotation_matrix(att_yaw, att_pitch, att_roll,
                           gim_yaw, gim_pitch, gim_roll):
    """Build combined rotation: camera frame → ENU world frame.

    Pipeline: camera → (gimbal) → body → (attitude) → NED → ENU.

    Args:
        att_yaw/att_pitch/att_roll: Drone attitude in degrees (DJI convention).
        gim_yaw/gim_pitch/gim_roll: Gimbal angles in degrees
            (gim_pitch=-90 = nadir).

    Returns:
        3x3 numpy rotation matrix (float64).
    """
    R_att = _euler_zyx(att_yaw, att_pitch, att_roll)
    R_gim = _euler_zyx(gim_yaw, gim_pitch, gim_roll)

    # Full chain: camera → body → NED → ENU
    return _R_NED2ENU @ R_att @ R_gim @ _R_CAM2BODY


def pixel_to_latlon(u, v, K, R, lat, lon, alt_agl):
    """Map a single pixel (u, v) to ground-plane (lat, lon).

    Uses ray-ground intersection assuming flat terrain at z=0 in ENU,
    with the drone at height alt_agl above ground.

    Args:
        u, v: Pixel coordinates (can be float).
        K: 3x3 intrinsic matrix.
        R: 3x3 camera-to-ENU rotation matrix.
        lat, lon: Drone GPS position in decimal degrees.
        alt_agl: Drone altitude above ground level in meters.

    Returns:
        (lat, lon) tuple, or None if the ray doesn't intersect the ground.
    """
    if alt_agl <= 0:
        return None

    # Pixel → normalized camera ray
    K_inv = np.linalg.inv(K)
    ray_cam = K_inv @ np.array([u, v, 1.0])

    # Camera ray → ENU direction
    ray_enu = R @ ray_cam

    # Ground intersection: drone at (0, 0, alt_agl), ground at z=0
    # P = (0,0,alt) + t * ray_enu;  solve P_z = 0
    if ray_enu[2] >= 0:
        return None  # Ray points upward — no ground hit

    t = -alt_agl / ray_enu[2]
    east_m = t * ray_enu[0]
    north_m = t * ray_enu[1]

    # Meter offsets → lat/lon deltas
    lat_rad = math.radians(lat)
    cos_lat = math.cos(lat_rad)
    if abs(cos_lat) < 1e-10:
        return None  # At the poles, longitude is degenerate

    d_lat = north_m / _M_PER_DEG_LAT
    d_lon = east_m / (_M_PER_DEG_LAT * cos_lat)

    return (lat + d_lat, lon + d_lon)


def compute_frame_footprint(K, R, lat, lon, alt_agl, img_w, img_h):
    """Compute ground-plane lat/lon for the 4 image corners (footprint polygon).

    Returns:
        List of [lat, lon] pairs for corners that hit the ground.
        May have fewer than 4 entries if some corners point above the horizon.
    """
    corners = [
        (0, 0),              # top-left
        (img_w, 0),          # top-right
        (img_w, img_h),      # bottom-right
        (0, img_h),          # bottom-left
    ]
    footprint = []
    for cu, cv in corners:
        result = pixel_to_latlon(cu, cv, K, R, lat, lon, alt_agl)
        if result is not None:
            footprint.append([result[0], result[1]])
    return footprint


def compute_object_geolocations(bboxes, K, R, lat, lon, alt_agl):
    """Compute ground-plane lat/lon for the center of each bounding box.

    Args:
        bboxes: List of [x1, y1, x2, y2] bounding boxes.

    Returns:
        List of (lat, lon) tuples — None for any bbox whose center ray
        doesn't hit the ground.
    """
    results = []
    for bbox in bboxes:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        results.append(pixel_to_latlon(cx, cy, K, R, lat, lon, alt_agl))
    return results
