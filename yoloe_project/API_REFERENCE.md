# YOLOE Project - Complete API Endpoint Reference

**Total: 62 endpoints** across 3 modules.

| Module | File | Endpoints | Purpose |
|--------|------|-----------|---------|
| Main App | `web_app.py` | 48 | Detection, indexing, search, live stream, visual search, tracking, geo |
| Benchmark | `benchmark.py` | 14 | Embedding model comparison & evaluation |
| ReID | `reid_experiment.py` | 8 | Re-identification across images/video |

---

## 1. UI Pages

| # | Method | Path | Response | Description |
|---|--------|------|----------|-------------|
| 1 | GET | `/` | HTML | Main dashboard |
| 2 | GET | `/benchmark` | HTML | Benchmark UI |
| 3 | GET | `/reid` | HTML | ReID experiment UI |

---

## 2. Detection Endpoints

### 2.1 `GET /detection_models`

Returns available detection models and their capabilities.

**Request:** None

**Response (200):**
```json
[
  {
    "key": "yoloe_tv",
    "name": "YOLOE (Text/Visual)",
    "needs_text_prompt": true,
    "supports_visual": true,
    "supports_prompt_free": false,
    "supports_text": true,
    "vram_gb_approx": 0.5,
    "description": "Text, Visual, and Auto prompt modes"
  }
]
```

---

### 2.2 `POST /detect`

Runs object detection on an uploaded image.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `target_image` | file | Yes | — | Image to detect on |
| `method` | string | No | `"text"` | `"text"`, `"visual"`, or `"prompt_free"` |
| `det_model` | string | No | `"yoloe_tv"` | Detection model key |
| `conf_thres` | float | No | from config | Confidence threshold |
| `classes` | string | If method=text | — | Comma-separated class names |
| `reference_image` | file | If method=visual | — | Reference image for visual prompt |
| `class_name` | string | No | `"object"` | Class name for visual detections |

**Response (200):**
```json
{
  "result_image": "/output/<id>/result_<id>.jpg",
  "detections": [
    {
      "class": "person",
      "confidence": "95.2%",
      "confidence_raw": 0.952,
      "bbox": [x1, y1, x2, y2]
    }
  ],
  "count": 5,
  "metrics": {
    "method": "Text Prompt",
    "inference_time": "45.2 ms",
    "total_time": "120.5 ms",
    "fps": "8.3",
    "model_info": {},
    "system": {
      "cpu_percent": "...",
      "gpu_memory": "..."
    },
    "image_size": "1920x1080",
    "upload_time": "5.2 ms",
    "api_total_time": "130.0 ms"
  }
}
```

**Errors:** 400 (missing image, unknown method/model), 500 (exception)

---

## 3. Indexing Endpoints

### 3.1 `POST /index_frame`

Uploads a single image, runs detection, extracts crops, computes embeddings (Qwen3-VL or OpenCLIP for frames; Qwen3-VL or DINOv2 for object crops), runs OCR, optionally georeferences, stores in Qdrant, queues async caption generation. Deduplicates by SHA-256 hash.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `frame_image` | file | Yes | — | Image to index |
| `conf_thres` | float | No | from config | Detection confidence threshold |
| `detection_mode` | string | No | `"prompt_free"` | `"prompt_free"`, `"text"`, `"visual"` |
| `text_classes` | string | If mode=text | — | Comma-separated class names |
| `visual_class` | string | No | `"object"` | Class for visual prompt |
| `reference_image` | file | If mode=visual | — | Reference image |
| `drone_model` | string | No | — | DJI drone model (triggers georeferencing) |
| `latitude` | float | If drone_model set | — | Drone GPS latitude |
| `longitude` | float | If drone_model set | — | Drone GPS longitude |
| `elevation` | float | If drone_model set | — | Drone altitude (meters) |
| `attitude_yaw` | float | If drone_model set | — | Drone yaw angle |
| `attitude_pitch` | float | If drone_model set | — | Drone pitch angle |
| `attitude_roll` | float | If drone_model set | — | Drone roll angle |
| `gimbal_yaw` | float | If drone_model set | — | Gimbal yaw angle |
| `gimbal_pitch` | float | If drone_model set | — | Gimbal pitch angle |
| `gimbal_roll` | float | If drone_model set | — | Gimbal roll angle |
| `zoom_factor` | float | No | 1.0 | Camera zoom factor |

**Response (200) — New frame:**
```json
{
  "frame_id": "uuid",
  "frame_url": "/index_assets/frames/...",
  "annotated_frame_url": "/index_assets/frames_annotated/...",
  "frame_thumb_url": "/index_assets/frames_thumb/...",
  "annotated_frame_thumb_url": "/index_assets/frames_annotated_thumb/...",
  "object_count": 3,
  "objects": [
    {
      "id": "uuid",
      "class": "car",
      "confidence": 0.92,
      "bbox": [x1, y1, x2, y2],
      "crop_url": "/index_assets/crops/...",
      "crop_thumb_url": "/index_assets/crops_thumb/...",
      "frame_url": "...",
      "annotated_frame_url": "...",
      "frame_thumb_url": "...",
      "annotated_frame_thumb_url": "...",
      "object_lat": 40.123,
      "object_lon": -74.456
    }
  ],
  "model_info": {},
  "metrics": {
    "inference_time": "...",
    "save_time": "...",
    "embedding_time": "...",
    "db_time": "...",
    "total_time": "...",
    "upload_time": "...",
    "index_time": "...",
    "method": "Prompt-Free Indexing",
    "system": {}
  },
  "duplicate": false
}
```

**Response (200) — Duplicate:**
```json
{
  "duplicate": true,
  "duplicate_of": "frame_id",
  "frame_url": "...",
  "object_count": 5,
  "message": "..."
}
```

**Errors:** 400 (missing image, unknown drone model, missing telemetry), 500

---

### 3.2 `POST /index_video`

Starts a background video indexing job. Returns immediately with a job ID.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `video_file` | file | One of these two | — | Video file upload |
| `video_path` | string | is required | — | Server-side video path |
| `fps` | float | No | from config | Extraction rate |
| `conf_thres` | float | No | from config | Confidence threshold |
| `detection_mode` | string | No | `"prompt_free"` | Detection mode |
| `text_classes` | string | No | — | Classes for text mode |
| `visual_class` | string | No | — | Class for visual mode |
| `reference_image` | file | No | — | Reference for visual mode |

**Response (200):**
```json
{
  "job_id": "8-char-id",
  "video_path": "/path/to/saved/video.mp4"
}
```

---

### 3.3 `GET /index_job/<job_id>`

Poll video indexing progress.

**Response (200):**
```json
{
  "job_id": "abc12345",
  "video_path": "...",
  "fps": 1,
  "conf_thres": 0.25,
  "status": "running",
  "created_at": "ISO timestamp",
  "started_at": "ISO timestamp",
  "finished_at": "ISO timestamp",
  "source_fps": 30.0,
  "frame_interval": 30,
  "total_frames": 1200,
  "frames_indexed": 40,
  "objects_indexed": 150,
  "error": null
}
```

**Errors:** 404 (job not found)

---

### 3.4 `GET /index_stats`

**Response (200):**
```json
{
  "frames_indexed": 50,
  "objects_indexed": 312,
  "unique_classes": 15,
  "frame_vectors": 50
}
```

---

### 3.5 `GET /index_classes`

**Response (200):**
```json
{
  "classes": [
    { "class": "person", "count": 42 },
    { "class": "car", "count": 31 }
  ],
  "source": "manifest"
}
```

When source is `"vector_db"`: also includes `"scanned": 5000, "truncated": true`.

---

### 3.6 `GET /index_frames`

Returns last 100 indexed frames in reverse chronological order.

**Response (200):**
```json
{
  "frames": [
    {
      "frame_id": "uuid",
      "frame_path": "...",
      "frame_url": "...",
      "annotated_frame_url": "...",
      "frame_thumb_url": "...",
      "annotated_frame_thumb_url": "...",
      "frame_hash": "sha256...",
      "object_count": 5,
      "created_at": "ISO timestamp",
      "source_video": "...",
      "frame_ts": 0.0,
      "frame_index": 0,
      "caption": "...",
      "tags": [],
      "source_type": "...",
      "source_id": "...",
      "source_label": "...",
      "has_telemetry": false,
      "drone_model": null,
      "drone_lat": null,
      "drone_lon": null
    }
  ]
}
```

---

### 3.7 `GET /index_sources`

Groups indexed frames by source_id.

**Response (200):**
```json
{
  "sources": [
    {
      "source_id": "vid_abc123",
      "source_type": "uploaded_video",
      "source_label": "video.mp4",
      "frame_count": 30,
      "first_frame_at": "ISO timestamp",
      "last_frame_at": "ISO timestamp"
    }
  ]
}
```

---

### 3.8 `GET /index_objects`

Scrolls Qdrant objects collection with optional filtering.

**Query Parameters:**

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `class_label` | string | — | Filter by class name |
| `limit` | int | 200 | Max results |

**Response (200):**
```json
{
  "objects": [
    {
      "id": "uuid",
      "class": "person",
      "confidence": 0.95,
      "bbox": [x1, y1, x2, y2],
      "crop_url": "/index_assets/crops/...",
      "crop_thumb_url": "/index_assets/crops_thumb/...",
      "frame_url": "/index_assets/frames/...",
      "annotated_frame_url": "/index_assets/frames_annotated/...",
      "frame_thumb_url": "...",
      "annotated_frame_thumb_url": "...",
      "frame_id": "uuid",
      "timestamp": "ISO timestamp",
      "track_id": "track_42"
    }
  ]
}
```

---

## 4. Frame Detail & Georeferencing

### 4.1 `GET /frame_detail/<frame_id>`

Comprehensive frame info including caption, tags, OCR, all objects, telemetry, footprint.

**Response (200):**
```json
{
  "frame": {},
  "caption": "A street scene with parked cars...",
  "tags": ["car", "street"],
  "frame_ocr": [
    { "text": "STOP", "score": 0.95, "bbox": [] }
  ],
  "objects": [
    {
      "id": "uuid",
      "class": "car",
      "confidence": 0.92,
      "bbox": [x1, y1, x2, y2],
      "ocr": [],
      "license_plates": [],
      "crop_url": "/index_assets/crops/...",
      "crop_thumb_url": "/index_assets/crops_thumb/...",
      "object_lat": 40.123,
      "object_lon": -74.456
    }
  ],
  "object_count": 5,
  "has_telemetry": true,
  "telemetry": {
    "latitude": 40.1,
    "longitude": -74.4
  },
  "frame_footprint": [[40.1, -74.4], [40.2, -74.3]],
  "drone_model": "M3D_Wide"
}
```

**Errors:** 404 (frame not found)

---

### 4.2 `GET /frame/<frame_id>`

Lighter frame info: metadata + objects list (no caption/tags/telemetry).

**Response (200):**
```json
{
  "frame": {},
  "objects": [
    {
      "id": "uuid",
      "class": "person",
      "confidence": 0.95,
      "bbox": [],
      "ocr": [],
      "crop_url": "...",
      "crop_thumb_url": "..."
    }
  ]
}
```

---

### 4.3 `GET /object/<obj_id>`

Full Qdrant payload for a single object.

**Response (200):**
```json
{
  "id": "uuid",
  "payload": {
    "frame_id": "...",
    "class_label": "car",
    "confidence": 0.95,
    "bbox": [],
    "crop_path": "...",
    "ocr": [],
    "license_plates": [],
    "object_lat": 40.123,
    "object_lon": -74.456
  }
}
```

**Errors:** 404 (not found)

---

### 4.4 `POST /pixel_to_latlon`

Converts pixel coordinates to geographic coordinates using stored drone telemetry.

**Request (JSON):**
```json
{
  "frame_id": "uuid",
  "u": 960.0,
  "v": 540.0
}
```

**Response (200):**
```json
{
  "lat": 40.12345,
  "lon": -74.56789
}
```

**Errors:** 400 (missing params, no telemetry, ray above horizon), 404 (frame not found)

---

### 4.5 `GET /camera_specs`

Returns supported DJI drone camera specs.

**Response (200):**
```json
{
  "specs": {
    "M3D_Wide": {
      "sensor_width": 13.2,
      "focal_length": 12.3,
      "width": 5280,
      "height": 3956
    }
  },
  "models": ["M3D_Wide", "M3D_Tele", "M4TD_Wide"]
}
```

---

## 5. Frame Search Endpoints

### 5.1 `POST /search_text`

Text-to-frame semantic search using Qwen3-VL/OpenCLIP/CLIP embeddings.

**Request (JSON):**
```json
{
  "query": "red car parked near a tree",
  "limit": 20
}
```

**Response (200):**
```json
{
  "query": "red car parked near a tree",
  "results": [
    {
      "id": "uuid",
      "score": 0.85,
      "frame_id": "uuid",
      "frame_url": "/index_assets/frames/...",
      "annotated_frame_url": "...",
      "frame_thumb_url": "...",
      "annotated_frame_thumb_url": "...",
      "caption": "...",
      "tags": [],
      "ocr": [],
      "detected_objects": [
        {
          "id": "...",
          "class": "car",
          "confidence": 0.9,
          "bbox": [],
          "crop_url": "...",
          "crop_thumb_url": "..."
        }
      ],
      "timestamp": "...",
      "source_type": "...",
      "source_label": "..."
    }
  ]
}
```

**Errors:** 400 (empty query)

---

### 5.2 `POST /search_image`

Image-to-frame search by visual similarity.

**Request (multipart form-data):**

| Param | Type | Required | Default |
|-------|------|----------|---------|
| `query_image` | file | Yes | — |
| `limit` | int | No | 20 |

**Response:** Same structure as `/search_text`.

---

### 5.3 `POST /search_hybrid`

Combined text + image search (vectors averaged). Accepts JSON (text-only) or multipart (text + image).

**Request (multipart form-data or JSON):**

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `query` | string | At least one | Text query |
| `query_image` | file | of these | Image query |
| `limit` | int | No | Max results (default 20) |

**Response:** Same structure as `/search_text`.

---

### 5.4 `POST /search_advanced`

Like hybrid but references a previously-uploaded image by filename.

**Request (JSON):**
```json
{
  "query_text": "red car",
  "query_image": "uploaded_filename.jpg",
  "limit": 100
}
```

**Response (200):**
```json
{
  "success": true,
  "results": [],
  "count": 15
}
```

**Errors:** 400 (no query), 404 (image not found)

---

## 6. Object Search Endpoints

### 6.1 `POST /search_objects`

Visual similarity search against object crops (not frames).

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `query_image` | file | Yes | — | Reference image |
| `limit` | int | No | 30 | Max results |
| `class_label` | string | No | — | Filter by class |
| `min_confidence` | float | No | — | Minimum confidence |

**Response (200):**
```json
{
  "results": [
    {
      "id": "uuid",
      "score": 0.92,
      "class": "car",
      "confidence": 0.95,
      "bbox": [x1, y1, x2, y2],
      "crop_url": "/index_assets/crops/...",
      "crop_thumb_url": "...",
      "frame_id": "uuid",
      "frame_url": "...",
      "frame_thumb_url": "...",
      "annotated_frame_url": "...",
      "annotated_frame_thumb_url": "...",
      "source_type": "...",
      "source_label": "...",
      "timestamp": "...",
      "object_lat": 40.123,
      "object_lon": -74.456,
      "drone_model": "M3D_Wide"
    }
  ]
}
```

---

### 6.2 `POST /search_by_plate`

Searches all objects for matching license plate text.

**Request (JSON):**
```json
{
  "plate_number": "ABC 1234",
  "min_confidence": 0.5
}
```

**Response (200):**
```json
{
  "success": true,
  "results": [
    {
      "id": "uuid",
      "payload": {},
      "plate": {
        "text": "ABC1234",
        "ocr_confidence": 0.85
      }
    }
  ],
  "count": 2
}
```

**Errors:** 400 (empty plate number)

---

## 7. Live Stream Endpoints

### 7.1 `POST /live/start`

Starts live stream processing with two-thread architecture (reader + detector).

**Request (JSON):**
```json
{
  "stream_url": "rtsp://camera/stream",
  "fps": 1,
  "conf_thres": 0.25,
  "detection_mode": "prompt_free",
  "text_classes": "person,car",
  "visual_class": "object",
  "reference_image_path": "/path/to/ref.jpg",
  "rules": [
    {
      "type": "count",
      "class": "person",
      "operator": ">=",
      "value": 5,
      "label": "Crowd detected"
    }
  ]
}
```

Only `stream_url` is required. Can be RTSP, HTTP, or integer (webcam).

**Response (200):**
```json
{
  "success": true,
  "status": "started",
  "session_id": "live_1234567890_abc123"
}
```

**Errors:** 400 (missing stream_url, failed to open stream)

---

### 7.2 `POST /live/stop`

**Response (200):**
```json
{
  "success": true,
  "status": "stopped",
  "session_id": "live_..."
}
```

---

### 7.3 `GET /live/feed`

**Response:** MJPEG stream (`multipart/x-mixed-replace; boundary=frame`) at ~10 FPS.

---

### 7.4 `GET /live/status`

**Response (200):**
```json
{
  "running": true,
  "session_id": "live_...",
  "error": null,
  "event_count": 3
}
```

---

### 7.5 `GET /live/indexed_frames`

Last 50 frames from current live session.

**Response (200):**
```json
{
  "frames": [],
  "session_id": "live_..."
}
```

---

### 7.6 `GET /live/events`

Rule-triggered events from the live stream (max 200).

**Response (200):**
```json
{
  "events": [
    {
      "timestamp": "ISO timestamp",
      "frame_index": 42,
      "rules": [],
      "detections": []
    }
  ]
}
```

---

## 8. Visual Search Endpoints

### 8.1 `POST /visual_search/start`

Searches a video/stream for objects matching a reference image using DINOv2 cosine similarity.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `reference_image` | file | Yes | — | What to search for |
| `source_type` | string | No | `"video"` | `"video"` or `"stream"` |
| `video_file` | file | If video | — | Video to search |
| `stream_url` | string | If stream | `"0"` | Stream URL |
| `fps` | float | No | 2 | Processing rate |
| `conf_thres` | float | No | 0.25 | Detection confidence |
| `similarity_threshold` | float | No | 0.70 | Match threshold |

**Response (200):**
```json
{
  "success": true,
  "session_id": "vs_...",
  "source_type": "video",
  "embed_model": "dinov2",
  "reference_preview": "data:image/jpeg;base64,..."
}
```

---

### 8.2 `POST /visual_search/stop`

**Response (200):**
```json
{
  "success": true,
  "status": "stopped",
  "session_id": "vs_..."
}
```

---

### 8.3 `GET /visual_search/feed`

**Response:** MJPEG stream at ~10 FPS.

---

### 8.4 `GET /visual_search/status`

**Response (200):**
```json
{
  "running": true,
  "session_id": "vs_...",
  "source_type": "video",
  "match_count": 5,
  "frames_processed": 42,
  "total_frames": 100,
  "progress_pct": 42.0,
  "error": null,
  "reference_preview": "data:image/jpeg;base64,..."
}
```

---

### 8.5 `GET /visual_search/matches`

Paginated match results.

**Query Parameters:**

| Param | Type | Default |
|-------|------|---------|
| `offset` | int | 0 |
| `limit` | int | 50 |

**Response (200):**
```json
{
  "total": 15,
  "offset": 0,
  "limit": 50,
  "matches": [
    {
      "crop_url": "/vs_matches/vs_session_42.jpg",
      "similarity": 0.8523,
      "bbox": [x1, y1, x2, y2],
      "class": "person",
      "confidence": 0.95,
      "frame_index": 42,
      "timestamp": "ISO timestamp"
    }
  ]
}
```

---

## 9. Tracking Endpoints

### 9.1 `GET /tracking_sources`

All video/stream sources with tracking data.

**Response (200):**
```json
{
  "sources": [
    {
      "key": "/path/to/video.mp4",
      "label": "video.mp4",
      "track_count": 12
    }
  ]
}
```

---

### 9.2 `GET /tracks/<path:video_path>`

All object tracks for a video.

**Response (200):**
```json
{
  "success": true,
  "tracks": {
    "track_1": {
      "id": "track_1",
      "class": "person",
      "first_seen": 0,
      "last_seen": 30,
      "length": 15
    }
  }
}
```

**Errors:** 404 (no tracking data)

---

### 9.3 `GET /track_history/<track_id>`

Per-frame bbox history for a track.

**Response (200):**
```json
{
  "success": true,
  "track_id": "track_42",
  "video_path": "/path/to/video.mp4",
  "history": [
    {
      "frame_idx": 0,
      "bbox": [100, 200, 300, 400],
      "confidence": 0.95
    }
  ]
}
```

**Errors:** 404 (track not found)

---

## 10. Session Summary

### 10.1 `GET /session_summary/<source_id>`

Comprehensive summary for a source.

**Response (200):**
```json
{
  "source_id": "vid_abc123",
  "source_type": "uploaded_video",
  "source_label": "drone_footage.mp4",
  "frame_count": 30,
  "total_objects": 150,
  "class_counts": {
    "person": 42,
    "car": 31
  },
  "first_frame_at": "ISO timestamp",
  "last_frame_at": "ISO timestamp",
  "captions": ["A street scene..."],
  "tag_counts": {
    "car": 5,
    "street": 3
  },
  "ocr_texts": ["STOP", "EXIT"]
}
```

**Errors:** 404 (no frames for source)

---

## 11. Configuration & Health

### 11.1 `GET /health`

**Response (200):**
```json
{
  "status": "ok",
  "gpu_available": true,
  "gpu": {
    "name": "NVIDIA RTX A2000",
    "vram_used_gb": 4.5,
    "vram_total_gb": 12.0
  },
  "loaded_models": [
    "Qwen3-VL-Embedding-2B",
    "Qwen2-VL-2B-Instruct (captioner)"
  ],
  "feature_flags": {
    "enable_ocr": true,
    "enable_caption": true
  },
  "config": {
    "index_fps": 1,
    "index_conf": 0.25,
    "live_fps": 1,
    "live_conf": 0.25
  }
}
```

---

### 11.2 `GET /api/config`

**Response (200):**
```json
{
  "feature_flags": {
    "enable_ocr": true,
    "enable_caption": true,
    "enable_qwen3_embed": false,
    "enable_openclip": true,
    "enable_dinov2": false
  },
  "indexing": {
    "fps": 1,
    "conf_thres": 0.25
  },
  "live": {
    "fps": 1,
    "conf_thres": 0.25
  },
  "models": {
    "captioner_enabled": true,
    "captioner_model": "Qwen/Qwen2-VL-2B-Instruct",
    "ocr_enabled": true,
    "qwen3_embed_enabled": false,
    "qwen3_embed_model": "Qwen/Qwen3-VL-Embedding-2B",
    "openclip_enabled": true,
    "dinov2_enabled": false,
    "dinov2_model": "facebook/dinov2-base"
  }
}
```

---

### 11.3 `POST /api/config`

Updates runtime configuration. All fields optional.

**Request (JSON):**
```json
{
  "feature_flags": {
    "enable_caption": false,
    "enable_ocr": true
  },
  "indexing": {
    "fps": 2,
    "conf_thres": 0.3
  },
  "live": {
    "fps": 1,
    "conf_thres": 0.25
  },
  "save": true
}
```

**Response (200):**
```json
{
  "ok": true,
  "changes": [
    "enable_caption: True -> False",
    "indexing.fps -> 2",
    "saved to config.yaml"
  ]
}
```

---

## 12. Cleanup & Deletion

### 12.1 `POST /cleanup_index`

Wipes ALL indexed data (Qdrant collections, files, manifest).

**Response (200):**
```json
{
  "success": true,
  "message": "Index cleanup completed",
  "stats": {}
}
```

---

### 12.2 `DELETE /delete_source/<source_id>`

Deletes all frames and objects for a source.

**Response (200):**
```json
{
  "success": true,
  "deleted_frames": 30,
  "deleted_objects": 150
}
```

**Errors:** 404 (no frames), 500

---

### 12.3 `DELETE /delete_frame/<frame_id>`

Deletes a single frame and its objects.

**Response (200):**
```json
{
  "success": true,
  "deleted_objects": 5
}
```

**Errors:** 404 (frame not found), 500

---

## 13. Rules

### 13.1 `POST /rules/validate`

Validates a rule configuration using the rules engine.

**Request (JSON):** Rule configuration object (structure per RuleEngine).

**Response (200):** Validation result from RuleEngine.

---

## 14. Benchmark Endpoints

### 14.1 `GET /benchmark/models`

Lists 8 embedding models.

**Response (200):**
```json
{
  "models": [
    {
      "key": "dinov2_small",
      "name": "DINOv2-small",
      "dim": 384,
      "type": "dinov2",
      "loaded": false
    }
  ]
}
```

Models: DINOv2-s/b/l, CLIP-B/32, SigLIP-base, OpenCLIP-B/32, Qwen3-VL-2B, YOLOE Backbone.

---

### 14.2 `GET /benchmark/detection_models`

Lists 5 detection models.

**Response (200):**
```json
{
  "models": [
    {
      "key": "yoloe_pf",
      "name": "YOLOE Prompt-Free",
      "type": "yoloe",
      "needs_text_prompt": false,
      "vram_gb_approx": 0.5,
      "description": "...",
      "loaded": false,
      "disabled": false
    }
  ]
}
```

Models: YOLOE-PF, YOLO-World, Grounding DINO, OWLv2, Florence-2.

---

### 14.3 `POST /benchmark/detect`

Runs detection on uploaded images and extracts crops.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `images` | file(s) | Yes | — | Multi-file upload |
| `det_model` | string | No | `"yoloe_pf"` | Detection model key |
| `text_classes` | string | No | `""` | Comma-separated classes |
| `conf_thres` | float | No | 0.25 | Confidence threshold |

**Response (200):**
```json
{
  "new_crops": 15,
  "total_crops": 42,
  "crops": [
    {
      "crop_id": "uuid",
      "crop_thumb_url": "/benchmark/assets/crops_thumb/...",
      "detector_class": "person",
      "detector_model": "yoloe_pf",
      "label": "",
      "confidence": 0.875,
      "source_image": "original.jpg",
      "annotated_url": "/benchmark/assets/annotated/...",
      "crop_w": 128,
      "crop_h": 96
    }
  ],
  "detection_meta": {
    "model_name": "YOLOE Prompt-Free",
    "model_key": "yoloe_pf",
    "total_detections": 15,
    "avg_inference_ms": 42.3,
    "vram_peak_gb": 1.234,
    "images_processed": 3
  }
}
```

---

### 14.4 `GET /benchmark/crops`

**Query Parameters:**

| Param | Type | Default | Description |
|-------|------|---------|-------------|
| `filter` | string | `""` | `""` or `"__all__"` = all, `"__unlabeled__"` = unlabeled only, other = exact label match |

**Response (200):**
```json
{
  "crops": [
    {
      "crop_id": "uuid",
      "crop_thumb_url": "...",
      "crop_url": "...",
      "detector_class": "person",
      "detector_model": "yoloe_pf",
      "label": "pedestrian",
      "confidence": 0.875,
      "source_image": "frame001.jpg",
      "annotated_url": "...",
      "crop_w": 128,
      "crop_h": 96
    }
  ],
  "total": 42,
  "labeled": 30,
  "unique_labels": ["car", "pedestrian", "truck"]
}
```

---

### 14.5 `POST /benchmark/label`

Assign labels to crops (single or batch).

**Request (JSON):**
```json
{
  "crop_id": "uuid",
  "label": "car",
  "batch": [
    { "crop_id": "uuid2", "label": "truck" }
  ]
}
```

**Response (200):**
```json
{
  "updated": 5,
  "total_labeled": 30
}
```

---

### 14.6 `POST /benchmark/delete_crops`

**Request (JSON):**
```json
{
  "crop_ids": ["uuid1", "uuid2"]
}
```

**Response (200):**
```json
{
  "deleted": 3,
  "remaining": 39
}
```

---

### 14.7 `POST /benchmark/embed`

Embeds all labeled crops with a chosen model into Qdrant.

**Request (JSON):**
```json
{
  "model": "dinov2_base"
}
```

**Response (200):**
```json
{
  "model": "DINOv2-base",
  "model_key": "dinov2_base",
  "crops_embedded": 30,
  "dimension": 768,
  "encode_time_sec": 2.45,
  "ms_per_crop": 81.7,
  "vram_model_gb": 0.312,
  "vram_peak_gb": 1.234
}
```

---

### 14.8 `POST /benchmark/search`

Search by query image with one model. Returns ranked results + precision/recall metrics.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `query_image` | file | Yes | — | Query image |
| `model` | string | Yes | — | Embedding model key |
| `label` | string | Yes | — | Ground-truth label of query |
| `limit` | int | No | 20 | Max results |
| `min_score` | float | No | 0.0 | Min similarity threshold |
| `filter_by_label` | string | No | `""` | Filter results by label |
| `exclude_self` | string | No | `""` | Crop ID to exclude (leave-one-out) |

**Response (200):**
```json
{
  "model": "DINOv2-base",
  "model_key": "dinov2_base",
  "query_label": "car",
  "results": [
    {
      "crop_id": "uuid",
      "score": 0.9234,
      "label": "car",
      "yoloe_class": "car",
      "crop_thumb_url": "...",
      "crop_url": "...",
      "is_match": true,
      "source_image": "frame001.jpg"
    }
  ],
  "metrics": {
    "precision_at_k": 80.0,
    "precision_at_5": 100.0,
    "precision_at_10": 90.0,
    "recall": 66.7,
    "correct": 12,
    "total_results": 15,
    "total_with_label": 18,
    "avg_score_correct": 0.8934,
    "avg_score_wrong": 0.5123,
    "score_gap": 0.3811,
    "min_score_correct": 0.7123,
    "max_score_wrong": 0.6543,
    "encode_time_ms": 42.3
  }
}
```

---

### 14.9 `POST /benchmark/compare`

Runs query against ALL embedded models for side-by-side comparison.

**Request (multipart form-data):**

| Param | Type | Required |
|-------|------|----------|
| `query_image` | file | Yes |
| `label` | string | Yes |
| `limit` | int | No |
| `min_score` | float | No |
| `filter_by_label` | string | No |
| `exclude_self` | string | No |

**Response (200):**
```json
{
  "query_label": "car",
  "total_with_label": 18,
  "comparisons": [
    {
      "model_key": "dinov2_base",
      "model_name": "DINOv2-base",
      "dim": 768,
      "vram_gb": 0.312,
      "metrics": {},
      "results": []
    }
  ]
}
```

---

### 14.10 `POST /benchmark/batch_evaluate`

Leave-one-out evaluation with confusion matrix.

**Request (JSON):**
```json
{
  "model": "dinov2_base",
  "limit": 20,
  "min_score": 0.0,
  "queries_per_class": 3
}
```

**Response (200):**
```json
{
  "model": "DINOv2-base",
  "model_key": "dinov2_base",
  "avg_metrics": {
    "precision_at_5": 85.0,
    "precision_at_10": 78.5,
    "precision_at_k": 72.3,
    "recall": 60.2,
    "score_gap": 0.2567,
    "total_queries": 9,
    "queries_per_class": 3,
    "total_classes": 5
  },
  "per_query": [],
  "confusion": {
    "car": { "car": 25, "truck": 3 },
    "person": { "person": 28, "bicycle": 2 }
  }
}
```

---

### 14.11 `GET /benchmark/stats`

**Response (200):**
```json
{
  "total_crops": 42,
  "labeled_crops": 30,
  "unlabeled_crops": 12,
  "class_counts": { "car": 10, "person": 15 },
  "unique_classes": 3,
  "det_model_counts": { "yoloe_pf": 30 },
  "embedded_models": [
    {
      "model_key": "dinov2_base",
      "model_name": "DINOv2-base",
      "points": 30,
      "dim": 768
    }
  ]
}
```

---

### 14.12 `POST /benchmark/reset`

Destroys all benchmark data (crops, collections, labels).

**Response (200):**
```json
{
  "ok": true
}
```

---

## 15. ReID Endpoints

### 15.1 `GET /reid/models`

**Response (200):**
```json
{
  "models": [],
  "loaded": {}
}
```

---

### 15.2 `POST /reid/load`

Loads a ReID model into VRAM.

**Request (JSON):**
```json
{
  "model_key": "clip_reid",
  "domain": "person"
}
```

**Response (200):**
```json
{
  "status": "ok",
  "embed_dim": 768,
  "loaded": {}
}
```

---

### 15.3 `POST /reid/unload`

Frees VRAM.

**Response (200):**
```json
{
  "status": "ok"
}
```

---

### 15.4 `POST /reid/match`

Main ReID pipeline: detect objects in target, embed all crops + reference, compare similarities.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `reference` | file | Yes | — | Reference image (who to find) |
| `target` | file | Yes | — | Target image (where to search) |
| `model_key` | string | No | `"clip_reid"` | ReID model key |
| `domain` | string | No | `"person"` | Domain specialization |
| `threshold` | float | No | 0.5 | Similarity threshold |
| `conf_thres` | float | No | 0.25 | Detection confidence |
| `detection_mode` | string | No | `"prompt_free"` | Detection mode |
| `text_classes` | string | No | `""` | Classes for text detection |
| `unload_after` | string | No | `"false"` | Unload model after matching |

**Response (200):**
```json
{
  "status": "ok",
  "annotated_image": "/reid/output/reid_match_<id>.jpg",
  "match_crops": ["/reid/output/reid_crop_<id>_0.jpg"],
  "results": [
    {
      "index": 0,
      "class": "person",
      "confidence": 0.852,
      "bbox": [x1, y1, x2, y2],
      "similarity": 0.7831,
      "match": true
    }
  ],
  "summary": {
    "total_detections": 5,
    "matches": 2,
    "best_similarity": 0.7831,
    "threshold": 0.5,
    "model": "clip_reid",
    "domain": "person"
  },
  "timing": {
    "detection": 0.452,
    "reid": 1.203,
    "total": 1.672
  }
}
```

Other status values: `"no_detections"`, `"no_valid_crops"`

---

### 15.5 `POST /reid/compare`

1:1 similarity between two cropped images (no detection step).

**Request (multipart form-data):**

| Param | Type | Required | Default |
|-------|------|----------|---------|
| `image_a` | file | Yes | — |
| `image_b` | file | Yes | — |
| `model_key` | string | No | `"clip_reid"` |
| `domain` | string | No | `"person"` |
| `unload_after` | string | No | `"false"` |

**Response (200):**
```json
{
  "status": "ok",
  "similarity": 0.7831,
  "model": "clip_reid",
  "domain": "person",
  "time": 1.203
}
```

---

### 15.6 `POST /reid/match_video`

Searches for reference object across sampled video frames.

**Request (multipart form-data):**

| Param | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `reference` | file | Yes | — | Reference image |
| `video` | file | Yes | — | Video file |
| `model_key` | string | No | `"clip_reid"` | ReID model key |
| `domain` | string | No | `"person"` | Domain |
| `threshold` | float | No | 0.5 | Match threshold |
| `conf_thres` | float | No | 0.25 | Detection confidence |
| `detection_mode` | string | No | `"prompt_free"` | Detection mode |
| `sample_fps` | float | No | 1.0 | Sampling rate |
| `max_frames` | int | No | 50 | Max frames to process |
| `unload_after` | string | No | `"false"` | Unload after |

**Response (200):**
```json
{
  "status": "ok",
  "frames_processed": 12,
  "frames_with_matches": 5,
  "total_frames": 450,
  "video_fps": 30.0,
  "sample_fps": 1.0,
  "frame_results": [
    {
      "frame_index": 0,
      "timestamp": 0.0,
      "annotated_image": "/reid/output/reid_vframe_<id>_f0.jpg",
      "detections": 3,
      "matches_count": 1,
      "has_matches": true,
      "results": [
        {
          "class": "person",
          "confidence": 0.912,
          "bbox": [],
          "similarity": 0.7241,
          "match": true
        }
      ],
      "match_crops": ["/reid/output/reid_vcrop_<id>_f0_0.jpg"]
    }
  ],
  "threshold": 0.5,
  "model": "clip_reid",
  "domain": "person",
  "time": 45.302
}
```

---

## 16. Static File Serving

| # | Method | Path | Serves |
|---|--------|------|--------|
| 1 | GET | `/index_assets/<path>` | Indexed frames, crops, thumbnails from `index_data/` |
| 2 | GET | `/output/<path>` | Detection result images from `detection_results/` |
| 3 | GET | `/uploads/<path>` | Uploaded images/videos from `uploads/` |
| 4 | GET | `/vs_matches/<filename>` | Visual search match crops from `visual_search_matches/` |
| 5 | GET | `/benchmark/assets/<path>` | Benchmark crops, thumbnails from `benchmark_data/` |
| 6 | GET | `/reid/output/<filename>` | ReID annotated images from `reid_output/` |
