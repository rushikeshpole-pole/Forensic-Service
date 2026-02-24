# YOLOE Project - Current Architecture Analysis

## High-Level System Diagram

```
+============================================================================+
|                           FLASK APPLICATION (single process)                |
|                           app.run(threaded=True, port=5001)                |
+============================================================================+
|                                                                            |
|  +------------------+   +-------------------+   +--------------------+     |
|  | web_app.py       |   | benchmark.py      |   | reid_experiment.py |     |
|  | (Main App)       |   | (Blueprint)       |   | (Blueprint)        |     |
|  | 48 endpoints     |   | 14 endpoints      |   | 8 endpoints        |     |
|  +--------+---------+   +--------+----------+   +--------+-----------+     |
|           |                      |                        |                |
|           +----------+-----------+------------------------+                |
|                      |                                                     |
|                      v                                                     |
|           +----------+----------+                                          |
|           | _gpu_lock           |  <-- Single threading.Lock()             |
|           | (threading.Lock)    |      shared across ALL modules           |
|           +----------+----------+      serializes ALL GPU operations       |
|                      |                                                     |
+============================================================================+
```

## Component Architecture

```
+===========================================+
|            FLASK SERVER (single process)  |
|            threaded=True                  |
+===========================================+
|                                           |
|  +-------------------------------------+ |
|  |          REQUEST HANDLERS            | |
|  |                                      | |
|  |  /detect         /index_frame        | |
|  |  /search_text    /search_objects     | |
|  |  /live/start     /visual_search/*    | |
|  |  /api/config     /health             | |
|  |  ... (48 routes total)               | |
|  +------------------+------------------+  |
|                     |                     |
|  +------------------v------------------+  |
|  |        CORE SERVICES LAYER          |  |
|  |                                     |  |
|  |  detect_objects_from_frame()        |  |
|  |  index_frame()                      |  |
|  |  _encode_query_vector()             |  |
|  |  _format_frame_result()             |  |
|  +------------------+------------------+  |
|                     |                     |
|  +------------------v------------------+  |
|  |          MODEL LAYER                |  |
|  |                                     |  |
|  |  get_model()     -> YOLOE           |  |
|  |  get_qwen3_embedder() -> Qwen3-VL  |  |
|  |  get_qwen_captioner() -> Qwen2-VL  |  |
|  |  get_dinov2()    -> DINOv2          |  |
|  |  get_openclip()  -> OpenCLIP        |  |
|  |  get_clip()      -> CLIP            |  |
|  |  get_paddle_ocr() -> PaddleOCR      |  |
|  |  get_plate_detector() -> YOLO+OCR   |  |
|  +------------------+------------------+  |
|                     |                     |
|  +------------------v------------------+  |
|  |        STORAGE LAYER                |  |
|  |                                     |  |
|  |  Qdrant (local file-based)          |  |
|  |  File System (index_data/)          |  |
|  |  JSON Manifests                     |  |
|  +-------------------------------------+  |
|                                           |
+===========================================+
```

## GPU Resource Sharing (THE BOTTLENECK)

```
                    ALL GPU OPERATIONS
                          |
                          v
              +-----------+-----------+
              |     _gpu_lock         |
              |  (threading.Lock)     |
              |  ONE AT A TIME        |
              +-----------+-----------+
                          |
          +------+--------+--------+------+--------+
          |      |        |        |      |        |
          v      v        v        v      v        v
       YOLOE  Qwen3   Qwen2    DINOv2  CLIP   ReID
       Detect  Embed   Caption  Embed   Embed  Match
       ~0.5GB  ~4GB    ~4GB     ~0.3GB  ~0.3GB ~1GB

       |<--------- 12GB RTX A2000 VRAM ---------->|
       |<-- ~8.5GB typical (3 models concurrent) ->|


  Thread 1 (HTTP request: /detect)  -----> WAITING on _gpu_lock
  Thread 2 (Caption worker)         -----> HOLDING _gpu_lock (generating caption)
  Thread 3 (HTTP request: /search)  -----> WAITING on _gpu_lock
  Thread 4 (Live detector)          -----> WAITING on _gpu_lock
  Thread 5 (HTTP request: /detect)  -----> WAITING on _gpu_lock
```

## Threading Model

```
+============================================================================+
|                        THREAD ARCHITECTURE                                  |
+============================================================================+
|                                                                            |
|  PERMANENT THREADS                                                         |
|  ================                                                          |
|                                                                            |
|  +-----------------------------------+                                     |
|  | Caption Worker (daemon)           |                                     |
|  | - Reads from _caption_queue       |                                     |
|  | - Rate limited: 2s min interval   |                                     |
|  | - Drains queue on backlog         |                                     |
|  | - Updates manifest + Qdrant       |                                     |
|  +-----------------------------------+                                     |
|                                                                            |
|  ON-DEMAND THREADS                                                         |
|  =================                                                         |
|                                                                            |
|  Live Stream Session:                                                      |
|  +-----------------------------------+   +------------------------------+  |
|  | Reader Thread (no GPU)            |   | Detector Thread (GPU)        |  |
|  | - cv2.VideoCapture.read() loop    |   | - Picks latest raw frame     |  |
|  | - Updates _live_feed_frame        |   | - Runs detection (gpu_lock)  |  |
|  | - Updates _latest_raw_frame       |   | - Draws annotations          |  |
|  | - Pure I/O, no model calls        |   | - Spawns index sub-threads   |  |
|  +-----------------------------------+   | - Evaluates rules            |  |
|                                          | - Limited by Semaphore(2)    |  |
|                                          +------------------------------+  |
|                                                                            |
|  Video Indexing Job:                                                       |
|  +-----------------------------------+                                     |
|  | Index Worker (1 per job)          |                                     |
|  | - Sequential frame extraction     |                                     |
|  | - detect -> track -> index_frame  |                                     |
|  | - Updates index_jobs.json         |                                     |
|  +-----------------------------------+                                     |
|                                                                            |
|  Visual Search Session:                                                    |
|  +-----------------------------------+                                     |
|  | VS Worker (1-2 threads)           |                                     |
|  | - Video: single-thread sequential |                                     |
|  | - Stream: reader + processor      |                                     |
|  | - DINOv2 cosine similarity match  |                                     |
|  +-----------------------------------+                                     |
|                                                                            |
+============================================================================+
```

## Data Flow: Index Pipeline

```
                         IMAGE UPLOAD
                              |
                              v
                    +-------------------+
                    | detect_objects_   |
                    | from_frame()     |     <-- acquires _gpu_lock
                    | (YOLOE model)    |
                    +--------+----------+
                             |
                    +--------v----------+
                    | [Optional]        |
                    | verify_detections |     <-- Grounding DINO cross-check
                    +--------+----------+
                             |
                    +--------v----------+
                    | index_frame()     |     ~400 lines of orchestration
                    +--------+----------+
                             |
          +-------+----------+----------+----------+
          |       |          |          |          |
          v       v          v          v          v
     Save      Crop      Run OCR   Geo-       Batch Encode
     Frame     Objects   (if on)   reference   Crop Embeddings
     + thumb   + thumbs            (if telem)  (Qwen3/DINOv2)
          |       |          |          |          |
          +-------+----+-----+----------+----------+
                        |
               +--------v----------+
               |  Upsert Objects   |     --> Qdrant yoloe_objects
               |  (per-crop)       |         (2048-dim or 768-dim vectors)
               +--------+----------+
                        |
               +--------v----------+
               |  Encode Frame     |     --> Qwen3-VL / OpenCLIP / CLIP
               |  Embedding        |
               +--------+----------+
                        |
               +--------v----------+
               |  Upsert Frame     |     --> Qdrant yoloe_frames
               |  Point            |         (2048-dim or 512-dim vector)
               +--------+----------+
                        |
               +--------v----------+
               |  Queue Caption    |     --> _caption_queue (async)
               |  (non-blocking)   |
               +--------+----------+
                        |
               +--------v----------+
               |  Update Manifest  |     --> index_manifest.json
               +-------------------+
```

## Data Flow: Search Pipeline

```
                    TEXT / IMAGE QUERY
                           |
                           v
                 +-------------------+
                 | _encode_query_    |
                 | vector()          |     <-- acquires _gpu_lock
                 |                   |
                 | Text: tokenize +  |
                 |   model.encode()  |
                 | Image: preprocess |
                 |   + model.encode()|
                 | Both: average     |
                 +--------+----------+
                          |
                          v
                 +-------------------+
                 | Qdrant            |
                 | query_points()    |     Cosine similarity search
                 |                   |
                 | FRAMES collection |     (for text/image/hybrid search)
                 | -or-              |
                 | OBJECTS collection|     (for object/crop search)
                 +--------+----------+
                          |
                          v
                 +-------------------+
                 | _format_frame_    |
                 | result()          |     Enriches with metadata
                 |                   |
                 | + caption, tags   |
                 | + detected objects|
                 | + OCR text        |
                 | + geo coords     |
                 | + thumbnails     |
                 +--------+----------+
                          |
                          v
                    JSON RESPONSE
```

## Storage Architecture

```
+============================================================================+
|                          STORAGE LAYER                                      |
+============================================================================+
|                                                                            |
|  VECTOR DATABASE (Qdrant - local file-based)                               |
|  ===========================================                               |
|                                                                            |
|  index_data/vector_db/                                                     |
|  +-------------------------+    +---------------------------+              |
|  | yoloe_objects           |    | yoloe_frames              |              |
|  | (one point per crop)    |    | (one point per frame)     |              |
|  |                         |    |                           |              |
|  | Vector: 2048d (Qwen3)   |    | Vector: 2048d (Qwen3)    |              |
|  |    or   768d (DINOv2)   |    |    or   512d (CLIP)       |              |
|  |                         |    |                           |              |
|  | Payload:                |    | Payload:                  |              |
|  |  - frame_id             |    |  - frame_id               |              |
|  |  - class_label          |    |  - caption                |              |
|  |  - confidence           |    |  - tags                   |              |
|  |  - bbox, crop_path      |    |  - detected_objects[]     |              |
|  |  - ocr, license_plates  |    |  - telemetry{}            |              |
|  |  - track_id             |    |  - frame_footprint        |              |
|  |  - object_lat/lon       |    |  - drone_lat/lon          |              |
|  |  - drone_model          |    |  - source_type/label      |              |
|  +-------------------------+    +---------------------------+              |
|                                                                            |
|  benchmark_data/vector_db/                                                 |
|  +----------------------------------------------+                         |
|  | bench_dinov2_small | bench_dinov2_base | ...  |  (per-model collections)|
|  +----------------------------------------------+                         |
|                                                                            |
|  FILE SYSTEM                                                               |
|  ===========                                                               |
|                                                                            |
|  index_data/                                                               |
|  +-- frames/                    Full-resolution indexed frames             |
|  +-- frames_annotated/          Frames with bbox overlays                  |
|  +-- frames_thumb/              640px max thumbnails                       |
|  +-- frames_annotated_thumb/    Annotated thumbnails                       |
|  +-- crops/                     Individual object crops                    |
|  +-- crops_thumb/               200px max crop thumbnails                  |
|  +-- videos/                    Copied source video files                  |
|  +-- index_manifest.json        Master frame/object metadata              |
|  +-- index_jobs.json            Async video job tracking                  |
|  +-- live_events.json           Rule-triggered events log                 |
|                                                                            |
|  JSON MANIFESTS                                                            |
|  ===============                                                           |
|                                                                            |
|  index_manifest.json:                                                      |
|  {                                                                         |
|    "frames": [{frame_id, frame_path, frame_hash, object_count,            |
|                created_at, source_video, caption, tags, ...}],             |
|    "videos": [...],                                                        |
|    "objects_indexed": 312,                                                 |
|    "class_counts": {"person": 42, "car": 31},                             |
|    "sessions": [...]                                                       |
|  }                                                                         |
|                                                                            |
+============================================================================+
```

## Module Dependency Graph

```
+============================================================================+
|                     MODULE DEPENDENCIES                                     |
+============================================================================+

  config.yaml
       |
       v
  +----+----+
  |web_app.py| ---- loads config, creates Flask app, defines _gpu_lock
  +----+----+
       |
       |  Dependency Injection: detect_fn, class_name_fn, _gpu_lock
       |
       +--------+------------------+
       |        |                  |
       v        v                  v
  benchmark.py  reid_experiment.py  (Blueprints registered)
       |              |
       |              v
       |        reid_models.py      (lazy import inside routes)
       |              |
       |              v
       |        models/             (cloned ReID repos)
       |          +-- CLIP-ReID/
       |          +-- TransReID/
       |          +-- SOLIDER-REID/
       |
       +-- geo_utils.py            (pure functions, imported by web_app)
       +-- tracking.py             (ByteTrack wrapper, imported by web_app)
       +-- rules_engine.py         (rule evaluation, imported by web_app)
       +-- license_plate.py        (plate detect+OCR, imported by web_app)
       +-- cleanup_index.py        (utility, imported by web_app)
```

## Embedding Model Selection Cascade

```
  config.yaml
       |
       v
  use_qwen3_vl_embed: true/false
  use_openclip: true/false
  use_dinov2: true/false
       |
       v
  FRAME EMBEDDING (what model encodes full frames for search):

  if use_qwen3_vl_embed  -->  Qwen3-VL-Embedding-2B (2048-dim)
  elif use_openclip       -->  OpenCLIP ViT-B/32 (512-dim)
  else                    -->  CLIP ViT-B/32 (512-dim)


  OBJECT CROP EMBEDDING (what model encodes detected object crops):

  if use_qwen3_vl_embed  -->  Qwen3-VL-Embedding-2B (2048-dim)
  elif use_dinov2         -->  DINOv2-base (768-dim)
  else                    -->  zeros (no object search)


  SEARCH QUERY ENCODING (must match the embedding used at index time):

  Text query:  same model chain as frame embedding
  Image query: same model chain as frame embedding (for frame search)
                same model chain as crop embedding (for object search)
```

## Georeferencing Pipeline

```
  User provides per-frame:
  +-- drone_model (e.g. "M3D_Wide")
  +-- GPS: latitude, longitude, elevation
  +-- Attitude: yaw, pitch, roll
  +-- Gimbal: yaw, pitch, roll
  +-- zoom_factor
       |
       v
  +---------------------+
  | CAMERA_SPECS lookup  |     sensor_width, focal_length, resolution
  +----------+----------+
             |
             v
  +----------+----------+
  | build_intrinsic_    |     K = [[fx, 0, cx],
  | matrix()            |          [0, fy, cy],
  +----------+----------+          [0,  0,  1]]
             |
             v
  +----------+----------+
  | build_rotation_     |     ZYX Euler rotation
  | matrix()            |     R = Rz(yaw) * Ry(pitch) * Rx(roll)
  +----------+----------+     Combined: drone attitude + gimbal angles
             |
             v
  +----------+----------+
  | For each detected   |     Ray casting from camera through pixel
  | object bbox center: |     to ENU ground plane (z=0)
  |                     |
  | pixel (u,v)         |     pixel_cam = K^-1 * [u, v, 1]
  |   -> camera ray     |     ray_enu = R * pixel_cam
  |   -> ENU ground     |     t = -elevation / ray_enu[2]
  |   -> lat/lon        |     east, north = ray_enu[:2] * t
  +----------+----------+     lat/lon = enu_to_geodetic(east, north)
             |
             v
  Stored in object payload: object_lat, object_lon
  Stored in frame payload:  telemetry{}, frame_footprint[]
```

---

# Problems with Current Architecture (for Scalable Redesign)

## 1. Single-Process Monolith

```
  CURRENT:

  Client A ---+
  Client B ---+--> [Single Flask Process] --> [Single _gpu_lock] --> GPU
  Client C ---+

  PROBLEM:
  - One process, one GIL, one GPU lock
  - ALL clients queue behind a single threading.Lock
  - No horizontal scaling possible
  - A long GPU operation blocks ALL other requests
  - No request prioritization
```

## 2. Synchronous GPU Bottleneck

```
  CURRENT:

  HTTP Request --> acquire _gpu_lock --> GPU inference --> release --> respond

  PROBLEM:
  - Flask thread holds _gpu_lock for entire inference duration
  - Other threads blocked waiting (100ms-2000ms per operation)
  - Caption worker competes with search/detection requests
  - No queuing, no backpressure, no timeout
  - 12GB VRAM limits concurrent model loading
```

## 3. File-Based Storage

```
  CURRENT:

  Qdrant: local file-based (no server, no replication)
  Manifests: JSON files (no concurrent write safety)
  Images: local filesystem (no CDN, no distributed storage)

  PROBLEM:
  - JSON manifest: no atomicity, race conditions on concurrent writes
  - Qdrant local: single-reader/writer, no scaling
  - No data backup strategy
  - File I/O on same disk as database
```

## 4. Tight Coupling

```
  CURRENT:

  web_app.py (4500+ lines):
    - HTTP routing
    - ML model management
    - Business logic (indexing, search, live stream)
    - Storage layer (Qdrant, filesystem, manifests)
    - Background workers (caption, video indexing)
    - Configuration management
    ALL IN ONE FILE

  PROBLEM:
  - Cannot scale individual components independently
  - Cannot deploy detection separately from search
  - Cannot add GPU workers without rewriting
  - Testing requires loading entire application
```

## 5. No Authentication / Multi-tenancy

```
  CURRENT:

  - No auth on any endpoint
  - Single shared data store
  - No rate limiting
  - No request isolation
  - cleanup_index wipes EVERYTHING
```

## 6. Fragile State Management

```
  CURRENT:

  Module-level globals:
    _live_running = False
    _live_feed_frame = None
    _vs_running = False
    _vs_matches = []
    index_jobs = {}
    ...dozens more

  PROBLEM:
  - Only one live stream at a time (global state)
  - Only one visual search at a time (global state)
  - Server restart loses all in-memory state
  - No persistence for live stream state
  - No recovery mechanism
```

## Summary: Current vs. Required

```
+-------------------+---------------------------+----------------------------------+
| Aspect            | Current (POC)             | Required (Production)            |
+-------------------+---------------------------+----------------------------------+
| Concurrency       | threading.Lock (1 at a    | Task queue + worker pool         |
|                   | time)                     | (many concurrent)                |
+-------------------+---------------------------+----------------------------------+
| Scaling           | Single process            | Horizontal: multiple workers,    |
|                   |                           | load balancer, GPU pool          |
+-------------------+---------------------------+----------------------------------+
| GPU Management    | All models in one         | Dedicated GPU workers per        |
|                   | process, shared lock      | model type, separate processes   |
+-------------------+---------------------------+----------------------------------+
| Storage           | Local Qdrant + JSON       | Qdrant cluster / managed DB,     |
|                   | files                     | object storage (S3/MinIO)        |
+-------------------+---------------------------+----------------------------------+
| API Framework     | Flask (sync, GIL-bound)   | FastAPI (async) or gRPC          |
+-------------------+---------------------------+----------------------------------+
| Task Processing   | In-process threads        | Celery/RQ/Temporal workers       |
|                   |                           | with GPU affinity                |
+-------------------+---------------------------+----------------------------------+
| State             | Module-level globals      | Redis/DB-backed state            |
+-------------------+---------------------------+----------------------------------+
| Auth              | None                      | JWT/API keys, RBAC               |
+-------------------+---------------------------+----------------------------------+
| Monitoring        | /health endpoint          | Prometheus, Grafana, structured  |
|                   |                           | logging, tracing                 |
+-------------------+---------------------------+----------------------------------+
| Reliability       | No recovery, no retries   | Retry queues, dead letter,       |
|                   |                           | circuit breakers                 |
+-------------------+---------------------------+----------------------------------+
| Geo Processing    | Inline in index_frame()   | Dedicated geo service with       |
|                   |                           | batch processing                 |
+-------------------+---------------------------+----------------------------------+
```
