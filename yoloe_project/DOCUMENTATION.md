# YOLOE Multi-Modal Detection Platform — Technical Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Installation & Setup](#3-installation--setup)
4. [Configuration](#4-configuration)
5. [Models & Embeddings](#5-models--embeddings)
6. [Core Features](#6-core-features)
   - 6.1 [Object Detection](#61-object-detection)
   - 6.2 [Frame & Video Indexing](#62-frame--video-indexing)
   - 6.3 [Semantic Search](#63-semantic-search)
   - 6.4 [Live Stream Processing](#64-live-stream-processing)
   - 6.5 [Visual Search (Re-Identification)](#65-visual-search-re-identification)
   - 6.6 [Georeferencing](#66-georeferencing)
   - 6.7 [Auto-Captioning](#67-auto-captioning)
   - 6.8 [OCR (Optical Character Recognition)](#68-ocr-optical-character-recognition)
   - 6.9 [Object Tracking](#69-object-tracking)
   - 6.10 [Rules Engine](#610-rules-engine)
   - 6.11 [License Plate Detection](#611-license-plate-detection)
   - 6.12 [Benchmark Extension](#612-benchmark-extension)
7. [API Reference](#7-api-reference)
8. [Frontend (Dashboard)](#8-frontend-dashboard)
9. [Vector Database (Qdrant)](#9-vector-database-qdrant)
10. [GPU & Threading Architecture](#10-gpu--threading-architecture)
11. [Data Flow Diagrams](#11-data-flow-diagrams)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Project Overview

### 1.1 Purpose

The YOLOE Multi-Modal Detection Platform is a comprehensive Flask-based web application for real-time object detection, video analysis, semantic search, georeferencing, and re-identification. It combines multiple AI models — YOLOE for detection, Qwen3-VL for embeddings, DINOv2 for visual similarity, and Qwen2-VL for captioning — into a unified dashboard with 58 API endpoints.

### 1.2 Key Capabilities

| Capability | Description |
|-----------|-------------|
| **Object Detection** | Text-prompted, visual-prompted, and prompt-free detection (4,585 classes) |
| **Video Indexing** | Automatic frame sampling, detection, embedding, and storage in vector database |
| **Semantic Search** | Text-to-image, image-to-image, hybrid, and object-level visual search |
| **Live Stream** | Real-time detection and indexing from RTSP/webcam streams with MJPEG feed |
| **Visual Search** | Upload reference image → scan video/stream for re-identification matches |
| **Georeferencing** | Pixel-to-GPS coordinate mapping for 9 DJI drone camera models |
| **Auto-Captioning** | Automatic scene descriptions via Qwen2-VL-2B |
| **OCR** | Text extraction from object crops via PaddleOCR |
| **Tracking** | ByteTrack multi-object tracking with stationarity detection |
| **Rules Engine** | Real-time event detection (co-occurrence, proximity, temporal, count rules) |
| **License Plates** | Vehicle plate detection and OCR during indexing |
| **Benchmark** | Model comparison suite with 8 embedding models and 5 detection models |

### 1.3 Technology Stack

| Component | Technology |
|-----------|------------|
| Backend | Python 3.10, Flask, threading |
| ML Framework | PyTorch, Ultralytics, Transformers 5.1.0 |
| Detection | YOLOE-11S, YOLO-World, Grounding DINO, OWLv2 |
| Embeddings | Qwen3-VL-Embedding-2B (2048-dim), DINOv2 (768-dim), OpenCLIP (512-dim) |
| Captioning | Qwen2-VL-2B-Instruct |
| OCR | PaddleOCR |
| Vector DB | Qdrant (embedded, local) |
| Frontend | HTML5, CSS3, JavaScript, Leaflet.js |
| GPU | CUDA (NVIDIA RTX A2000 12GB) |
| Config | YAML + environment variable overrides |

---

## 2. System Architecture

### 2.1 High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          CLIENT (Browser)                                │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  Detection │ Search & Index │ Live Stream │ Visual Search │ ...  │   │
│   │            Tabs / Pages (7 total)                                │   │
│   │  Leaflet.js Map │ MJPEG Feeds │ Match Gallery │ Stats Panel     │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
                                │ HTTP / REST / MJPEG
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                       BACKEND (Flask, threaded=True)                      │
│                                                                          │
│   ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│   │  Detection   │  │   Indexing    │  │   Search     │  │   Live     │  │
│   │  /detect     │  │ /index_frame │  │ /search_text │  │  /live/*   │  │
│   │  3 methods   │  │ /index_video │  │ /search_image│  │  MJPEG     │  │
│   └─────────────┘  └──────────────┘  │ /search_*    │  │  Events    │  │
│                                       └──────────────┘  └────────────┘  │
│   ┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐  │
│   │ Visual Srch │  │   Geo        │  │  Captioner   │  │  Benchmark │  │
│   │ /visual_*   │  │ /pixel_to_*  │  │  Background  │  │  Blueprint │  │
│   │ DINOv2      │  │ geo_utils.py │  │  Worker      │  │  14 routes │  │
│   └─────────────┘  └──────────────┘  └──────────────┘  └────────────┘  │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │                        Model Layer                               │   │
│   │  YOLOE │ Qwen3-VL-Embed │ DINOv2 │ Qwen2-VL │ PaddleOCR │ ... │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                │                                         │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  _gpu_lock (threading.Lock) — serializes ALL GPU operations      │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
                                │
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
        ┌──────────────┐ ┌──────────┐ ┌─────────────────┐
        │   Qdrant     │ │  Disk    │ │  GPU (CUDA)     │
        │ yoloe_frames │ │ index_*  │ │ RTX A2000 12GB  │
        │ yoloe_objects│ │ crops/   │ │ ~8.5GB used     │
        └──────────────┘ └──────────┘ └─────────────────┘
```

### 2.2 Directory Structure

```
/workspace/multimodal_detection/yoloe_project/
├── web_app.py                      # Main Flask application (4,273 lines)
├── config.yaml                     # Runtime configuration
├── geo_utils.py                    # Georeferencing: pinhole camera, GPS
├── tracking.py                     # ByteTrack multi-object tracking
├── rules_engine.py                 # Event detection rules
├── license_plate.py                # License plate detection + OCR
├── benchmark.py                    # Benchmark evaluation extension (Blueprint)
├── cleanup_index.py                # CLI tool to clean indexed data
├── requirements.txt                # Python dependencies
├── DOCUMENTATION.md                # This file
│
├── templates/
│   ├── index.html                  # Main dashboard UI (3,825 lines)
│   └── benchmark.html              # Benchmark evaluation UI
│
├── uploads/                        # Temporary uploaded images
├── detection_results/              # Detection output images with annotations
│
├── index_data/                     # All indexed data
│   ├── frames/                     # Raw indexed frames
│   ├── frames_annotated/           # Annotated frames (boxes drawn)
│   ├── frames_thumb/               # Frame thumbnails
│   ├── frames_annotated_thumb/     # Annotated frame thumbnails
│   ├── crops/                      # Object crops extracted from detections
│   ├── crops_thumb/                # Crop thumbnails
│   ├── videos/                     # Uploaded videos for indexing
│   ├── vector_db/                  # Qdrant embedded storage
│   ├── index_manifest.json         # Frame/video/class metadata
│   ├── index_jobs.json             # Video indexing job tracker
│   └── live_events.json            # Live stream rule events
│
├── benchmark_data/                 # Benchmark extension data (separate from main)
│   ├── crops/                      # Benchmark-labeled crops
│   ├── crops_thumb/                # Thumbnails
│   ├── uploads/                    # Benchmark image uploads
│   ├── annotated/                  # Annotated detection images
│   ├── vector_db/                  # Separate Qdrant DB per model
│   └── labels.json                 # Crop labels + detector metadata
│
├── visual_search_matches/          # Saved re-identification match crops
│
├── yoloe-11s-seg.pt                # YOLOE text/visual model weights
├── yoloe-11s-seg-pf.pt            # YOLOE prompt-free model weights
│
├── DJI_Drone_ImageDataset/         # Test images from DJI drones
├── YOLOE_TEST_IMAGES/              # Additional test images
├── reference_images/               # Sample reference images
└── test_images/                    # Sample test images
```

### 2.3 File Summary

| File | Lines | Purpose |
|------|-------|---------|
| `web_app.py` | ~4,273 | Main Flask app: all routes, models, indexing, search, live, visual search |
| `templates/index.html` | ~3,825 | Full dashboard UI: 7 page tabs, modals, MJPEG feeds, Leaflet map |
| `benchmark.py` | ~1,200 | Benchmark Blueprint: 8 embedding models, 5 detection models, evaluation |
| `templates/benchmark.html` | ~800 | Benchmark UI: upload, label, embed, search, evaluate |
| `geo_utils.py` | ~180 | Pinhole camera model, ZYX Euler rotations, GPS intersection |
| `tracking.py` | ~130 | ByteTrack wrapper, track history, stationarity detection |
| `rules_engine.py` | ~200 | Rule types: co-occurrence, proximity, temporal, count |
| `license_plate.py` | ~120 | YOLO plate detector + PaddleOCR text extraction |
| `config.yaml` | ~60 | YAML configuration for all models and parameters |

---

## 3. Installation & Setup

### 3.1 Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (12GB+ VRAM recommended)
- 16GB+ system RAM
- ~10GB disk for models + indexed data

### 3.2 Dependencies

```bash
pip install -r requirements.txt
```

Key packages:
- `ultralytics>=8.4.0` — YOLOE detection
- `flask` — Web server
- `torch`, `torchvision` — PyTorch with CUDA
- `transformers>=5.1.0` — Qwen3-VL, Qwen2-VL, OWLv2
- `qdrant-client` — Vector database
- `opencv-python-headless` — Image/video processing
- `open_clip_torch` — OpenCLIP embeddings (optional)
- `paddleocr`, `paddlepaddle-gpu` — OCR engine
- `pyyaml` — Configuration management
- `pillow`, `numpy`, `psutil` — Utilities

### 3.3 Quick Start

```bash
cd /workspace/multimodal_detection/yoloe_project

# Install dependencies
pip install -r requirements.txt

# Start the server
python web_app.py

# Access dashboard
# Local:  http://localhost:5000
# Remote: http://<server-ip>:5000
```

### 3.4 First Run

On first run, models are downloaded automatically:
- YOLOE weights (~27MB each)
- Qwen3-VL-Embedding-2B (~4GB)
- Qwen2-VL-2B-Instruct (~4GB)
- DINOv2-base (~350MB)
- PaddleOCR models (~100MB)

---

## 4. Configuration

### 4.1 config.yaml

All runtime settings are in `config.yaml`. Changes can be made via the Settings UI tab or by editing the file directly (restart required for most changes).

```yaml
app:
  max_upload_mb: 200           # Max upload file size in MB
  log_level: INFO              # Logging level: DEBUG, INFO, WARNING, ERROR

indexing:
  fps: 1                       # Frame sampling rate for video indexing
  conf_thres: 0.25             # Detection confidence threshold
  frame_interval_limit: 10     # Max frames per embedding batch

models:
  detector:
    type: yoloe_prompt_free    # yoloe_prompt_free | yoloe_text_visual
    weights: yoloe-11s-seg-pf.pt

  verifier:
    enabled: false             # Optional second-pass verification
    type: grounding_dino
    model_name: groundingdino_swinb_cogcoor
    conf_threshold: 0.35

  embeddings:
    use_openclip: false        # Enable OpenCLIP for frame embeddings
    openclip_model: ViT-B-32
    openclip_pretrained: laion2b_s34b_b79k

    use_qwen3_vl_embed: true   # PRIMARY: Qwen3-VL for frames + objects
    qwen3_embed_model: Qwen/Qwen3-VL-Embedding-2B
    qwen3_embed_dim: 2048

    use_dinov2: true           # DINOv2 fallback for objects
    dinov2_model: facebook/dinov2-base
    dinov2_embed_dim: 768

  captioner:
    enabled: true              # Auto-captioning of indexed frames
    model_id: Qwen/Qwen2-VL-2B-Instruct
    min_interval_sec: 2.0      # Minimum seconds between captions

  ocr:
    enabled: true              # OCR text extraction on crops
    engine: paddleocr

  tracker:
    enabled: false             # ByteTrack multi-object tracking
    type: bytetrack
    track_buffer: 30           # Frames to keep lost tracks
    track_thresh: 0.5          # Detection threshold for tracking
    match_thresh: 0.8          # IoU threshold for association

  license_plate:
    enabled: false             # License plate detection on vehicle crops
    detector_model: yolov8n
    ocr_engine: paddleocr
    min_plate_width: 50

  reranker:
    enabled: false             # Qwen2.5-VL reranking of search results
    model_id: Qwen/Qwen2.5-VL-3B-Instruct
    rerank_top_k: 100

qdrant:
  objects_collection: yoloe_objects
  frames_collection: yoloe_frames

live:
  fps: 1                       # Live stream processing FPS
  conf_thres: 0.25             # Live detection confidence
  max_events: 200              # Max rule events to retain
```

### 4.2 Environment Variable Overrides

Every config option can be overridden with environment variables:

| Variable | Config Key | Default |
|----------|-----------|---------|
| `APP_MAX_UPLOAD_MB` | `app.max_upload_mb` | 200 |
| `APP_LOG_LEVEL` | `app.log_level` | INFO |
| `INDEX_FPS` | `indexing.fps` | 1 |
| `INDEX_CONF` | `indexing.conf_thres` | 0.25 |
| `DETECTOR_TYPE` | `models.detector.type` | yoloe_prompt_free |
| `DETECTOR_WEIGHTS` | `models.detector.weights` | yoloe-11s-seg-pf.pt |
| `USE_OPENCLIP` | `models.embeddings.use_openclip` | false |
| `USE_QWEN3_VL_EMBED` | `models.embeddings.use_qwen3_vl_embed` | true |
| `USE_DINOV2` | `models.embeddings.use_dinov2` | true |
| `CAPTION_ENABLED` | `models.captioner.enabled` | true |
| `OCR_ENABLED` | `models.ocr.enabled` | true |

### 4.3 Settings API

- **GET `/api/config`** — Returns current configuration as JSON
- **POST `/api/config`** — Updates configuration and saves to `config.yaml`

---

## 5. Models & Embeddings

### 5.1 Detection Models

#### YOLOE (Primary)

| Property | Value |
|----------|-------|
| Architecture | YOLO11 + RepRTA/SAVPE/LRPC modules |
| Weights | `yoloe-11s-seg-pf.pt` (prompt-free), `yoloe-11s-seg.pt` (text/visual) |
| Input Size | 640×640 |
| Parameters | ~13.7M |
| VRAM | ~0.5GB |
| Classes | 4,585 (prompt-free) or user-defined (text/visual) |

Three detection modes:
- **Text Prompt**: User provides class names → CLIP text encoding → detection
- **Visual Prompt**: User provides reference crop → SAVPE visual encoding → detection
- **Prompt-Free**: Automatic detection using built-in 4,585-class vocabulary via LRPC module

#### Additional Detection Models (Benchmark)

| Model | Type | Key Notes |
|-------|------|-----------|
| YOLO-World v2 (L) | Open-vocab, text-prompted | Auto-downloads weights |
| Grounding DINO (SwinT) | Transformer, zero-shot | Config from package + HF checkpoint |
| OWLv2 (base) | Google open-vocab | Via transformers library |
| Florence-2 (base) | Multi-task VLM | Disabled (incompatible with transformers 5.x) |

### 5.2 Embedding Models

#### Qwen3-VL-Embedding-2B (Primary)

| Property | Value |
|----------|-------|
| Model | `Qwen/Qwen3-VL-Embedding-2B` |
| Dimension | 2048 |
| VRAM | ~4GB (fp16) |
| Use Cases | Frame embeddings, object crop embeddings, text query embeddings |
| Pooling | Last token (EOS) via `_pooling_last()` |
| Processor | `Qwen3VLProcessor` with `padding_side='right'` |
| System Instruction | `"Represent the user's input."` |

Functions:
- `encode_frame_embedding_qwen3vl(pil_image)` — Full frame → 2048-dim vector
- `encode_text_embedding_qwen3vl(text)` — Text query → 2048-dim vector
- `encode_crop_embedding_qwen3vl(pil_image)` — Object crop → 2048-dim vector
- `encode_crop_embeddings_qwen3vl_batch(pil_images)` — Batch crop encoding

#### DINOv2 (Object Fallback / Visual Search)

| Property | Value |
|----------|-------|
| Model | `facebook/dinov2-base` |
| Dimension | 768 |
| VRAM | ~350MB |
| Use Cases | Object crop embeddings (fallback), visual search re-identification |
| Pooling | CLS token |

Functions:
- `encode_crop_embedding_dinov2(pil_image)` — Single crop → 768-dim vector
- `encode_crop_embeddings_dinov2_batch(pil_images)` — Batch crop encoding

#### OpenCLIP (Optional Frame Embeddings)

| Property | Value |
|----------|-------|
| Model | `ViT-B-32` (laion2b_s34b_b79k) |
| Dimension | 512 |
| Use Cases | Frame-level text and image search (when enabled) |

Functions:
- `encode_text_embedding_openclip(text)` — Text → 512-dim vector
- `encode_image_embedding_openclip(pil_image)` — Image → 512-dim vector
- `encode_image_embeddings_openclip_batch(pil_images)` — Batch encoding

#### CLIP (Legacy Fallback)

| Property | Value |
|----------|-------|
| Model | `openai/clip-vit-base-patch32` |
| Dimension | 512 |
| Status | Used when both OpenCLIP and Qwen3-VL are disabled |

### 5.3 Captioning Model

#### Qwen2-VL-2B-Instruct

| Property | Value |
|----------|-------|
| Model | `Qwen/Qwen2-VL-2B-Instruct` |
| VRAM | ~4GB (fp16, CUDA) |
| Latency | ~1.8s per caption |
| Prompt | `"Describe the scene briefly and list key objects."` |
| Rate Limit | 2-second minimum interval |

### 5.4 OCR Model

#### PaddleOCR

| Property | Value |
|----------|-------|
| Engine | PaddleOCR with GPU acceleration |
| Integration | Automatic on object crops during indexing |
| Output | List of `{text, confidence, bbox}` per crop |

### 5.5 GPU Memory Budget

| Model | VRAM (approx.) |
|-------|----------------|
| YOLOE-11S | ~0.5GB |
| Qwen3-VL-Embedding-2B | ~4GB |
| Qwen2-VL-2B Captioner | ~4GB |
| DINOv2-base | ~0.35GB |
| PaddleOCR | ~0.2GB |
| **Total** | **~8.5GB / 12GB** |

---

## 6. Core Features

### 6.1 Object Detection

Three detection methods accessible via the Detection page and `/detect` API:

#### Text Prompt
1. User provides class names (e.g., `"person, car, bus"`)
2. CLIP text encoder converts names to embeddings
3. YOLOE model detects matching objects
4. Returns annotated image + detection list with confidence scores

#### Visual Prompt
1. User provides a cropped reference image of the target object
2. SAVPE module encodes visual features from the reference
3. YOLOE finds visually similar objects in the target image
4. Supports one-shot detection of novel objects

#### Prompt-Free
1. YOLOE-PF model uses built-in vocabulary of 4,585 classes
2. No user input required — detects all recognizable objects
3. LRPC module handles vocabulary matching
4. Best for general scene understanding and maximum detection coverage

**API**: `POST /detect` (multipart form data)

### 6.2 Frame & Video Indexing

#### Single Frame Indexing

1. Upload frame via `/index_frame`
2. YOLOE prompt-free detection identifies all objects
3. Each detection is cropped and saved to `index_data/crops/`
4. Thumbnails generated for frames and crops
5. **Frame embedding**: Qwen3-VL encodes full frame → stored in `yoloe_frames` collection
6. **Crop embeddings**: Qwen3-VL encodes each crop → stored in `yoloe_objects` collection
7. OCR runs on each crop (if enabled)
8. License plate detection runs on vehicle crops (if enabled)
9. Caption generated asynchronously via background worker
10. SHA-256 deduplication prevents re-indexing identical frames

**Telemetry support**: Users can provide GPS coordinates, altitude, attitude angles, gimbal angles, and drone model for each frame — enabling georeferencing of all detections.

#### Video Indexing

1. Upload video via `/index_video`
2. Background thread (`_index_video_worker`) processes frames at configured FPS
3. Frame sampling: extracts frames at `1/fps` intervals
4. Each sampled frame goes through the same pipeline as single-frame indexing
5. Job progress tracked via `/index_job/<job_id>`
6. Detection modes: prompt-free (default), text-prompted, visual-prompted
7. Source tracking links all frames back to their video

**API**: `POST /index_video`, `GET /index_job/<job_id>`

#### Data Management

- `GET /index_stats` — Frame count, object count, class distribution
- `GET /index_classes` — All detected classes with counts
- `GET /index_frames` — List indexed frames with pagination/filtering
- `GET /index_objects` — List indexed objects with filters
- `GET /index_sources` — List unique video/stream sources
- `POST /cleanup_index` — Delete all indexed data
- `DELETE /delete_source/<id>` — Delete all frames from a source
- `DELETE /delete_frame/<id>` — Delete specific frame and associated objects

### 6.3 Semantic Search

Five search modes operating on two Qdrant collections:

#### Frame-Level Search (`yoloe_frames` collection)

| Mode | Endpoint | Input | Description |
|------|----------|-------|-------------|
| Text | `POST /search_text` | Natural language query | Qwen3-VL text → cosine similarity on frame embeddings |
| Image | `POST /search_image` | Uploaded image | Qwen3-VL image → cosine similarity on frame embeddings |
| Hybrid | `POST /search_hybrid` | Text + image | Averaged embeddings from both modalities |
| Advanced | `POST /search_advanced` | Text/image + filters | Adds confidence, class, bbox, time range, tracking filters |

Frame search uses two centralized helper functions:
- `_encode_query_vector(query_text, query_image)` — Produces embedding from text, image, or both
- `_format_frame_result(point)` — Standardizes result structure with crops, captions, telemetry, georeferencing

#### Object-Level Search (`yoloe_objects` collection)

| Mode | Endpoint | Input | Description |
|------|----------|-------|-------------|
| Object | `POST /search_objects` | Uploaded crop image | Qwen3-VL crop embedding → find similar objects |

Returns: matched crops with similarity scores, parent frame context, class labels, confidence scores, and geo-coordinates (if available).

#### License Plate Search

| Mode | Endpoint | Input | Description |
|------|----------|-------|-------------|
| Plate | `POST /search_by_plate` | Plate text string | Searches objects by extracted license plate text |

#### Search Results Include
- Crop thumbnails with similarity scores
- Parent frame (raw + annotated)
- Class label and confidence
- Caption (if generated)
- Geo-coordinates (if telemetry provided)
- OCR text (if detected)
- License plates (if detected)
- Leaflet.js map markers (for geo-referenced results)

### 6.4 Live Stream Processing

Real-time detection and indexing from RTSP streams, video files, or webcam input.

#### Architecture

Two-thread worker (`_live_worker`):

```
┌──────────────────┐           ┌──────────────────────┐
│   Reader Thread  │           │   Detector Thread    │
│   (CPU only)     │           │   (GPU + indexing)    │
│                  │  latest   │                      │
│  cap.read() ─────┼──frame──▶│  detect_objects()    │
│  Update feed buf │  buffer   │  annotate frame      │
│                  │           │  update MJPEG feed    │
│  Runs at max FPS │           │  index frame (async)  │
│  (no GPU needed) │           │  evaluate rules       │
└──────────────────┘           └──────────────────────┘
```

- **Reader thread**: Continuously reads frames from stream (no GPU). Updates a shared latest-frame buffer.
- **Detector thread**: Grabs latest frame at configured FPS interval. Runs YOLOE detection, annotates frame, updates MJPEG feed, triggers background indexing (semaphore-limited to 2 concurrent indexing threads), and evaluates rules engine.

#### MJPEG Feed

`GET /live/feed` serves a live annotated video stream using multipart JPEG encoding. Frames are annotated with bounding boxes, class labels, and confidence scores in real-time.

#### Rules Engine Integration

During live streaming, the rules engine evaluates each detection frame against configured rules. Events are stored in `live_events.json` and served via `GET /live/events`.

#### API

| Route | Method | Description |
|-------|--------|-------------|
| `/live/start` | POST | Start stream with URL, FPS, confidence, detection mode, rules |
| `/live/stop` | POST | Stop stream, join threads |
| `/live/feed` | GET | MJPEG video feed |
| `/live/status` | GET | Running state, event count, session ID |
| `/live/indexed_frames` | GET | Frames captured in current session |
| `/live/events` | GET | Rule-triggered events (max 200) |

### 6.5 Visual Search (Re-Identification)

Find a specific object or scene in a video file or live stream by comparing a reference image against all detected objects using embedding similarity.

#### Workflow

1. User uploads a **reference image** of the target
2. User provides a **video file** or **stream URL**
3. System embeds reference using DINOv2 (768-dim L2-normalized CLS token)
4. For each frame:
   - YOLOE detects all objects
   - Each crop is embedded with DINOv2
   - Cosine similarity (dot product) computed against reference embedding
   - Matches above threshold → annotated with **green** box + score
   - Non-matches → annotated with thin **red** box
5. Match crops saved to `visual_search_matches/` with metadata

#### Architecture

- **Video mode**: Single-thread sequential loop (read → skip by frame_interval → detect → embed → compare → annotate). Simple and reliable.
- **Stream mode**: Two-thread architecture (reader + processor), same pattern as live stream.

#### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `similarity_threshold` | 0.70 | Minimum cosine similarity to flag as match |
| `fps` | 2 | Processing frames per second |
| `conf_thres` | 0.25 | YOLOE detection confidence threshold |

#### API

| Route | Method | Description |
|-------|--------|-------------|
| `/visual_search/start` | POST | Upload reference + video/stream, start search |
| `/visual_search/stop` | POST | Stop search |
| `/visual_search/feed` | GET | MJPEG feed with green/red boxes |
| `/visual_search/status` | GET | Progress, match count, frames processed |
| `/visual_search/matches` | GET | Paginated match list with crops and scores |
| `/vs_matches/<filename>` | GET | Serve saved match crop images |

#### Conflict Guard

Visual search rejects if live stream is already running (`live_state["running"]` check). Both features compete for the GPU and would make each other unusably slow.

### 6.6 Georeferencing

Convert pixel coordinates in drone imagery to GPS lat/lon coordinates using a pinhole camera model.

#### Module: `geo_utils.py`

#### Supported Drone Cameras (9 Models)

| Drone Model | Camera | Resolution | Sensor (mm) | Focal Equiv. |
|-------------|--------|------------|-------------|--------------|
| DJI Matrice 3D | Wide | 5280×3956 | 17.3×13.0 | 24mm |
| DJI Matrice 3D | Tele | 4000×3000 | 6.4×4.8 | 162mm |
| DJI Matrice 4TD | Wide | 8064×6048 | 17.3×13.0 | 24mm |
| DJI Matrice 4TD | Tele | 4000×3000 | 6.4×4.8 | 113mm |
| DJI Matrice 30T | Wide | 8000×6000 | 6.4×4.8 | 24mm |
| DJI Matrice 30T | Tele | 8000×6000 | 6.4×4.8 | 113mm |
| DJI Matrice 30T | Thermal | 640×512 | 12.0×9.6 | 40mm |
| DJI Matrice 350 RTK | Wide | 8064×6048 | 13.2×8.8 | 24mm |
| DJI Matrice 350 RTK | Tele | 4000×3000 | 6.4×4.8 | 113mm |

#### Key Functions

```python
build_intrinsic_matrix(camera_spec, zoom_factor, img_w, img_h)
# → 3×3 camera intrinsic matrix K (focal length, principal point)

build_rotation_matrix(att_yaw, att_pitch, att_roll, gim_yaw, gim_pitch, gim_roll)
# → 3×3 rotation matrix: Camera → Gimbal → Body → NED → ENU

pixel_to_latlon(u, v, K, R, lat, lon, alt_agl)
# → (latitude, longitude) via ray-ground intersection (flat terrain)

compute_frame_footprint(K, R, lat, lon, alt_agl, img_w, img_h)
# → 4-corner polygon [[lat,lon], ...] of frame coverage on ground

compute_object_geolocations(bboxes, K, R, lat, lon, alt_agl)
# → List of (lat, lon) for each bbox center
```

#### Coordinate Systems

- **Camera frame** → **Gimbal frame** (gimbal yaw/pitch/roll)
- **Gimbal frame** → **Body frame** (body-fixed)
- **Body frame** → **NED** (North-East-Down, using attitude yaw/pitch/roll, ZYX Euler)
- **NED** → **ENU** (East-North-Up, geographic)
- **ENU** → **WGS84** (lat/lon via meters-per-degree conversion)

#### Telemetry Integration

When indexing frames, users can provide:
- Drone GPS: latitude, longitude, altitude AGL
- Attitude: yaw, pitch, roll
- Gimbal: yaw, pitch, roll
- Drone model (selects camera specs)
- Zoom factor

This data is stored in the frame's Qdrant payload as a `telemetry` dict. Object payloads receive computed `object_lat` and `object_lon`.

#### UI Integration

- **Click-to-Google-Maps**: When a frame has telemetry, clicking the modal image opens Google Maps at the clicked pixel's GPS coordinates
- **Leaflet.js map**: Search results with geo data display markers on an OpenStreetMap base layer with popups showing frame details
- **Frame footprint**: The 4-corner ground polygon is stored for spatial queries

#### API

| Route | Method | Description |
|-------|--------|-------------|
| `/pixel_to_latlon` | POST | Convert pixel (u,v) + frame_id → lat/lon |
| `/camera_specs` | GET | List all supported drone camera specs |

### 6.7 Auto-Captioning

Automatic scene description for indexed frames using Qwen2-VL-2B-Instruct.

#### Architecture

```
Frame indexed ──▶ Caption queue ──▶ Caption worker thread ──▶ Update manifest + Qdrant
                                        │
                                   Rate limited (2s min)
                                   Queue draining (keeps latest only)
                                   GPU fp16 on CUDA
```

- **Background worker**: `_caption_worker()` daemon thread runs continuously
- **Queue draining**: Under load, only the most recent caption request is kept (others discarded)
- **Rate limiting**: Minimum 2-second interval between captions to prevent GPU contention
- **Image preprocessing**: Frames resized to max 480px before captioning to save VRAM
- **Auto-patching**: Captions automatically update both the manifest JSON and Qdrant frame payload

#### Caption Output

Stored in frame payload as `caption` field. Example: `"An aerial view of a parking lot with several cars, trucks, and pedestrians. Key objects: cars, trucks, road markings, trees."`

### 6.8 OCR (Optical Character Recognition)

Automatic text extraction from object crops during indexing.

- **Engine**: PaddleOCR with GPU acceleration
- **Trigger**: Runs on every object crop during indexing (when enabled)
- **Output**: List of detected text regions, each with `{text, confidence, bbox}`
- **Storage**: `ocr_texts` field in object Qdrant payload
- **Search**: Text can be found via advanced search filters

### 6.9 Object Tracking

Multi-object tracking across video frames using ByteTrack.

#### Module: `tracking.py`

#### TrackingState Class

```python
class TrackingState:
    def __init__(self, track_buffer=30, track_thresh=0.5, match_thresh=0.8)

    def update(self, detections, frame_idx)
    # → Associates detections with existing tracks via IoU matching

    def get_history(self, track_id)
    # → Returns last 100 frames of positions for a track

    def get_all_tracks()
    # → Summary of all active tracks

    def is_stationary(self, track_id, seconds, fps)
    # → True if object hasn't moved (10% bbox width threshold) for N seconds

    def cleanup_old_tracks(self, current_frame)
    # → Removes tracks not seen for track_buffer frames
```

- **Backend**: Ultralytics ByteTrack (falls back to simple IoU matching if unavailable)
- **Integration**: Used during video indexing and live streaming
- **Track IDs**: Stored in object payloads for continuity queries
- **API**: `GET /tracks/<video_path>`, `GET /track_history/<track_id>`

### 6.10 Rules Engine

Real-time event detection during live streaming based on configurable rules.

#### Module: `rules_engine.py`

#### Rule Types

| Rule Type | Class | Trigger Condition |
|-----------|-------|-------------------|
| `no_people` | NoPeopleRule | Specified class is **absent** from detections |
| `all_of` | CoOccurrenceRule | **All** specified classes present simultaneously |
| `any_of` | AnyOfRule | **At least one** of the specified classes present |
| `temporal` | TemporalRule | Object stationary for N seconds (requires tracking) |
| `proximity` | ProximityRule | Two classes within pixel distance threshold |
| `count` | CountRule | Object count of a class within min/max range |

#### Rule Configuration Example (JSON)

```json
[
  {
    "type": "all_of",
    "classes": ["person", "vehicle"],
    "message": "Person near vehicle detected"
  },
  {
    "type": "count",
    "class": "person",
    "min": 5,
    "message": "Large group detected"
  },
  {
    "type": "temporal",
    "class": "person",
    "seconds": 30,
    "message": "Person loitering"
  }
]
```

#### Integration
- Rules are passed when starting a live stream (`/live/start`)
- `RuleEngine.evaluate_all()` runs on each detection frame
- Events stored in `live_events.json`, served via `GET /live/events`
- Validation: `POST /rules/validate`

### 6.11 License Plate Detection

Automatic license plate detection and OCR on vehicle crops.

#### Module: `license_plate.py`

#### PlateDetector Workflow

1. Identify vehicle crops (classes: `car`, `truck`, `bus`, `motorcycle`, `van`)
2. Run YOLO plate detector on vehicle crop → plate bounding boxes
3. Extract plate region
4. Preprocess: bilateral filter → adaptive thresholding → upscale if small
5. Run PaddleOCR → extract text
6. Clean text: remove spaces, alphanumeric only, uppercase

#### Storage

License plates stored as `license_plates` array in object payload:
```json
{
  "license_plates": [
    {"text": "ABC1234", "confidence": 0.92, "bbox": [10, 20, 150, 60]}
  ]
}
```

#### Search

`POST /search_by_plate` — searches objects by plate text substring match.

### 6.12 Benchmark Extension

A separate evaluation module for comparing embedding and detection models.

#### Module: `benchmark.py` (Flask Blueprint at `/benchmark`)

#### Detection Models (5)

| Model | Key | Notes |
|-------|-----|-------|
| YOLOE Prompt-Free | `yoloe_pf` | 4,585 classes, no prompt |
| YOLO-World v2 (L) | `yolo_world` | Open-vocab, text-prompted |
| Grounding DINO (SwinT) | `grounding_dino` | Transformer, zero-shot |
| OWLv2 (base) | `owlv2` | Google open-vocab |
| Florence-2 (base) | `florence2` | Disabled (transformers 5.x incompatible) |

#### Embedding Models (8)

| Model | Key | Dimension |
|-------|-----|-----------|
| DINOv2-small | `dinov2_small` | 384 |
| DINOv2-base | `dinov2_base` | 768 |
| DINOv2-large | `dinov2_large` | 1024 |
| CLIP ViT-B/32 | `clip_base` | 512 |
| SigLIP-base | `siglip_base` | 768 |
| OpenCLIP ViT-B/32 | `openclip_base` | 512 |
| Qwen3-VL-Embedding-2B | `qwen3_vl` | 2048 |
| YOLOE-Backbone | `yoloe_backbone` | 512 |

#### Benchmark Workflow

1. **Upload**: Select detection model → upload image → detect objects → save crops + thumbnails
2. **Label**: Manual crop labeling (single or batch) via UI
3. **Embed**: Select embedding model → encode all labeled crops → store in model-specific Qdrant collection
4. **Search**: Query by image → compare results across models
5. **Evaluate**: Leave-one-out validation → confusion matrix, precision@5/10, score gap analysis

#### Key Features
- **Separate data directory**: `benchmark_data/` with own Qdrant DB, independent from main pipeline
- **VRAM management**: Models loaded/unloaded per operation to fit in 12GB
- **Preprocessing**: `_pad_to_square()` before encoding, `MIN_CROP_SIZE=32` filter
- **Normalized detection**: All 5 detection models return the same output format: `[{"class_name", "confidence", "bbox"}]`
- **Labels.json**: Stores `detector_model` + `detector_class` for provenance tracking

#### Benchmark API (14 Routes)

| Route | Method | Description |
|-------|--------|-------------|
| `/benchmark` | GET | Benchmark dashboard page |
| `/benchmark/models` | GET | List embedding models |
| `/benchmark/detection_models` | GET | List detection models |
| `/benchmark/detect` | POST | Detect with selected model |
| `/benchmark/crops` | GET | Get labeled/unlabeled crops |
| `/benchmark/label` | POST | Label crops (single/batch) |
| `/benchmark/delete_crops` | POST | Delete crops by ID |
| `/benchmark/embed` | POST | Embed labeled crops with model |
| `/benchmark/search` | POST | Search crops by image |
| `/benchmark/compare` | POST | Compare two embedding models |
| `/benchmark/batch_evaluate` | POST | Leave-one-out evaluation |
| `/benchmark/stats` | GET | Benchmark database statistics |
| `/benchmark/reset` | POST | Delete all benchmark data |
| `/benchmark/assets/<path>` | GET | Serve benchmark files |

---

## 7. API Reference

### 7.1 Complete Route Table (58 Endpoints)

#### Core & Status (4)

| Route | Method | Description |
|-------|--------|-------------|
| `/` | GET | Serve main dashboard |
| `/health` | GET | Health check |
| `/api/config` | GET | Get current configuration |
| `/api/config` | POST | Update configuration |

#### Detection (2)

| Route | Method | Description |
|-------|--------|-------------|
| `/detect` | POST | Run detection (text/visual/prompt-free) |
| `/detection_models` | GET | List available detection models |

#### Indexing (5)

| Route | Method | Description |
|-------|--------|-------------|
| `/index_frame` | POST | Upload and index a single frame |
| `/index_video` | POST | Upload and index entire video (background) |
| `/index_job/<job_id>` | GET | Check video indexing job status |
| `/index_stats` | GET | Database statistics |
| `/index_classes` | GET | All detected classes with counts |

#### Data Browsing (4)

| Route | Method | Description |
|-------|--------|-------------|
| `/index_frames` | GET | List indexed frames (paginated) |
| `/index_sources` | GET | List unique video/stream sources |
| `/index_objects` | GET | List indexed objects (paginated) |
| `/cleanup_index` | POST | Delete all indexed data |

#### Frame & Object Details (3)

| Route | Method | Description |
|-------|--------|-------------|
| `/frame_detail/<frame_id>` | GET | Detailed frame metadata + telemetry |
| `/frame/<frame_id>` | GET | Frame info + associated objects |
| `/object/<obj_id>` | GET | Object crop details |

#### Search (5)

| Route | Method | Description |
|-------|--------|-------------|
| `/search_text` | POST | Text-based frame search |
| `/search_image` | POST | Image-based frame search |
| `/search_hybrid` | POST | Combined text + image frame search |
| `/search_objects` | POST | Visual similarity object search |
| `/search_advanced` | POST | Advanced search with filters |

#### Live Stream (6)

| Route | Method | Description |
|-------|--------|-------------|
| `/live/start` | POST | Start live stream |
| `/live/stop` | POST | Stop live stream |
| `/live/feed` | GET | MJPEG annotated video feed |
| `/live/status` | GET | Stream status |
| `/live/indexed_frames` | GET | Session-captured frames |
| `/live/events` | GET | Rule-triggered events |

#### Visual Search (6)

| Route | Method | Description |
|-------|--------|-------------|
| `/visual_search/start` | POST | Start visual search |
| `/visual_search/stop` | POST | Stop visual search |
| `/visual_search/feed` | GET | MJPEG match-annotated feed |
| `/visual_search/status` | GET | Progress and match count |
| `/visual_search/matches` | GET | Paginated match list |
| `/vs_matches/<filename>` | GET | Serve match crop images |

#### Georeferencing (2)

| Route | Method | Description |
|-------|--------|-------------|
| `/pixel_to_latlon` | POST | Pixel coords → GPS lat/lon |
| `/camera_specs` | GET | Supported drone camera specs |

#### Tracking (2)

| Route | Method | Description |
|-------|--------|-------------|
| `/tracks/<video_path>` | GET | All tracks for a video |
| `/track_history/<track_id>` | GET | Position history for a track |

#### License Plate & Rules (2)

| Route | Method | Description |
|-------|--------|-------------|
| `/search_by_plate` | POST | Search by license plate text |
| `/rules/validate` | POST | Validate rules engine config |

#### Asset Serving (4)

| Route | Method | Description |
|-------|--------|-------------|
| `/index_assets/<path>` | GET | Serve frames, crops, thumbnails |
| `/output/<path>` | GET | Serve detection result images |
| `/uploads/<path>` | GET | Serve uploaded files |
| `/session_summary/<source_id>` | GET | Aggregate stats for a source |

#### Data Deletion (2)

| Route | Method | Description |
|-------|--------|-------------|
| `/delete_source/<source_id>` | DELETE | Delete all frames from a source |
| `/delete_frame/<frame_id>` | DELETE | Delete frame and its objects |

#### Benchmark (14 routes under `/benchmark` Blueprint)

See [Section 6.12](#612-benchmark-extension) for full benchmark route table.

### 7.2 Example API Calls

#### Detect Objects (Text Prompt)
```bash
curl -X POST \
  -F "method=text" \
  -F "classes=person,car,bus" \
  -F "conf_thres=0.25" \
  -F "target_image=@image.jpg" \
  http://localhost:5000/detect
```

#### Index a Frame with Telemetry
```bash
curl -X POST \
  -F "frame_image=@drone_image.jpg" \
  -F "conf_thres=0.25" \
  -F "drone_lat=37.7749" \
  -F "drone_lon=-122.4194" \
  -F "drone_alt_agl=120" \
  -F "att_yaw=45" \
  -F "att_pitch=0" \
  -F "att_roll=0" \
  -F "gim_yaw=0" \
  -F "gim_pitch=-90" \
  -F "gim_roll=0" \
  -F "drone_model=DJI Matrice 3D (Wide)" \
  http://localhost:5000/index_frame
```

#### Text Search
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"query": "person wearing yellow vest", "limit": 10}' \
  http://localhost:5000/search_text
```

#### Image Search
```bash
curl -X POST \
  -F "query_image=@reference.jpg" \
  -F "limit=10" \
  http://localhost:5000/search_image
```

#### Object Search
```bash
curl -X POST \
  -F "query_image=@object_crop.jpg" \
  -F "limit=20" \
  http://localhost:5000/search_objects
```

#### Start Live Stream
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{
    "source": "rtsp://camera-ip:554/stream",
    "fps": 2,
    "conf_thres": 0.25,
    "detection_mode": "prompt_free"
  }' \
  http://localhost:5000/live/start
```

#### Start Visual Search
```bash
curl -X POST \
  -F "reference_image=@target_person.jpg" \
  -F "video_file=@surveillance.mp4" \
  -F "source_type=video" \
  -F "similarity_threshold=0.70" \
  -F "fps=2" \
  -F "conf_thres=0.25" \
  http://localhost:5000/visual_search/start
```

#### Pixel to Lat/Lon
```bash
curl -X POST \
  -H "Content-Type: application/json" \
  -d '{"frame_id": "abc123", "u": 500, "v": 300}' \
  http://localhost:5000/pixel_to_latlon
```

---

## 8. Frontend (Dashboard)

### 8.1 Page Tabs (7)

The dashboard has 7 page tabs, each presenting a distinct feature area:

| Tab | Page ID | Description |
|-----|---------|-------------|
| **Detection** | `detection` | Manual object detection with model/method selection |
| **Search & Index** | `search_index` | Frame/video indexing + semantic search UI |
| **Live Stream** | `live` | Real-time stream processing with events panel |
| **Tracking** | `tracking` | Track visualization and filtering |
| **Settings** | `settings` | Model configuration, system info |
| **Visual Search** | `visual_search` | Re-identification via reference image |
| **Benchmark** | (external link) | Links to `/benchmark` page |

### 8.2 Detection Page

- **Method tabs**: Text Prompt, Visual Prompt, Prompt-Free
- **Controls**: Class name input, confidence slider, file upload (target + reference)
- **Results panel**: Annotated image display, detection list with class/confidence/bbox
- **Metrics panel**: Timing breakdown (total, inference, upload, save), FPS, GPU/CPU stats

### 8.3 Search & Index Page

- **Search panel**: Method tabs (Text, Image, Hybrid, Object), query inputs, limit slider, class/confidence filters
- **Index Frame panel**: Single frame upload with 9 telemetry fields for georeferencing
- **Index Video panel**: Video upload with FPS control and detection mode selection
- **Database Stats panel**: Frame count, object count, class distribution with clickable thumbnails
- **Results grid**: Paginated frame/object cards with thumbnails
- **Indexed Frames grid**: Browsable gallery with source filtering
- **Manage Data panel**: Cleanup, source/frame deletion

### 8.4 Live Stream Page

- **Stream Configuration**: URL input, FPS, confidence, detection mode, rules JSON editor
- **Live Feed**: MJPEG video stream with real-time annotations
- **Events panel**: Time-stamped rule events with descriptions
- **Indexed Frames panel**: Session frame gallery (last 50)

### 8.5 Visual Search Page

- **Left sidebar (controls)**:
  - Reference image upload with preview
  - Source type selector: Video File / Live Stream
  - Video file upload or stream URL input
  - Processing FPS, detection confidence, similarity threshold (slider 0–1)
  - Start / Stop buttons
  - Status indicator (dot: Running/Stopped)
  - Progress bar (video mode: percentage complete)
  - Match count summary
- **Right panel**:
  - MJPEG feed (green boxes = matches, red boxes = non-matches)
  - Match gallery grid (scrollable, newest first): crop thumbnail, similarity score, class, frame index

### 8.6 Settings Page

- **Models panel**: Toggles for OpenCLIP, Qwen3-VL, DINOv2, Captioner, OCR, Reranker
- **Indexing Config**: FPS, confidence threshold, frame interval limit
- **Live Stream Config**: Live FPS, live confidence, max events
- **System Info**: Real-time CPU, RAM, GPU stats
- **Save/Reset buttons**: Update `config.yaml`

### 8.7 Modals

- **Frame Detail Modal**: Full-resolution frame + annotated side-by-side, telemetry display, pixel-to-latlon click tool, Leaflet.js map
- **Session Summary Modal**: Class distribution, captions, tags, OCR texts, frame/object counts per source
- **Rule Builder Modal**: JSON editor for rules configuration

### 8.8 UI Design

- Dark theme with gradient background
- Card-based layout with rounded corners
- Color scheme: Purple (#7c3aed) and Cyan (#00d4ff)
- Responsive grid layout with CSS auto-fill
- MJPEG feeds via native `<img>` streaming
- Loading spinners during async operations
- Thumbnail grids with lazy-loading full-resolution on click

---

## 9. Vector Database (Qdrant)

### 9.1 Collections

The system uses Qdrant (embedded, local mode) with two primary collections:

#### `yoloe_frames` — Frame Embeddings

| Property | Value |
|----------|-------|
| Vector Size | 2048 (Qwen3-VL) or 512 (OpenCLIP/CLIP) |
| Distance | Cosine |
| Storage | `index_data/vector_db/` |

**Payload fields**:
- `frame_path`, `annotated_path`, `thumb_path`, `annotated_thumb_path` — image paths
- `source_file`, `source_type` — video filename or stream URL
- `frame_index` — position in video
- `timestamp` — ISO 8601 indexing time
- `detected_objects` — list of detection dicts (class, confidence, bbox, crop_path)
- `caption` — auto-generated scene description
- `tags` — extracted key terms from caption
- `ocr_texts` — aggregated OCR from all crops
- `telemetry` — GPS/attitude/gimbal data (if provided)
- `frame_footprint` — ground coverage polygon [[lat,lon], ...]
- `drone_lat`, `drone_lon`, `drone_model` — top-level geo fields
- `frame_hash` — SHA-256 for deduplication

#### `yoloe_objects` — Object Crop Embeddings

| Property | Value |
|----------|-------|
| Vector Size | 2048 (Qwen3-VL) or 768 (DINOv2) |
| Distance | Cosine |
| Storage | `index_data/vector_db/` |

**Payload fields**:
- `crop_path`, `crop_thumb_path` — crop image paths
- `frame_id` — parent frame UUID
- `frame_path`, `annotated_path` — parent frame images
- `class_label` — YOLOE detected class
- `confidence` — detection confidence
- `bbox` — `[x1, y1, x2, y2]`
- `source_file`, `source_type`, `frame_index`, `timestamp`
- `ocr` — text detected in this crop
- `license_plates` — plate text detected (vehicle crops)
- `object_lat`, `object_lon` — computed GPS coords (if telemetry available)
- `drone_model` — drone camera model
- `track_id` — ByteTrack tracking ID

### 9.2 Auto-Recovery

On startup, the system checks if the Qdrant collection vector dimension matches the configured embedding model dimension. If there's a mismatch (e.g., switching from 512-dim CLIP to 2048-dim Qwen3-VL), the collection is automatically recreated.

### 9.3 Benchmark Collections

The benchmark extension uses a **separate Qdrant database** in `benchmark_data/vector_db/` with per-model collections (e.g., `benchmark_dinov2_base`, `benchmark_clip_base`).

---

## 10. GPU & Threading Architecture

### 10.1 GPU Lock

All GPU operations are serialized through a single `_gpu_lock` (threading.Lock):

```python
_gpu_lock = threading.Lock()

# Used by:
# - YOLOE detection (all modes)
# - Qwen3-VL embedding (frames, crops, text)
# - DINOv2 embedding (crops)
# - Qwen2-VL captioning
# - PaddleOCR
# - License plate detection
# - OpenCLIP embedding
```

This prevents GPU memory conflicts and CUDA errors when multiple threads attempt concurrent GPU operations.

### 10.2 Threading Model

| Thread | Purpose | GPU Access |
|--------|---------|------------|
| **Main (Flask)** | HTTP request handling | Via `_gpu_lock` |
| **Caption Worker** | Background captioning | Via `_gpu_lock`, rate-limited |
| **Live Reader** | Stream frame capture | None (CPU only) |
| **Live Detector** | Detection + annotation | Via `_gpu_lock`, time-throttled |
| **Live Indexers** | Background frame indexing | Via `_gpu_lock`, semaphore (max 2) |
| **Video Index Worker** | Background video processing | Via `_gpu_lock` |
| **Visual Search Worker** | Re-identification scan | Via `_gpu_lock` |

### 10.3 Model Lifecycle

- **Lazy loading**: All models loaded on first use via `get_*()` functions
- **Caching**: Models stay in VRAM once loaded (except benchmark)
- **YOLOE mode switching**: Prompt-free and text/visual models cannot coexist — loading one unloads the other
- **Benchmark isolation**: Models loaded/unloaded per operation to fit in 12GB VRAM

---

## 11. Data Flow Diagrams

### 11.1 Frame Indexing Flow

```
Upload frame
    │
    ▼
SHA-256 hash check ──(duplicate?)──▶ Return duplicate response
    │ (new)
    ▼
YOLOE prompt-free detection
    │
    ▼
┌────────────────────────────────────┐
│ For each detection:                │
│   Extract crop → save to crops/   │
│   Generate thumbnail              │
│   OCR (if enabled)                │
│   License plate (if vehicle)      │
│   Embed crop (Qwen3-VL/DINOv2)   │
│   → Upsert to yoloe_objects      │
└────────────────────────────────────┘
    │
    ▼
Embed full frame (Qwen3-VL)
    │
    ▼
Upsert to yoloe_frames
    │
    ▼
Queue caption request ──▶ Caption worker (async)
    │                         │
    ▼                         ▼
Return response          Update manifest + Qdrant payload
```

### 11.2 Search Flow

```
Query (text / image / both)
    │
    ▼
_encode_query_vector()
    │
    ├─ Text? ──▶ encode_text_embedding_qwen3vl(text) ──▶ 2048-dim vector
    ├─ Image? ──▶ encode_frame_embedding_qwen3vl(img) ──▶ 2048-dim vector
    └─ Both? ──▶ Average both vectors ──▶ 2048-dim vector
    │
    ▼
Qdrant query_points(collection, vector, limit, filter)
    │
    ▼
_format_frame_result(point) for each result
    │
    ├─ Frame paths + thumbnails
    ├─ Detected objects list
    ├─ Caption + tags
    ├─ Geo-coordinates + map markers
    └─ OCR texts + license plates
    │
    ▼
JSON response → Dashboard display + Leaflet map
```

### 11.3 Visual Search Flow

```
Reference image + Video/Stream
    │
    ▼
_embed_reference_image(ref_img)  ──▶ DINOv2 768-dim L2-normalized
    │
    ▼
_visual_search_worker()
    │
    ▼ (for each frame at configured FPS)
┌────────────────────────────────────────────┐
│ Read frame from video/stream               │
│    │                                       │
│    ▼                                       │
│ YOLOE detect all objects                   │
│    │                                       │
│    ▼                                       │
│ For each crop:                             │
│   DINOv2 embed → 768-dim vector           │
│   cosine_sim = dot(ref_vec, crop_vec)      │
│   if sim >= threshold:                     │
│     GREEN box + score label                │
│     Save match crop to disk                │
│   else:                                    │
│     thin RED box                           │
│    │                                       │
│    ▼                                       │
│ Update MJPEG feed with annotated frame     │
└────────────────────────────────────────────┘
```

### 11.4 Live Stream Flow

```
Stream URL + config
    │
    ▼
┌─────────────────┐        ┌───────────────────────┐
│  Reader Thread  │ latest  │    Detector Thread    │
│  (CPU only)     │──frame─▶│    (GPU)              │
│                 │ buffer  │                       │
│  cv2.read()     │         │  YOLOE detect         │
│  Update feed    │         │  Annotate frame       │
│  (raw frames)   │         │  Rules engine eval    │
│                 │         │  Spawn index thread   │
│                 │         │  Update MJPEG feed    │
└─────────────────┘         └───────────────────────┘
                                     │
                            ┌────────┴────────┐
                            ▼                 ▼
                    Index thread         Events stored
                    (async, max 2)       live_events.json
```

---

## 12. Troubleshooting

### 12.1 Common Issues

#### Port Already in Use
```bash
# Find process
fuser 5000/tcp

# Kill process
fuser -k 5000/tcp

# Or check specific PID
ps aux | grep web_app
kill <PID>
```

#### CUDA Out of Memory
- Default GPU budget: ~8.5GB / 12GB
- Disable unused models in `config.yaml` (captioner, OCR, reranker)
- Use smaller model variants
- Clear cache: `torch.cuda.empty_cache()`

#### Qdrant Collection Dimension Mismatch
The system auto-detects dimension mismatches on startup and recreates collections. If this occurs unexpectedly, check `config.yaml` embedding settings.

#### Visual Search Returns 400
- Ensure live stream is not running (conflict guard)
- Check that reference image and video file are valid
- Verify file sizes are within `max_upload_mb` limit

#### Live Stream Feed Not Loading
- Ensure Flask runs with `threaded=True` (default)
- Check stream URL is accessible from server
- Verify no other GPU-heavy operation is blocking `_gpu_lock`

#### Caption Worker Not Generating Captions
- Check `models.captioner.enabled: true` in config
- Verify sufficient GPU memory for Qwen2-VL-2B (~4GB)
- Monitor logs for rate limiting messages

### 12.2 Performance Tips

1. **First inference is slow**: Model loading happens on first call; subsequent calls use cached models
2. **Video indexing**: Lower FPS setting reduces GPU load (default 1 fps)
3. **Live stream**: Use time-based detection interval to prevent frame accumulation
4. **Visual search**: DINOv2 is fast (~50ms per crop) vs Qwen3-VL (~200ms per crop)
5. **Batch operations**: Video indexing uses batch processing for crops when possible
6. **Thumbnail optimization**: UI loads thumbnails first, full-resolution on click

### 12.3 Logs

Server output goes to stdout/stderr. Set `app.log_level: DEBUG` in `config.yaml` for verbose logging.

---

**Document Version:** 2.0
**Last Updated:** February 2026
**Platform:** Python 3.10 / PyTorch / Flask / NVIDIA RTX A2000 12GB
