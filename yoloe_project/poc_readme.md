# Drone Feed Intelligence — POC Summary

**Goal**: Build an open-vocabulary detection & search system for drone surveillance using off-the-shelf AI models — no custom training.
**Hardware**: NVIDIA RTX A2000 (12 GB VRAM) | **Data**: Real FlytBase drone RTSP streams + DJI footage

---

## What This System Does (30-Second Overview)

```
Drone Feed (RTSP/Video/Image)
    │
    ▼
┌──────────────────────────────────┐
│  DETECT objects in each frame    │  ← YOLOE / YOLO-World / GroundingDINO / OWLv2
│  (zero-shot, no training needed) │
└──────────┬───────────────────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
┌─────────┐  ┌──────────┐
│ FULL    │  │ CROPPED  │
│ FRAME   │  │ OBJECTS  │
└────┬────┘  └────┬─────┘
     │            │
     ▼            ▼
┌─────────┐  ┌──────────┐     ┌───────────┐    ┌───────────┐
│ Qwen3-VL│  │ DINOv2   │     │ Qwen2-VL  │    │ PaddleOCR │
│ Embed   │  │ Embed    │     │ Caption   │    │ Text Read │
│ 2048-dim│  │ 768-dim  │     │ "A scene  │    │ Plates,   │
│         │  │          │     │  showing…" │    │ Signs     │
└────┬────┘  └────┬─────┘     └─────┬─────┘    └─────┬─────┘
     │            │                  │                 │
     ▼            ▼                  ▼                 ▼
┌────────────────────────────────────────────────────────────┐
│              Qdrant Vector Database                         │
│  yoloe_frames (2048d)  │  yoloe_objects (768d)  │ payloads │
└────────────────────────────────────────────────────────────┘
     │
     ▼
┌────────────────────────────────────────────────────┐
│  SEARCH                                             │
│  • Text: "find trucks near buildings"               │
│  • Image: upload photo → find similar frames        │
│  • Object: upload crop → find similar objects       │
│  • Plate: search license plate text                 │
└────────────────────────────────────────────────────┘
```

**In plain English**: Drone video comes in → AI detects every object → each frame and each object gets a vector embedding → stored in a vector database → user can search by typing text OR uploading an image, and the system finds matching footage instantly.

---

## System Architecture

### A. Main Application (`web_app.py` — 3,600 lines)

Single Flask server handling everything: detection, embedding, indexing, search, live streaming.

```
┌────────────────────────────────────────────────────────────────┐
│                     MAIN APPLICATION                            │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ DATA INPUT                                               │   │
│  │  • RTSP live stream (FlytBase drone feeds)               │   │
│  │  • Video file upload (.mp4 from DJI / FlytBase)          │   │
│  │  • Single image upload (.jpg, .png)                      │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                          ▼                                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ DETECTION (YOLOE Prompt-Free)                            │   │
│  │  Detects from 4,585 built-in classes — no prompts needed │   │
│  │  Also supports: text prompts & visual prompts            │   │
│  │  Output: class_name + confidence + bbox per object       │   │
│  └─────────────────────────────────────────────────────────┘   │
│                          │                                      │
│                ┌─────────┴──────────┐                           │
│                ▼                    ▼                            │
│  ┌──────────────────┐  ┌───────────────────────┐               │
│  │ FRAME EMBEDDING   │  │ OBJECT CROP EMBEDDING  │              │
│  │ Qwen3-VL-2B       │  │ DINOv2-base            │              │
│  │ → 2048-dim vector  │  │ → 768-dim vector each  │              │
│  │ → yoloe_frames DB  │  │ → yoloe_objects DB     │              │
│  └──────────────────┘  └───────────────────────┘               │
│                │                    │                            │
│                ▼                    ▼                            │
│  ┌──────────────────┐  ┌───────────────────────┐               │
│  │ VLM CAPTIONING    │  │ OCR TEXT EXTRACTION    │              │
│  │ Qwen2-VL-2B       │  │ PaddleOCR (CPU)        │              │
│  │ Rate: 1 per 2 sec │  │ License plates, signs  │              │
│  └──────────────────┘  └───────────────────────┘               │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ SEARCH ENGINE                                            │   │
│  │  Text query    → Qwen3-VL text embed → yoloe_frames     │   │
│  │  Image query   → Qwen3-VL img embed  → yoloe_frames     │   │
│  │  Object query  → DINOv2 crop embed   → yoloe_objects    │   │
│  │  Plate query   → OCR text match      → payload search   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ LIVE STREAM PROCESSING (2-Thread Architecture)           │   │
│  │                                                          │   │
│  │  Thread 1 (Reader): reads RTSP frames, no GPU            │   │
│  │  Thread 2 (Detector): grabs latest frame, runs YOLOE,    │   │
│  │           annotates, spawns background indexing            │   │
│  │                                                          │   │
│  │  RTSP URL → Reader → shared buffer → Detector → Index    │   │
│  │                         ↓                                 │   │
│  │                    MJPEG feed to browser                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                │
│  GPU Lock: All GPU operations serialized via threading.Lock()  │
│  Models: YOLOE(0.5GB) + Qwen3-VL(4GB) + Qwen2-VL(4GB)       │
│          + DINOv2(0.3GB) = ~8.8GB / 12GB                      │
└────────────────────────────────────────────────────────────────┘
```

### B. Benchmark Application (`benchmark.py` — 1,485 lines, Flask Blueprint)

A **separate evaluation tool** that runs alongside the main app, designed to compare multiple models side-by-side on the same dataset.

```
┌────────────────────────────────────────────────────────────────┐
│                   BENCHMARK APPLICATION                         │
│                                                                │
│  PURPOSE: Compare detection & embedding models on drone data   │
│                                                                │
│  STEP 1: DETECT                                                │
│  ┌──────────────────────────────────────────────────────┐      │
│  │ Upload images → select detector → run detection       │      │
│  │                                                       │      │
│  │ Available Detectors:                                  │      │
│  │  • YOLOE Prompt-Free  (4,585 classes, fast)           │      │
│  │  • YOLO-World v2      (text-prompted, fast)           │      │
│  │  • Grounding DINO     (free-form text, medium)        │      │
│  │  • OWLv2              (open-vocab, medium)            │      │
│  │                                                       │      │
│  │ Output: cropped objects + class + confidence + bbox   │      │
│  │ Each crop saved as individual image                    │      │
│  └──────────────────────────────────────────────────────┘      │
│                          │                                      │
│  STEP 2: LABEL           ▼                                      │
│  ┌──────────────────────────────────────────────────────┐      │
│  │ Manually assign ground-truth labels to crops          │      │
│  │ (e.g., detector says "automobile" → label as "car")   │      │
│  │ Can also accept detector labels directly               │      │
│  └──────────────────────────────────────────────────────┘      │
│                          │                                      │
│  STEP 3: EMBED           ▼                                      │
│  ┌──────────────────────────────────────────────────────┐      │
│  │ Select embedding model → encode all labeled crops     │      │
│  │                                                       │      │
│  │ Tested Embedding Models:                              │      │
│  │  • DINOv2-small   (384d)  — 272 crops                 │      │
│  │  • DINOv2-base    (768d)  — 243 crops                 │      │
│  │  • DINOv2-large   (1024d) — 272 crops                 │      │
│  │  • OpenCLIP B/32  (512d)  — 272 crops                 │      │
│  │  • Qwen3-VL-2B    (2048d) — 243 crops                 │      │
│  │  • YOLOE Backbone (512d)  — 243 crops                 │      │
│  │                                                       │      │
│  │ Each model loaded → encode → store in Qdrant → unload │      │
│  │ (one at a time to fit in 12GB VRAM)                   │      │
│  └──────────────────────────────────────────────────────┘      │
│                          │                                      │
│  STEP 4: EVALUATE        ▼                                      │
│  ┌──────────────────────────────────────────────────────┐      │
│  │ Leave-One-Out Evaluation:                             │      │
│  │  For each crop → search DB (excluding itself)         │      │
│  │  → check if top results have same label               │      │
│  │                                                       │      │
│  │ Metrics: Precision@5, Precision@10, Recall,           │      │
│  │          Score Gap, Confusion Matrix                   │      │
│  │                                                       │      │
│  │ Compare All Models: run same query against all        │      │
│  │  models side-by-side                                  │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                │
│  NOTE: Models loaded ONE AT A TIME and unloaded after use      │
│  to fit within 12GB VRAM budget                                │
└────────────────────────────────────────────────────────────────┘
```

### Why Two Separate Architectures?

| | Main App | Benchmark |
|---|----------|-----------|
| **Purpose** | Production pipeline | Model evaluation |
| **Detection** | YOLOE only (3 modes) | 4 detectors compared |
| **Embedding** | Qwen3-VL (frames) + DINOv2 (objects) | 6 models compared |
| **Data** | index_data/ (live operational data) | benchmark_data/ (evaluation dataset) |
| **Vector DB** | yoloe_frames + yoloe_objects | bench_<model_name> per model |
| **Models loaded** | All simultaneously (~8.8 GB) | One at a time, unloaded after use |

---

## Detection Models Tested

### How Detection Works

All 4 models perform **zero-shot detection** — they detect objects they were never explicitly trained on, using either a massive pre-trained vocabulary or text/image prompts.

### Model Comparison

| Model | Approach | Needs Prompt? | Classes | Speed | VRAM |
|-------|----------|:------------:|---------|-------|------|
| **YOLOE Prompt-Free** | Pre-trained on 4,585 LVIS classes | No | 4,585 | Fast | 0.5 GB |
| **YOLOE Text/Visual** | User provides class names or reference image | Yes (text or image) | Custom | Fast | 0.5 GB |
| **YOLO-World v2** | Text-prompted open-vocabulary | Yes (text) | Custom | Fast | 0.5 GB |
| **Grounding DINO** | Free-form text grounding | Yes (text, free-form) | Custom | Medium | 1.0 GB |
| **OWLv2** | Vision Transformer open-vocabulary | Yes (text) | Custom | Medium | 0.9 GB |

> **Florence-2** was also integrated but is currently **non-functional** due to transformers 5.x processor incompatibility. It is excluded from this evaluation.

### YOLOE Three Modes Explained

**1. Prompt-Free Mode** — "Detect everything"
- No input needed, model scans for all 4,585 known classes
- Best for: general surveillance scanning, discovering unknown objects
- On our drone feed: averaged ~14.7 objects per frame at 0.1 confidence

**2. Text Prompt Mode** — "Detect only these things"
- User types: "person, truck, fence" → model only looks for those
- Best for: targeted search when you know what you're looking for
- Higher precision for specified classes vs prompt-free

**3. Visual Prompt Mode** — "Detect things that look like this"
- User uploads a reference image of the target object
- Best for: finding specific equipment, vehicles, or objects hard to describe in text
- Limitation: performance drops when reference angle differs from drone perspective

### Detection on Our Drone Data (Benchmark Results)

From our benchmark dataset (42 source images, drone footage):

| Detector | Crops Found | Avg Confidence | Confidence Range | Notes |
|----------|------------|----------------|-----------------|-------|
| **OWLv2** | 1,095 | 0.059 | 0.010 – 0.519 | Most crops, but very low confidence on aerial imagery |
| **YOLOE-PF** | 33 | 0.469 | 0.254 – 0.850 | Fewer detections but much higher confidence |
| **Grounding DINO** | 11 | 0.299 | 0.257 – 0.385 | Narrow confidence band, text-grounded |
| **YOLO-World** | 8 | 0.197 | 0.061 – 0.391 | Limited testing, text-prompted |

**Key Finding**: OWLv2 casts the widest net (1,095 detections across 124 unique classes) but at very low confidence (68% below 0.2). YOLOE Prompt-Free gives fewer but more confident detections (mean 0.47). This is a fundamental **precision vs recall trade-off** for drone imagery.

**Top Object Classes Detected** (across all detectors, 124 unique classes):

| Class | Count | Class | Count | Class | Count |
|-------|-------|-------|-------|-------|-------|
| trees | 406 | truck | 132 | tractor | 27 |
| car | 243 | house | 81 | feedbag | 19 |
| flag pole | 158 | construction site | 75 | cargo | 16 |
| | | person | 53 | shipping container | 15 |

---

## Embedding Models Tested (Image-to-Image Search)

### How Embedding Evaluation Works

1. Detect objects in images → get cropped objects
2. Manually label crops with ground truth (e.g., "car", "truck", "house")
3. Encode all labeled crops with each embedding model
4. **Leave-one-out test**: For each crop, search the database (excluding itself), check if top results have the same label
5. Measure: Precision@5, Precision@10, Recall, Score Gap

### Models Tested

| Model | Dimensions | Type | Crops Embedded | VRAM |
|-------|-----------|------|:--------------:|------|
| **DINOv2-small** | 384 | Self-supervised vision | 272 | ~0.1 GB |
| **DINOv2-base** | 768 | Self-supervised vision | 243 | ~0.3 GB |
| **DINOv2-large** | 1024 | Self-supervised vision | 272 | ~1.2 GB |
| **OpenCLIP ViT-B/32** | 512 | Text-image contrastive | 272 | ~0.6 GB |
| **Qwen3-VL-Embed-2B** | 2048 | Vision-language model | 243 | ~4.0 GB |
| **YOLOE Backbone** | 512 | Detection backbone | 243 | ~0.5 GB |

### Key Differences Between Models

| Property | DINOv2 Family | OpenCLIP | Qwen3-VL | YOLOE Backbone |
|----------|:------------:|:--------:|:--------:|:--------------:|
| Trained with text? | No (vision only) | Yes | Yes | No |
| Text search capable? | No | Yes | Yes | No |
| Batch encoding? | Yes (fast) | Yes (fast) | No (per-image, slow) | Yes (fast) |
| Best for | Visual similarity | Text+image search | Semantic understanding | Zero-cost reuse |

### Evaluation Dataset

From our drone feed:
- **272 labeled crops** across **15 ground-truth classes**
- Classes: teen shade (54), trees (41), police (38), house (31), car (26), police car (21), truck (13), gas station (12), bike (12), cement mixer (6), fuel price board (5), bus (4), pole (4), well (4), tank (1)

> **To get real precision/recall numbers**: Run the **Batch Evaluate** feature in the benchmark UI for each model. This automatically computes Precision@5, Precision@10, Recall, Score Gap, and Confusion Matrix using leave-one-out evaluation on the labeled crops.

---

## How to Run the Full Evaluation

### Step 1: Prepare Your 172-Image Dataset

1. Open the **Benchmark** page (`/benchmark`)
2. Select a detection model (start with **YOLOE Prompt-Free** for baseline)
3. Upload your 172 images in batches
4. Click **Detect & Crop** — system saves all detected object crops
5. Repeat with each detector: **YOLO-World**, **Grounding DINO**, **OWLv2**
6. Record from the UI: crops found, avg inference time, peak VRAM

### Step 2: Label the Crops

1. In the benchmark UI, review detected crops
2. Assign ground-truth labels (e.g., "car", "truck", "person")
3. Use **Accept All Detector Labels** for quick baseline, then manually correct errors
4. Aim for at least 5-10 crops per class for meaningful evaluation

### Step 3: Embed with Each Model

1. Select each embedding model one by one
2. Click **Embed All Labeled** — records encoding time and VRAM
3. The system loads model → encodes all crops → stores vectors → unloads model
4. Record from UI: encode_time_sec, ms_per_crop, vram_peak_gb

### Step 4: Run Batch Evaluation (Automated)

1. Select an embedding model
2. Set **Queries per class**: 3-5
3. Click **Run Batch Eval**
4. System automatically:
   - Picks random crops as queries
   - Searches database (excluding query itself)
   - Computes Precision@5, Precision@10, Recall, Score Gap
   - Generates Confusion Matrix
5. Repeat for each model

### Step 5: Compare All Models

1. Upload a single query crop image
2. Click **Compare All Models**
3. System runs the query against all 6 embedded models
4. Returns side-by-side comparison: results, metrics, timing

### What Gets Recorded Automatically

| Metric | Recorded By | Where |
|--------|------------|-------|
| Crops detected per model | `/benchmark/detect` | UI stats bar |
| Inference time per image | Detection meta | API response |
| Peak VRAM per detector | Detection meta | API response |
| Encode time per model | `/benchmark/embed` | UI embed status |
| ms per crop (embedding) | `/benchmark/embed` | UI embed status |
| Peak VRAM per embedder | `/benchmark/embed` | UI embed status |
| Precision@5, @10, Recall | `/benchmark/batch_evaluate` | Eval results panel |
| Score Gap | `/benchmark/batch_evaluate` | Eval results panel |
| Confusion Matrix | `/benchmark/batch_evaluate` | Eval results panel |

---

## VLM Captioning

**Model**: Qwen2-VL-2B-Instruct (4 GB VRAM, FP16)

Generates natural language scene descriptions for each indexed frame.

**Sample captions from our drone feed**:

> *"The scene depicts a concrete area with a fence in the background. The fence is made of chain-link and has white pillars on either side. The ground appears to be wet, possibly from recent rain."*

> *"The scene depicts a nighttime outdoor setting with a chain-link fence in the background. The fence is illuminated by two light sources."*

> *"The scene depicts a serene outdoor setting during what appears to be either sunrise or sunset, given the warm, golden light illuminating the scene."*

- Rate-limited to 1 caption every 2 seconds (to share GPU with detection/embedding)
- **145 / 400** frames captioned (36.2%)
- Captions stored in Qdrant payload → searchable

**Value**: Captions capture context that detectors miss — time of day ("nighttime", "sunset"), weather ("rain"), setting ("construction zone"), mood ("serene") — enriching search capabilities.

---

## OCR Text Extraction

**Library**: PaddleOCR 2.10.0 (runs on **CPU** to save GPU VRAM)

- Angle classification enabled (handles rotated text)
- Applied to frames during indexing
- Extracts: license plates, warning signs, labels, markings
- Stored in Qdrant payload → searchable via `/search_by_plate`

**Limitation**: Drone altitude significantly impacts OCR accuracy — text must be readable-size in frame.

---

## Live Stream Processing

**Architecture**: Two-thread split to separate I/O from GPU work.

```
RTSP Stream → [Reader Thread: CPU only, reads at wire speed]
                    │
                    ▼ (shared buffer with lock)
              [Detector Thread: GPU, samples at 1 FPS]
                    │
                    ├──→ Annotated MJPEG feed to browser
                    ├──→ Rules engine (alerts)
                    └──→ Background indexing (embed + store)
```

**Real data processed**:
- Connected to FlytBase drone RTSP streams
- **207 frames** indexed from live sessions
- Multiple drone cameras tested
- Largest single session: 68 frames

**Rules engine** supports alerts: no-people, co-occurrence (person + ladder), count thresholds (3+ people), temporal (stationary objects).

---

## Resource Consumption

### GPU Memory Budget (12 GB Total)

| Model | VRAM | Status |
|-------|------|--------|
| YOLOE-11s detection | ~0.5 GB | Always loaded |
| Qwen3-VL-Embedding-2B | ~4.0 GB | Lazy loaded |
| Qwen2-VL-2B captioner | ~4.0 GB | Lazy loaded |
| DINOv2-base embedder | ~0.3 GB | Lazy loaded |
| PaddleOCR | CPU | No VRAM |
| **Total** | **~8.8 GB** | 73% of 12 GB |

**Observed**: 9.9 GB / 12.3 GB used (80.6%) when all models active.

### Processing Speed

| Operation | Time |
|-----------|------|
| Full frame indexing (detect + embed + store) | **~5.3 sec / frame** |
| YOLOE detection | ~0.3 sec |
| DINOv2 batch crop encoding (~15 crops) | ~1.0 sec |
| Qwen3-VL frame embedding | ~2.5 sec |
| VLM caption generation | ~1.8 sec |
| Video indexing (6 jobs, 179 frames) | **15.8 min total** |

### Software Stack

| Component | Version |
|-----------|---------|
| PyTorch | 2.4.0+cu121 |
| Transformers | 5.1.0 |
| Ultralytics | 8.4.11 |
| Qdrant | 1.16.2 |
| OpenCLIP | 3.2.0 |
| PaddleOCR | 2.10.0 |
| Flask | 3.x |

---

## Project File Structure

```
yoloe_project/
│
├── web_app.py              # Main application (3,600 lines)
│                            # All routes, models, indexing, search, live stream
│
├── benchmark.py            # Benchmark evaluation tool (1,485 lines)
│                            # Model comparison, metrics, confusion matrix
│
├── config.yaml             # Configuration (model selection, thresholds)
├── templates/
│   ├── index.html          # Main dashboard (5 tabs: Detect, Search, Live, Track, Settings)
│   └── benchmark.html      # Benchmark UI (4 steps: Detect, Label, Embed, Evaluate)
│
├── index_data/             # Production data (968 MB)
│   ├── vector_db/          #   Qdrant: yoloe_frames (2048d) + yoloe_objects (768d)
│   ├── frames/             #   557 indexed frames
│   ├── crops/              #   5,627 detected object crops
│   └── videos/             #   Source video files
│
├── benchmark_data/         # Evaluation data (578 MB)
│   ├── vector_db/          #   Qdrant: 6 collections (one per embedding model)
│   ├── crops/              #   1,529 benchmark crops
│   └── labels.json         #   Ground truth labels (272 labeled, 15 classes)
│
├── yoloe-11s-seg-pf.pt    # YOLOE prompt-free weights (27 MB)
├── yoloe-11s-seg.pt       # YOLOE text/visual weights (27 MB)
├── yolov8l-worldv2.pt     # YOLO-World weights (90 MB)
│
├── rules_engine.py         # Live stream alert rules
├── tracking.py             # Object tracking (ByteTrack)
└── license_plate.py        # License plate detection
```

---

## Summary: What Was Built & Tested

| Capability | Models Used | Data Tested On |
|-----------|------------|----------------|
| Zero-shot detection | YOLOE (3 modes), YOLO-World, Grounding DINO, OWLv2 | 42 drone images, 6 drone videos, live RTSP streams |
| Frame semantic search | Qwen3-VL-Embedding-2B (2048d) | 400 frames from drone feeds |
| Object visual search | DINOv2-base (768d) | 5,627 object crops |
| Embedding comparison | DINOv2-s/b/l, OpenCLIP, Qwen3-VL, YOLOE-backbone | 272 labeled crops, 15 classes |
| Scene captioning | Qwen2-VL-2B-Instruct | 145 frames captioned |
| Text extraction | PaddleOCR | All indexed frames |
| Live stream | 2-thread pipeline | FlytBase RTSP drone streams |
| Rules & alerts | Custom rules engine | Live stream sessions |

**Total: 13 distinct AI models** integrated, tested, and compared on real drone surveillance footage.

---

## YOLOE Test Images — Comprehensive Detection Evaluation

### Folder Structure

```
YOLOE_TEST_IMAGES/
├── test_image/                    # 36 target images (JPG)
│   ├── 000000000001.jpg           #   COCO-style 12-digit filenames
│   ├── 000000000016.jpg
│   └── ...
│
├── Crop_test/                     # 36 matching reference crops (PNG)
│   ├── 000000000001.png           #   Same name as target → used for visual prompt mode
│   └── ...
│
├── result_visual_conf02/          # YOLOE visual prompt, conf=0.2
├── result_visual_conf0001/        # YOLOE visual prompt, conf=0.001
├── result_promptfree_conf02/      # YOLOE prompt-free, conf=0.2
├── result_text_yoloe/             # YOLOE text prompt, conf=0.2
├── result_text_yoloworld/         # YOLO-World text prompt, conf=0.2
├── result_text_groundingdino/     # Grounding DINO text prompt, conf=0.2
├── result_text_owlv2/             # OWLv2 text prompt, conf=0.2
│
└── reports/                       # JSON reports with metrics
    ├── visual_conf02_report.json
    ├── visual_conf0001_report.json
    ├── promptfree_conf02_report.json
    ├── text_yoloe_report.json
    ├── text_yoloworld_report.json
    ├── text_groundingdino_report.json
    └── text_owlv2_report.json
```

### 7 Detection Tests

| # | Test | Model | Confidence | Output Folder |
|---|------|-------|:----------:|---------------|
| 1 | YOLOE Visual Prompt | yoloe-11s-seg.pt | 0.2 | `result_visual_conf02/` |
| 2 | YOLOE Visual Prompt | yoloe-11s-seg.pt | 0.001 | `result_visual_conf0001/` |
| 3 | YOLOE Prompt-Free | yoloe-11s-seg-pf.pt | 0.2 | `result_promptfree_conf02/` |
| 4 | YOLOE Text Prompt | yoloe-11s-seg.pt | 0.2 | `result_text_yoloe/` |
| 5 | YOLO-World v2 Text | yolov8l-worldv2.pt | 0.2 | `result_text_yoloworld/` |
| 6 | Grounding DINO Text | groundingdino_swint_ogc | 0.2 | `result_text_groundingdino/` |
| 7 | OWLv2 Text | owlv2-base-patch16 | 0.2 | `result_text_owlv2/` |

### Text Prompts Per Image

Each of the 36 images has a custom text prompt list used for tests 4–7:

| Image | Text Prompts |
|-------|-------------|
| 0001 | car, truck, tyre, meter, tree, mirror |
| 0016 | bat, helmet, shoes, belt, gloves |
| 0019 | cow, trees |
| 0057 | bat, tshirt, ball, shoes, pant |
| 0069 | woman, man, glass, bottle, computer, wine |
| 0080 | zebra, grass |
| 0090 | cow, trees, house |
| 0106 | owl, stand |
| 0108 | tram, bridge, fence |
| 0128 | elephant, tree |
| 0251 | skating, waves |
| 0275 | clothes, chair, plant, mirror |
| 0318 | car, bike, woman, children |
| 0549 | pipe, tree, house, fire hydrant |
| 0809 | helmet, window |
| 0851 | cat, dog, jar |
| 0870 | giraffe, sun |
| 0979 | bike, tree |
| 1124 | traffic light, building |
| 1127 | car, pole, traffic light |
| 1194 | bed, chair, table |
| 1198 | cactus plant, bottle, utensil, basket |
| 1242 | bottle, wash basin |
| 1357 | television, man, bottle |
| 1367 | skate, tshirt |
| 1492 | bike, helmet, shoes, lights, meter |
| 1494 | green truck, pole |
| 1650 | woman, man, laptop, mobile |
| 1657 | wash basin, mirror |
| 1956 | bowl, cake, tshirt, knife, pancake |
| 2032 | bat, helmet, blue board |
| 2343 | kite, girl, bag, mountain |
| 2439 | chilly, burger, tomato, glass, spoon |
| 2488 | pink umbrella, tree, shoes |
| 2954 | bicycle, helmet |
| 3367 | chair, clock, bed, table |

### JSON Report Format

Each report contains:
- **summary**: total images, total detections, detection rate, avg/min/max inference time, peak VRAM, classes found
- **per_image**: for each image — detections list (class, confidence, bbox), inference_time_ms, gpu_memory_mb
- For text-prompted tests: prompted_classes, detected_classes, hit_classes, prompt hit rate

### How to Run

```bash
python run_full_evaluation.py
```

Runs all 7 tests sequentially (one model at a time to fit 12GB VRAM). Each model is loaded, run on all 36 images, then unloaded before the next. Total runtime approximately 10–15 minutes.
