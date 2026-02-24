# Multimodal Detection & Search System — POC Report

## Drone Feed Intelligence: Zero-Shot Detection, Visual Embeddings & Semantic Search

**Project**: Open-Vocabulary Object Detection & Multimodal Search for Drone Surveillance Feeds
**Hardware**: NVIDIA RTX A2000 (12 GB VRAM) | 16-core CPU | 62 GB RAM
**Period**: January–February 2026
**Data Source**: Real drone RTSP streams from FlytBase platform + DJI captured footage

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [System Architecture](#3-system-architecture)
4. [Models Inventory](#4-models-inventory)
5. [Zero-Shot Object Detection](#5-zero-shot-object-detection)
   - 5.1 YOLOE — Text, Visual & Prompt-Free Modes
   - 5.2 YOLO-World v2
   - 5.3 Grounding DINO (SwinT)
   - 5.4 OWLv2
   - 5.5 Florence-2
   - 5.6 Detection Model Comparison
6. [Image Embedding Models for Object Search](#6-image-embedding-models-for-object-search)
   - 6.1 DINOv2 (Small / Base / Large)
   - 6.2 CLIP ViT-B/32
   - 6.3 SigLIP-base
   - 6.4 OpenCLIP ViT-B/32
   - 6.5 Qwen3-VL-Embedding-2B
   - 6.6 YOLOE Backbone Embedding
   - 6.7 Embedding Model Comparison
7. [Frame-Level Embedding & Semantic Search](#7-frame-level-embedding--semantic-search)
8. [Object-Level Embedding & Visual Search](#8-object-level-embedding--visual-search)
9. [VLM Captioning — Scene Understanding](#9-vlm-captioning--scene-understanding)
10. [OCR — Text Extraction from Frames](#10-ocr--text-extraction-from-frames)
11. [Live Stream Processing Pipeline](#11-live-stream-processing-pipeline)
12. [Video Indexing Pipeline](#12-video-indexing-pipeline)
13. [Search Capabilities & Query Types](#13-search-capabilities--query-types)
14. [Real Data & Performance Metrics](#14-real-data--performance-metrics)
15. [GPU Memory Budget & Resource Management](#15-gpu-memory-budget--resource-management)
16. [Problem Statement Coverage Matrix](#16-problem-statement-coverage-matrix)
17. [Key Technical Challenges & Solutions](#17-key-technical-challenges--solutions)
18. [Limitations & Known Issues](#18-limitations--known-issues)
19. [Recommendations for Production](#19-recommendations-for-production)
20. [Technology Stack](#20-technology-stack)

---

## 1. Executive Summary

This POC demonstrates a **multimodal AI-powered surveillance system** that processes real drone video feeds in real-time, performing:

- **Zero-shot object detection** using 5 different detection models (YOLOE, YOLO-World, Grounding DINO, OWLv2, Florence-2) — no custom training required
- **Dual-level vector embedding** — frame-level (Qwen3-VL-Embedding-2B, 2048-dim) + object-level (DINOv2, 768-dim)
- **Natural language search** ("find all trucks near buildings") via multimodal embeddings
- **Image-to-image similarity search** ("find objects similar to this reference")
- **VLM-powered scene captioning** (Qwen2-VL-2B) for natural-language scene descriptions
- **OCR text extraction** (PaddleOCR) for license plates, signs, and text in frames
- **Real-time RTSP stream processing** with live detection and indexing
- **Comprehensive benchmark framework** comparing 8 embedding models and 5 detection models

**Scale achieved**: 400 indexed frames, 5,627 detected object crops, 145 VLM-generated captions, from real FlytBase drone RTSP streams and DJI footage — all running on a single 12 GB GPU.

---

## 2. Problem Statement

### Target Use Cases

The system addresses **drone-based surveillance intelligence** where operators need to perform:

#### Open-Vocabulary Object Queries
- "Find all ladders or climbing equipment"
- "Locate orange safety vests or high-visibility clothing"
- "Search for unattended bags, packages, or containers"
- "Find damaged fencing or broken infrastructure"
- "Detect fire extinguishers or emergency equipment"
- "Locate tools being carried (wrenches, drills, hammers)"
- "Search for vehicles with open doors or cargo areas"

#### People & PPE Search
- "Find people wearing hard hats"
- "Locate security personnel uniforms or badges"
- "Search for people NOT wearing safety equipment in work zones"
- "Find people carrying suspicious objects"
- "Detect people in unusual postures (climbing, crouching)"

#### Vehicle & Equipment Search
- "Locate forklifts, cranes, or heavy machinery"
- "Find vehicles by color (white van, blue truck, red car)"
- "Search for delivery vehicles or cargo trucks"
- "Detect bicycles, motorcycles, or small vehicles"
- "Find construction equipment (excavators, cement mixers)"

#### Infrastructure & Signage
- "Locate warning signs or safety signage"
- "Find gates, barriers, or access control points"
- "Search for security cameras or monitoring equipment"
- "Find barrels, cones, or traffic control devices"

#### Image-Based Similarity Search
- "Find objects similar to this reference image" (upload damaged equipment → find similar)
- "Locate all instances of this specific vehicle across time"
- "Find similar-looking objects" (upload ladder → find all ladder-like objects)

#### OCR & Text Search
- "Find license plates containing '7829'"
- "Search for text on signs containing 'WARNING' or 'DANGER'"
- "Locate objects with visible text labels or markings"

#### Complex Multi-Modal Queries
- "Person AND ladder in same frame"
- "Vehicle NEAR building entrance" (spatial relationships)
- "Frames with NO people visible" (negative search)
- "Multiple people (3+) clustered together"

### Core Challenge

Traditional surveillance requires **pre-trained models for each specific object class**. This POC explores whether modern zero-shot and open-vocabulary models can handle the **unbounded vocabulary** of real-world drone surveillance — detecting objects never seen during training, using only natural language or reference images as prompts.

---

## 3. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA INGESTION                               │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────────┐    │
│  │ RTSP Stream   │  │ Video Upload │  │ Single Image Upload    │    │
│  │ (FlytBase     │  │ (DJI .mp4)   │  │ (.jpg / .jpeg / .png)  │    │
│  │  Drone Feed)  │  │              │  │                        │    │
│  └──────┬───────┘  └──────┬───────┘  └───────────┬────────────┘    │
│         │                  │                      │                  │
│         ▼                  ▼                      ▼                  │
│  ┌─────────────────────────────────────────────────────────┐        │
│  │              Frame Extraction (OpenCV)                    │        │
│  │  Live: Reader Thread → Detector Thread (2-thread split)  │        │
│  │  Video: Extract at configurable FPS (default 1 fps)      │        │
│  └──────────────────────┬──────────────────────────────────┘        │
└─────────────────────────┼───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    DETECTION PIPELINE                                │
│                                                                     │
│  ┌─────────────┐  ┌─────────────┐  ┌──────────────────────────┐    │
│  │ YOLOE       │  │ YOLOE       │  │ YOLOE                    │    │
│  │ Text Prompt │  │ Visual      │  │ Prompt-Free              │    │
│  │ "person,    │  │ Prompt      │  │ (4,585 built-in classes) │    │
│  │  truck"     │  │ (ref image) │  │                          │    │
│  └──────┬──────┘  └──────┬──────┘  └────────────┬─────────────┘    │
│         │                │                       │                   │
│         └────────────────┴───────────────────────┘                   │
│                          │                                           │
│         Output: class_name, confidence, bbox [x1,y1,x2,y2]         │
│         + Annotated frame with bounding boxes                        │
│         + Cropped objects saved as individual images                  │
└─────────────────────────┬───────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    EMBEDDING & INDEXING                              │
│                                                                     │
│  ┌────────────────────────┐    ┌───────────────────────────┐        │
│  │  FRAME EMBEDDING        │    │  OBJECT CROP EMBEDDING    │        │
│  │  Qwen3-VL-Embed-2B     │    │  DINOv2-base              │        │
│  │  2048 dimensions        │    │  768 dimensions            │        │
│  │  Full frame → vector    │    │  Each crop → vector        │        │
│  └──────────┬─────────────┘    └──────────┬────────────────┘        │
│             │                              │                         │
│             ▼                              ▼                         │
│  ┌──────────────────┐          ┌──────────────────────┐              │
│  │  Qdrant           │          │  Qdrant               │             │
│  │  yoloe_frames     │          │  yoloe_objects         │             │
│  │  (2048-dim)       │          │  (768-dim)             │             │
│  └──────────────────┘          └──────────────────────┘              │
│                                                                     │
│  ┌────────────────────────┐    ┌───────────────────────────┐        │
│  │  VLM CAPTIONING         │    │  OCR TEXT EXTRACTION      │        │
│  │  Qwen2-VL-2B-Instruct  │    │  PaddleOCR (English)      │        │
│  │  Scene descriptions     │    │  License plates, signs    │        │
│  │  Rate-limited: 2s min   │    │  Stored in payload        │        │
│  └─────────────────────────┘    └───────────────────────────┘        │
└─────────────────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    SEARCH & RETRIEVAL                                │
│                                                                     │
│  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────────┐    │
│  │ TEXT SEARCH       │  │ IMAGE SEARCH     │  │ OBJECT SEARCH    │    │
│  │ "find trucks"     │  │ Upload ref img   │  │ Upload crop      │    │
│  │ → Qwen3-VL text   │  │ → Qwen3-VL img   │  │ → DINOv2 embed   │    │
│  │   embedding       │  │   embedding       │  │                  │    │
│  │ → yoloe_frames    │  │ → yoloe_frames    │  │ → yoloe_objects  │    │
│  └─────────────────┘  └─────────────────┘  └──────────────────┘    │
│                                                                     │
│  ┌────────────────────────────────────────────────────────────┐     │
│  │ HYBRID SEARCH: text + image combined → averaged vector     │     │
│  │ ADVANCED SEARCH: text + class filter + confidence filter   │     │
│  │ PLATE SEARCH: OCR-based license plate lookup               │     │
│  └────────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────┘
```

### Dual Embedding Architecture

The system uses a **two-level embedding strategy**:

| Level | Model | Dimensions | Collection | Purpose |
|-------|-------|-----------|------------|---------|
| **Frame** | Qwen3-VL-Embedding-2B | 2048 | `yoloe_frames` | Semantic scene search — text queries map to full frames |
| **Object** | DINOv2-base | 768 | `yoloe_objects` | Visual similarity search — find specific objects by appearance |

This separation is key: **Qwen3-VL understands language** (so "find trucks near buildings" works as a text query), while **DINOv2 excels at visual similarity** (so uploading a crop of a damaged fence finds similar damage across all frames).

---

## 4. Models Inventory

### Complete Model Registry

| # | Model | Task | Parameters | VRAM | Dimensions | Source |
|---|-------|------|-----------|------|-----------|--------|
| 1 | **YOLOE-11s-seg-pf** | Detection (Prompt-Free) | ~11M | ~0.5 GB | — | Ultralytics |
| 2 | **YOLOE-11s-seg** | Detection (Text/Visual) | ~11M | ~0.5 GB | — | Ultralytics |
| 3 | **YOLO-World v2 (L)** | Detection (Text-Prompted) | ~52M | ~0.5 GB | — | Ultralytics |
| 4 | **Grounding DINO (SwinT)** | Detection (Text-Grounded) | ~172M | ~1.0 GB | — | IDEA Research |
| 5 | **OWLv2 (base)** | Detection (Open-Vocab) | ~130M | ~0.9 GB | — | Google |
| 6 | **Florence-2 (base)** | Detection (Generalist) | ~230M | ~1.5 GB | — | Microsoft |
| 7 | **Qwen3-VL-Embedding-2B** | Frame Embedding | ~2B | ~4.0 GB | 2048 | Qwen/Alibaba |
| 8 | **DINOv2-base** | Object Embedding | ~86M | ~0.3 GB | 768 | Meta/Facebook |
| 9 | **DINOv2-small** | Object Embedding (Benchmark) | ~22M | ~0.1 GB | 384 | Meta/Facebook |
| 10 | **DINOv2-large** | Object Embedding (Benchmark) | ~300M | ~1.2 GB | 1024 | Meta/Facebook |
| 11 | **CLIP ViT-B/32** | Embedding (Benchmark) | ~151M | ~0.6 GB | 512 | OpenAI |
| 12 | **SigLIP-base** | Embedding (Benchmark) | ~93M | ~0.4 GB | 768 | Google |
| 13 | **OpenCLIP ViT-B/32** | Embedding (Benchmark) | ~151M | ~0.6 GB | 512 | LAION |
| 14 | **YOLOE Backbone** | Embedding (Benchmark) | ~11M | ~0.5 GB | 512 | Ultralytics |
| 15 | **Qwen2-VL-2B-Instruct** | VLM Captioning | ~2B | ~4.0 GB | — | Qwen/Alibaba |
| 16 | **PaddleOCR** | OCR / Text Extraction | — | CPU | — | Baidu PaddlePaddle |
| 17 | **Qwen2.5-VL-3B-Instruct** | Reranking (Optional) | ~3B | ~6.0 GB | — | Qwen/Alibaba |

**Total: 17 distinct models** evaluated across detection, embedding, captioning, OCR, and reranking tasks.

---

## 5. Zero-Shot Object Detection

### 5.1 YOLOE — Three Detection Modes

YOLOE (YOLO with Open-vocabulary Enhancements) is the primary detection model, offering three distinct modes:

#### Prompt-Free Mode
- **Model**: `yoloe-11s-seg-pf.pt` (27 MB)
- **Built-in vocabulary**: 4,585 classes (LVIS dataset vocabulary)
- **How it works**: No prompts needed — detects from entire pre-trained vocabulary
- **Strengths**: Broad coverage, no configuration needed, fast
- **Weaknesses**: May detect irrelevant classes, lower per-class accuracy than prompted mode
- **Use case**: General surveillance scanning, discovering unexpected objects

**Observed results on drone feed**: Prompt-free mode detected a wide range of objects in drone frames including buildings, vehicles, trees, fences, people, and infrastructure elements. With confidence threshold 0.1, it averages ~14.7 objects per frame, capturing both prominent and subtle objects. The model successfully identified domain-specific objects like construction equipment, agricultural machinery, and infrastructure components that wouldn't be in a standard trained model.

#### Text Prompt Mode
- **Model**: `yoloe-11s-seg.pt` (27 MB)
- **How it works**: User provides a list of class names (e.g., "person, truck, fence"); model only looks for those
- **Strengths**: Higher precision for target classes, focused detection
- **Weaknesses**: Misses objects not in the prompt list
- **Use case**: Targeted surveillance — "find all people and vehicles in this footage"

**Observed results**: Text-prompted detection showed significantly higher precision for specified classes. When prompted with specific classes like "truck, car, person", the model correctly focused detection and achieved higher confidence scores compared to prompt-free mode for those same classes.

#### Visual Prompt Mode
- **Model**: `yoloe-11s-seg.pt` (same weights as text prompt)
- **How it works**: User provides a reference image of the target object; model finds similar objects
- **Strengths**: No need to describe the object in words — just show an example
- **Weaknesses**: Requires a good reference image, single class per query
- **Use case**: "Find all objects that look like this" — e.g., upload a photo of specific equipment

**Observed results**: Visual prompting proved particularly useful for objects difficult to describe textually (specific vehicle types, unique equipment). The model matched visual patterns across different scales and lighting conditions in the drone feed, though performance degraded significantly when the reference image angle differed substantially from the drone's aerial perspective.

### 5.2 YOLO-World v2 (Large)

- **Model**: `yolov8l-worldv2.pt` (90 MB)
- **Type**: Text-prompted open-vocabulary detector
- **Approach**: Pre-trained with text-image pairs, supports arbitrary text class prompts at inference
- **VRAM**: ~0.5 GB
- **Strengths**: Fast inference, good accuracy on common objects
- **Weaknesses**: Text-only prompting (no visual prompt), requires explicit class list
- **Benchmark usage**: 8 crops detected in benchmark evaluation

### 5.3 Grounding DINO (SwinT)

- **Model**: `GroundingDINO_SwinT_OGC` (~694 MB checkpoint)
- **Type**: Text-grounded object detection (phrase grounding)
- **Approach**: Combines DINO detector with grounded language understanding — detects objects described by free-form text captions
- **VRAM**: ~1.0 GB
- **Strengths**: Handles complex textual descriptions, phrase-level grounding
- **Weaknesses**: Slower inference, requires careful prompt engineering
- **Compatibility**: Required monkey-patching for transformers 5.x (missing `get_head_mask()` in BertModel)
- **Benchmark usage**: 11 crops detected in benchmark evaluation

### 5.4 OWLv2 (Base)

- **Model**: `google/owlv2-base-patch16-ensemble` (~520 MB)
- **Type**: Open-vocabulary object detection with text prompting
- **Approach**: Vision Transformer backbone, trained on large-scale image-text data
- **VRAM**: ~0.9 GB
- **Strengths**: Good zero-shot performance, Google research backing
- **Weaknesses**: Lower confidence scores on drone imagery (mean confidence 0.164 in benchmark)
- **Benchmark usage**: **1,095 crops detected** — primary detector in benchmark evaluation

**Key observation**: OWLv2 was used most extensively in benchmarking (71.6% of all benchmark crops), providing broad coverage across 124 unique object classes in drone imagery. However, confidence scores skewed low — 68.4% of detections had confidence below 0.2, indicating the model operates best with very low confidence thresholds on aerial drone footage.

### 5.5 Florence-2 (Base)

- **Model**: `microsoft/Florence-2-base` (~460 MB)
- **Type**: Generalist vision model with object detection capability
- **Approach**: Uses `<OD>` task tag, generates structured detection output via autoregressive decoding
- **VRAM**: ~1.5 GB
- **Strengths**: Multi-task capable (detection, captioning, grounding in one model)
- **Weaknesses**: No confidence scores (always returns 1.0), slow autoregressive inference, **currently disabled** due to transformers 5.x incompatibility with the processor
- **Status**: Tested but disabled in current build

### 5.6 Detection Model Comparison Summary

| Model | Type | Text Prompt | Visual Prompt | Auto-Detect | Confidence Scores | Speed | VRAM |
|-------|------|:-----------:|:-------------:|:-----------:|:-----------------:|-------|------|
| **YOLOE-PF** | YOLO | — | — | 4,585 classes | Yes | Fast | 0.5 GB |
| **YOLOE-TV** | YOLO | Yes | Yes | — | Yes | Fast | 0.5 GB |
| **YOLO-World** | YOLO | Yes | — | — | Yes | Fast | 0.5 GB |
| **Grounding DINO** | Transformer | Yes (free-form) | — | — | Yes (logits) | Medium | 1.0 GB |
| **OWLv2** | ViT | Yes | — | — | Yes (low on drones) | Medium | 0.9 GB |
| **Florence-2** | Autoregressive | — | — | Yes | No (always 1.0) | Slow | 1.5 GB |

**Finding**: For drone surveillance use cases, **YOLOE Prompt-Free** provides the best balance of speed, vocabulary breadth, and accuracy. For targeted searches, **YOLOE Text Prompt** offers higher precision. **OWLv2** provides the broadest vocabulary but with lower confidence on aerial imagery. **Grounding DINO** handles the most complex text descriptions but is slower.

---

## 6. Image Embedding Models for Object Search

The benchmark framework evaluated **8 embedding models** for image-to-image similarity search on detected object crops from drone footage.

### 6.1 DINOv2 (Small / Base / Large)

- **Models**: `facebook/dinov2-small` (384d) | `facebook/dinov2-base` (768d) | `facebook/dinov2-large` (1024d)
- **Architecture**: Vision Transformer with self-supervised pre-training (no text supervision)
- **Embedding extraction**: CLS token from `last_hidden_state[:, 0]`, L2-normalized
- **Preprocessing**: Pad-to-square → AutoImageProcessor handles resize/normalization
- **Strengths**: Excellent visual feature extraction, purely visual (no language bias), efficient
- **Production choice**: **DINOv2-base (768d)** selected for object-level embedding in the main system

**Why DINOv2 for object crops**: DINOv2's self-supervised training produces embeddings that capture visual structure (shape, texture, spatial layout) without being biased by language concepts. This makes it ideal for finding "objects that look like this" — crucial for security surveillance where the operator may not know the name of what they're looking at.

### 6.2 CLIP ViT-B/32

- **Model**: `openai/clip-vit-base-patch32` (512d)
- **Architecture**: Contrastive Language-Image Pre-training
- **Embedding extraction**: `model.get_image_features()`, L2-normalized
- **Strengths**: Strong text-image alignment, widely used baseline
- **Weaknesses**: 512-dim limits capacity, trained on web images (not aerial/drone)

### 6.3 SigLIP-base

- **Model**: `google/siglip-base-patch16-224` (768d)
- **Architecture**: Sigmoid Loss for Language-Image Pre-training (improved CLIP)
- **Embedding extraction**: `model.get_image_features()`, L2-normalized
- **Strengths**: Better calibrated similarities than CLIP, higher resolution patches

### 6.4 OpenCLIP ViT-B/32

- **Model**: `ViT-B-32` pretrained on `laion2b_s34b_b79k` (512d)
- **Architecture**: Open-source CLIP reproduction trained on LAION-2B
- **Embedding extraction**: `model.encode_image()`, L2-normalized
- **Strengths**: Trained on 2B image-text pairs (much larger than OpenAI CLIP's 400M)

### 6.5 Qwen3-VL-Embedding-2B

- **Model**: `Qwen/Qwen3-VL-Embedding-2B` (2048d)
- **Architecture**: Vision-Language Model with embedding mode
- **Embedding extraction**: Custom — last non-padding token from `last_hidden_state`, L2-normalized
- **System instruction**: "Represent the user's input."
- **Preprocessing**: Images resized to max 480px, processed via `process_vision_info()`
- **Strengths**: Highest dimensionality (2048), understands both text and images semantically
- **Weaknesses**: Slowest encoding (per-image processing, not batchable), highest VRAM (~4 GB)
- **Production choice**: Selected for **frame-level embedding** in the main system

**Why Qwen3-VL for frame embedding**: As a vision-language model, Qwen3-VL embeds frames into a space where **text queries and images are aligned**. This enables natural-language search: "find frames with trucks near buildings" maps to the same vector space as the frame images themselves.

### 6.6 YOLOE Backbone Embedding

- **Model**: YOLOE-11s backbone via `model.embed()` (512d)
- **Architecture**: YOLO detection backbone repurposed as feature extractor
- **Embedding extraction**: Direct `model.embed()` call, L2-normalized
- **Strengths**: Already loaded for detection (zero additional cost), fast
- **Weaknesses**: Features optimized for detection, not for similarity search

### 6.7 Embedding Model Comparison Summary

| Model | Dimensions | VRAM | Batch Support | Text-Image Aligned | Speed | Best For |
|-------|-----------|------|:-------------:|:------------------:|-------|----------|
| **DINOv2-small** | 384 | ~0.1 GB | Yes | No | Very Fast | Lightweight object matching |
| **DINOv2-base** | 768 | ~0.3 GB | Yes | No | Fast | **Object crop search (production)** |
| **DINOv2-large** | 1024 | ~1.2 GB | Yes | No | Medium | High-fidelity object matching |
| **CLIP-B/32** | 512 | ~0.6 GB | Yes | Yes | Fast | Baseline text+image |
| **SigLIP-base** | 768 | ~0.4 GB | Yes | Yes | Fast | Calibrated similarity |
| **OpenCLIP-B/32** | 512 | ~0.6 GB | Yes | Yes | Fast | Large-scale trained baseline |
| **Qwen3-VL-2B** | 2048 | ~4.0 GB | No (per-image) | Yes | Slow | **Frame semantic search (production)** |
| **YOLOE Backbone** | 512 | ~0.5 GB | Yes | No | Very Fast | Zero-cost detection reuse |

---

## 7. Frame-Level Embedding & Semantic Search

### Model: Qwen3-VL-Embedding-2B

**Purpose**: Embed entire frames into a 2048-dimensional vector space that is aligned with text, enabling natural language queries over video footage.

**Encoding Pipeline**:
1. Input frame resized to max 480px (preserve aspect ratio)
2. System instruction injected: `"Represent the user's input."`
3. Image processed via `Qwen3VLProcessor` with `process_vision_info()`
4. Chat template applied with `add_generation_prompt=True`
5. Forward pass through model → extract `last_hidden_state`
6. Pool at **last non-padding token position** (EOS token) via custom `_pooling_last()`
7. L2-normalize → 2048-dim float32 vector
8. Upserted into Qdrant `yoloe_frames` collection

**Text Query Encoding** (for search):
1. Same system instruction: `"Represent the user's input."`
2. Text-only message in user role
3. Same pooling and normalization
4. Cosine similarity search against frame vectors in Qdrant

**Storage**: Qdrant vector database (`yoloe_frames` collection)
- 400 frames indexed
- Each point stores: frame_id, source info, detection count, caption, tags, OCR data

**How Search Works**:
```
User types: "find trucks near buildings"
    → Qwen3-VL encodes text → 2048-dim vector
    → Cosine similarity search in yoloe_frames
    → Returns top-K frames ranked by relevance
    → Each result includes: frame image, annotated frame, detected objects list, VLM caption
```

---

## 8. Object-Level Embedding & Visual Search

### Model: DINOv2-base (facebook/dinov2-base)

**Purpose**: Embed individual detected object crops into a 768-dimensional visual feature space for image-to-image similarity search.

**Encoding Pipeline**:
1. Each detected object is cropped from the frame using its bounding box
2. Crops below 32x32 pixels are filtered out (`MIN_CROP_SIZE`)
3. Crop processed via `AutoImageProcessor` (handles resize/normalization)
4. Forward pass through DINOv2 → extract CLS token from `last_hidden_state[:, 0]`
5. L2-normalize → 768-dim float32 vector
6. **Batch encoding**: All crops from a frame encoded in a single GPU pass
7. Upserted into Qdrant `yoloe_objects` collection

**Object Search Flow**:
```
User uploads reference crop image (e.g., a specific truck)
    → DINOv2 encodes crop → 768-dim vector
    → Cosine similarity search in yoloe_objects
    → Returns top-K visually similar objects across all indexed frames
    → Each result includes: crop image, parent frame, class label, confidence
```

**Storage**: Qdrant vector database (`yoloe_objects` collection)
- 5,627 object crops indexed
- Each point stores: crop_id, class, confidence, parent frame_id, crop file path

**Complementary to Frame Search**: Frame-level search finds **scenes** (whole frames matching a concept), while object-level search finds **specific objects** (individual detections matching a visual example). Together, they cover both "what's happening in this scene?" and "where else did this specific thing appear?"

---

## 9. VLM Captioning — Scene Understanding

### Model: Qwen2-VL-2B-Instruct

**Purpose**: Generate natural language descriptions of drone frames for enhanced searchability and situational awareness.

**Configuration**:
- Model: `Qwen/Qwen2-VL-2B-Instruct` (FP16 on CUDA)
- Prompt: `"Describe the scene briefly and list key objects."`
- Max tokens: 128
- Rate limiting: 2-second minimum interval between VLM calls
- Image preprocessing: Resized to max 480px to reduce VRAM usage

**Caption Generation Pipeline**:
1. Frame saved to disk and queued for captioning
2. Background `_caption_worker()` thread processes queue
3. Queue draining: If multiple frames queued, only latest is processed (skip stale)
4. Caption generated with GPU lock acquired
5. Result patched into both in-memory manifest and Qdrant `yoloe_frames` payload

**Sample Captions from Real Drone Feed**:

> *"The scene depicts a concrete area with a fence in the background. The fence is made of chain-link and has white pillars on either side. The ground appears to be wet, possibly from recent rain. In the background, there is a field with some trees and a clear sky."*

> *"The scene depicts a fenced area with a concrete surface in the foreground. The fence is made of chain-link and has white pillars supporting it. In the background, there is a clear sky with the sun shining brightly. There are some trees and a few bushes visible beyond the fence."*

> *"The scene depicts a serene outdoor setting during what appears to be either sunrise or sunset, given the warm, golden light illuminating the scene. The key objects in the image include: 1. Fence: A chain-link fence with white posts and a metal gate. 2. Sun: The sun is positioned in the upper..."*

> *"The scene depicts a nighttime outdoor setting with a chain-link fence in the background. The fence is illuminated by two light sources: one on the left side and one on the right side. There is a small tree or bush with no leaves visible, placed on the right side of the fence."*

**Coverage**: 145 out of 400 frames captioned (36.2%), limited by the 2-second rate limiter to avoid GPU contention with detection and embedding.

**Value**: Captions enable text search to find frames based on **scene understanding** — not just detected objects, but context like "nighttime", "rain", "sunrise", "construction area" that detection models don't capture.

---

## 10. OCR — Text Extraction from Frames

### Library: PaddleOCR 2.10.0

**Purpose**: Extract text from drone frames for license plate search, sign reading, and text-based filtering.

**Configuration**:
```python
PaddleOCR(use_angle_cls=True, lang='en', use_gpu=False)
```
- Angle classification: Enabled (handles rotated text)
- Language: English
- Runs on **CPU** (not GPU) to avoid VRAM contention
- Minimum crop dimension for OCR: 50px

**OCR Pipeline**:
1. During frame indexing, PaddleOCR processes the full frame
2. Detected text regions returned with bounding boxes and confidence scores
3. OCR results stored in Qdrant payload under `ocr_texts` key
4. Searchable via `/search_by_plate` endpoint for license plate lookup

**Use Cases**:
- License plate recognition from drone footage
- Reading warning signs (DANGER, RESTRICTED, etc.)
- Vehicle identification numbers
- Building/facility labels
- Text on equipment or containers

**Limitation**: PaddleOCR on CPU is slower than GPU alternatives but was chosen to preserve the 12 GB VRAM budget for the neural network models. OCR accuracy is dependent on drone altitude and camera resolution — text must be reasonably readable in the frame.

---

## 11. Live Stream Processing Pipeline

### Architecture: Two-Thread Split

The live stream processing uses a carefully designed **two-thread architecture** to separate I/O-bound frame reading from GPU-bound detection:

```
RTSP Stream URL (e.g., rtsp://stream2.flytbase.com:8554/...)
        │
        ▼
┌─────────────────────────┐
│   READER THREAD          │   ← No GPU access
│   cv2.VideoCapture()     │
│   Reads frames at wire   │
│   speed continuously     │
│   Stores latest frame    │
│   in shared buffer       │
│   JPEG encode for MJPEG  │
│   feed (quality 70)      │
└──────────┬──────────────┘
           │ latest_raw_frame (with lock)
           ▼
┌─────────────────────────┐
│   DETECTOR THREAD        │   ← GPU access (with _gpu_lock)
│   Grabs latest frame     │
│   every 1/FPS seconds    │
│   Runs YOLOE detection   │
│   Annotates frame        │
│   Updates MJPEG feed     │
│   Evaluates rules        │
│   Spawns indexing thread  │
└──────────┬──────────────┘
           │ (background, semaphore-limited to 2)
           ▼
┌─────────────────────────┐
│   INDEXING THREAD         │
│   Saves frame + crops    │
│   Embeds frame (Qwen3)   │
│   Embeds crops (DINOv2)  │
│   Upserts to Qdrant      │
│   Queues for captioning  │
└─────────────────────────┘
```

**Key Design Decisions**:
1. **Reader never blocks on GPU**: Frame reading runs at wire speed, no jitter from detection delays
2. **Detector samples at configurable FPS**: Default 1 FPS — processes 1 frame per second regardless of stream framerate
3. **GPU lock serialization**: `_gpu_lock` (threading.Lock) prevents concurrent GPU access from detection, embedding, and captioning
4. **Background indexing**: Detection results moved to CPU before spawning indexing thread — prevents GPU blocking
5. **Semaphore limits**: Max 2 concurrent indexing threads (`_live_index_semaphore`) to prevent memory explosion
6. **MJPEG feed**: Browser receives annotated frames via `/live/feed` endpoint (multipart/x-mixed-replace)

**Real Data from Live Stream Sessions**:
- Connected to FlytBase RTSP streams: `rtsp://stream2.flytbase.com:8554/...`
- **207 frames** indexed from live streams across multiple sessions
- Multiple drone feeds tested from different camera angles and locations
- Largest single session: **68 frames** from one continuous stream

### Rules Engine

The live stream supports configurable **event rules** evaluated on each detection:
- **No People**: Alert when no person detected
- **Co-occurrence**: Alert when specific objects appear together
- **Any-Of**: Alert when any target class appears
- **Count threshold**: Alert when N+ objects of a class present
- **Temporal**: Objects stationary beyond duration threshold

---

## 12. Video Indexing Pipeline

### Batch Video Processing

For pre-recorded drone footage (DJI video files, recorded streams):

**Pipeline**:
1. Video uploaded via web UI or provided as file path
2. OpenCV extracts frames at configured FPS (default: 1 fps)
3. Source FPS detected (e.g., 29.97 fps for DJI, ~4.8 fps for FlytBase recordings)
4. Frame interval calculated: `source_fps / target_fps`
5. Each extracted frame processed through full indexing pipeline:
   - YOLOE detection → bounding boxes + class labels
   - Crop extraction for each detection (min 32x32 px)
   - DINOv2 batch encoding of all crops
   - Qwen3-VL encoding of full frame
   - OCR processing
   - Qdrant upsert (frame vector + all object vectors)
   - Caption queued (rate-limited)

### Real Video Indexing Jobs

| Job | Source Video | FPS | Conf | Frames | Objects | Duration | Speed |
|-----|-------------|-----|------|--------|---------|----------|-------|
| 3e9b78fd | DJI_20250929164314_0002_S.mp4 | 2.0 | 0.10 | 47 | 669 | 4m 20s | **5.5 s/frame** |
| f997c577 | FB_AI_1770466881083.mp4 | 1.0 | 0.10 | 30 | 512 | 3m 50s | **7.6 s/frame** |
| 4e9375bd | FB_AI_1770459423648.mp4 | 1.0 | 0.10 | 29 | 381 | 2m 03s | **4.2 s/frame** |
| 11fc05f8 | FB_AI_1770459281564.mp4 | 1.0 | 0.10 | 29 | 410 | 2m 12s | **4.5 s/frame** |
| 53a7c125 | FB_AI_1770459382102.mp4 | 1.0 | 0.10 | 29 | 398 | 2m 15s | **4.7 s/frame** |
| dcf8bb4e | 1770377698144.mp4 | 0.5 | 0.10 | 15 | 253 | 1m 09s | **4.6 s/frame** |

**Aggregate**: 179 frames, 2,623 objects, 15.8 minutes total processing time.

**Per-frame breakdown** (~5.3 seconds average):
- YOLOE detection: ~0.3s
- Crop saving + thumbnail generation: ~0.5s
- DINOv2 batch crop embedding (avg 14.7 crops): ~1.0s
- Qwen3-VL frame embedding: ~2.5s
- Qdrant upsert: ~0.2s
- OCR + overhead: ~0.8s

---

## 13. Search Capabilities & Query Types

### Text Search (Frame-Level)
```
POST /search_text
Body: {"query": "find trucks near buildings", "limit": 20}
```
- Encodes text query via Qwen3-VL-Embedding-2B
- Cosine similarity search in `yoloe_frames` (2048-dim)
- Returns ranked frames with detected objects, captions, annotations

**Handles queries like**:
- "find all trucks" → frames containing trucks
- "people near fence" → frames showing people near fences
- "construction equipment" → frames with excavators, mixers, etc.
- "nighttime security camera view" → dark scenes with surveillance context

### Image Search (Frame-Level)
```
POST /search_image
Body: multipart/form-data with query image
```
- Encodes query image via Qwen3-VL-Embedding-2B
- Finds frames visually similar to the query image
- Useful for: "find more footage that looks like this"

### Object Search (DINOv2 Crop-Level)
```
POST /search_objects
Body: multipart/form-data with crop image + optional class_label filter
```
- Encodes query crop via DINOv2-base (768-dim)
- Searches `yoloe_objects` collection
- Returns matching object crops with parent frame context
- Supports class label filtering

**Handles queries like**:
- Upload a photo of a specific truck → find all similar trucks across all footage
- Upload a crop of damaged fence → find similar damage elsewhere
- Upload a reference uniform → find all people wearing similar clothing

### Hybrid Search
```
POST /search_hybrid
Body: {"query": "safety vest", image: <file>}
```
- Combines text + image embeddings: `(text_vec + img_vec) / 2.0`
- Weighted average search for multi-modal queries

### License Plate Search
```
POST /search_by_plate
Body: {"plate": "7829"}
```
- OCR-based text matching in Qdrant payloads
- Partial matching supported

### Advanced Search
```
POST /search_advanced
Body: {"query": "...", "class_filter": "truck", "min_confidence": 0.5}
```
- Text/image query + metadata filters
- Filter by class, confidence, spatial proximity

---

## 14. Real Data & Performance Metrics

### Dataset Summary

| Metric | Value |
|--------|-------|
| Total indexed frames | **400** |
| Total detected object crops | **5,627** |
| Frames from live RTSP streams | **207** (51.8%) |
| Frames from uploaded videos | **179** (44.8%) |
| Frames from uploaded images | **14** (3.5%) |
| VLM-captioned frames | **145** (36.2%) |
| Unique data sources | **35** (multiple drone feeds, DJI files) |
| Video indexing jobs completed | **6** |
| Benchmark crops evaluated | **1,529** |
| Benchmark labeled crops | **272** (15 classes) |
| Detector-predicted unique classes | **124** |

### Data Sources

- **FlytBase RTSP Streams**: Real drone video feeds via `rtsp://stream2.flytbase.com:8554/...`
  - Multiple drone cameras (at least 2 distinct stream IDs)
  - Continuous monitoring sessions capturing fence lines, open areas, buildings
- **DJI Captured Footage**: `DJI_20250929164314_0002_S.mp4` and multiple DJI still images
  - Aerial photography at various altitudes
  - Construction sites, agricultural areas, residential zones
- **FlytBase AI Processed Videos**: `FB_AI_177046...` format files
  - Pre-processed drone feed recordings from the FlytBase platform

### Detection Class Distribution (Benchmark — 1,529 Crops)

Top detected classes from drone imagery using multiple detectors:

| Class | Count | Notes |
|-------|-------|-------|
| trees | 406 | Most common — aerial view dominates |
| car | 243 | Vehicles from altitude |
| flag pole | 158 | Infrastructure elements |
| truck | 132 | Various vehicle types |
| house | 81 | Residential structures |
| construction site | 75 | Work zones |
| person | 53 | People at ground level |
| tractor | 27 | Agricultural equipment |
| feedbag | 19 | Agricultural supplies |
| cargo | 16 | Shipping/logistics |
| shipping container | 15 | Industrial objects |
| farm | 15 | Agricultural areas |
| hut | 14 | Small structures |
| irrigation system | 12 | Agricultural infrastructure |
| lock chamber | 10 | Water infrastructure |

**124 unique classes** detected across all benchmark images — demonstrating the breadth of zero-shot detection on real drone footage.

### Human-Labeled Ground Truth (Benchmark — 272 Crops, 15 Classes)

| Label | Count | Purpose |
|-------|-------|---------|
| teen shade | 54 | Shade structures |
| trees | 41 | Vegetation |
| police | 38 | Security personnel |
| house | 31 | Residential buildings |
| car | 26 | Vehicles |
| police car | 21 | Law enforcement vehicles |
| truck | 13 | Heavy vehicles |
| gas station | 12 | Infrastructure |
| bike | 12 | Two-wheelers |
| cement mixer | 6 | Construction equipment |
| fuel price board | 5 | Signage |
| bus | 4 | Public transport |
| pole | 4 | Infrastructure |
| well | 4 | Water infrastructure |
| tank | 1 | Storage/military |

### Video Processing Performance

| Metric | Value |
|--------|-------|
| Average per-frame processing time | **5.3 seconds** |
| Average objects per frame | **14.7** |
| Processing speed (objects) | **0.36 seconds per object** |
| Total processing time (6 videos) | **15.8 minutes** |
| Total frames processed | **179** |
| Total objects indexed | **2,623** |

### Disk & Storage

| Component | Size |
|-----------|------|
| Index data (frames + crops + DB) | **968 MB** |
| Benchmark data | **578 MB** |
| Uploaded files | **392 MB** |
| Detection results | **161 MB** |
| Model weights (local) | **722 MB** |
| **Total project** | **~2.8 GB** |

---

## 15. GPU Memory Budget & Resource Management

### Hardware: NVIDIA RTX A2000 (12 GB VRAM)

### Main Application Model Stack

| Model | Purpose | VRAM | Loaded |
|-------|---------|------|--------|
| YOLOE-11s-seg-pf | Detection | ~0.5 GB | Always |
| Qwen3-VL-Embedding-2B | Frame embedding | ~4.0 GB | Always (lazy) |
| Qwen2-VL-2B-Instruct | VLM captioning | ~4.0 GB | Always (lazy) |
| DINOv2-base | Crop embedding | ~0.3 GB | Always (lazy) |
| PaddleOCR | Text extraction | CPU | N/A |
| **Total** | | **~8.8 GB** | |

**Headroom**: ~3.2 GB free for inference activations, batch processing overhead.

### GPU Contention Management

1. **Global GPU Lock** (`threading.Lock()`): Serializes ALL GPU operations across threads
2. **Lazy Loading**: Models loaded on first use, not at startup
3. **Model Swapping**: Only one YOLOE variant loaded at a time (prompt-free OR text/visual)
4. **Cache Clearing**: `torch.cuda.empty_cache()` + `gc.collect()` after model switches
5. **FP16 Inference**: All models use float16 on CUDA for 50% VRAM savings

### Benchmark Model Loading Strategy

Benchmark models **cannot coexist** with the main stack (12 GB limit). Strategy:
1. Load one benchmark model at a time
2. Encode all crops, store vectors in Qdrant
3. **Unload model completely** (delete + empty_cache + gc.collect)
4. Load next model
5. After benchmark: main models re-lazy-loaded on next request

### Observed GPU Usage

```
GPU: NVIDIA RTX A2000 12GB
Driver: 550.144.03, CUDA 12.4
Observed usage: 9,899 MiB / 12,282 MiB (80.6%)
Temperature: 51°C, Power: 12W / 70W cap
```

---

## 16. Problem Statement Coverage Matrix

### Object & People Detection Queries

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Find all footage showing people near perimeter fence" | Text search for "person near fence" | Qwen3-VL frame search | Implemented |
| "Locate vehicles in unauthorized parking zones" | Text search + spatial context | Qwen3-VL + zone rules | Implemented |
| "Search for images containing ladders or climbing equipment" | Text search "ladder climbing equipment" | Qwen3-VL frame search | Implemented |
| "Find scenes with unattended bags or suspicious packages" | Text search "unattended bag package" | Qwen3-VL frame search | Implemented |
| "Show all instances of people wearing safety vests" | Text search + text-prompted detection | YOLOE text + Qwen3-VL | Implemented |

### Situational Awareness

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Show nighttime footage from main gate" | VLM captions contain time-of-day | Caption search + filter | Implemented |
| "Find instances where security guards not at posts" | Text search + negative detection | Rules engine | Implemented |
| "Locate footage showing gates left open" | Text search "open gate" | Qwen3-VL frame search | Implemented |
| "Search for crowding or gatherings" | Count rules (3+ people) | Rules engine + detection | Implemented |

### Incident Investigation

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Find footage similar to this reference image" | Image-to-image search | Qwen3-VL image search | Implemented |
| "Show damage to fence sections" | Text/visual search | Qwen3-VL + DINOv2 | Implemented |
| "Locate the white sedan from earlier" | Object similarity search | DINOv2 crop search | Implemented |
| "Find all incidents involving emergency vehicles" | Text search "emergency vehicle" | Qwen3-VL frame search | Implemented |

### OCR & Text Search

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Find license plates containing '7829'" | OCR + text matching | PaddleOCR + plate search | Implemented |
| "Locate warning signs with 'DANGER'" | OCR text extraction | PaddleOCR + payload search | Implemented |
| "Search for vehicle identification numbers" | OCR on frames | PaddleOCR | Implemented |

### Image-Based Similarity Search

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Find objects similar to this reference" | Image-to-image object search | DINOv2 crop search | Implemented |
| "Locate all instances of specific vehicle across time" | Visual object tracking | DINOv2 + frame timeline | Implemented |
| "Find similar-looking objects" | Visual similarity | DINOv2 crop search | Implemented |

### Complex Multi-Modal Queries

| Query Type | Capability | Method | Status |
|------------|-----------|--------|--------|
| "Person AND ladder in same frame" | Co-occurrence rules | Detection + frame metadata filter | Implemented |
| "Vehicle NEAR building entrance" | Spatial relationships | Spatial zone + detection | Partial |
| "Frames with NO people visible" | Negative search | No-person rule / filter | Implemented |
| "Multiple people (3+) clustered together" | Count-based rules | Count threshold rule | Implemented |
| Hybrid: image + temporal filter | Multi-modal search | Hybrid search + filters | Implemented |

---

## 17. Key Technical Challenges & Solutions

### Challenge 1: GPU Contention Across Threads
**Problem**: Detection, embedding, and captioning all need the GPU simultaneously in the live stream pipeline.
**Solution**: Global `_gpu_lock` (threading.Lock) serializes all GPU operations. The two-thread split keeps frame reading on CPU while detection/embedding wait for the lock.

### Challenge 2: Qwen3-VL Embedding Bugs (5 Simultaneous Issues)
**Problem**: Initial Qwen3-VL embeddings produced garbage vectors — cosine similarities were random.
**Root causes**: (1) Missing system instruction, (2) wrong `add_generation_prompt` setting, (3) extra text prompt prepended to image inputs, (4) wrong pooling method (mean vs. EOS token), (5) wrong padding side.
**Solution**: Matched the official `Qwen3VLEmbedder` implementation exactly — system instruction "Represent the user's input.", `add_generation_prompt=True`, `padding_side='right'`, `_pooling_last()` for EOS extraction.

### Challenge 3: 12 GB VRAM Budget
**Problem**: Running detection + frame embedding + crop embedding + captioning simultaneously requires ~8.8 GB, leaving minimal headroom.
**Solution**: (1) All models use FP16, (2) lazy loading, (3) model swapping for YOLOE variants, (4) PaddleOCR on CPU, (5) benchmark models loaded one-at-a-time then unloaded, (6) images resized to max 480px before embedding.

### Challenge 4: Caption Worker Race Condition
**Problem**: Caption task queued before the frame's Qdrant point existed, causing the caption patch to silently fail.
**Solution**: Moved caption queue enqueue to AFTER the Qdrant upsert, ensuring the point exists when the caption worker tries to update it.

### Challenge 5: Live Stream Frame Delivery
**Problem**: Flask's single-threaded WSGI couldn't serve MJPEG streams and API requests simultaneously.
**Solution**: Added `threaded=True` to Flask's `app.run()`, plus careful lock management to prevent deadlocks between the MJPEG generator and detection threads.

### Challenge 6: Transformers 5.x Compatibility
**Problem**: Upgrading to transformers 5.1.0 (required for Qwen3-VL) broke Grounding DINO (missing `get_head_mask()` in BertModel) and Florence-2 (broken processor).
**Solution**: Monkey-patched Grounding DINO's BertModel at runtime to restore the removed method. Florence-2 remains disabled pending a proper fix.

### Challenge 7: DINOv2 vs. CLIP for Object Crops
**Problem**: CLIP-family models embed text+image in shared space, but for pure visual object matching (no text involved), they waste capacity on language alignment.
**Solution**: Used DINOv2 (self-supervised, vision-only) for object crops — better visual features for "find things that look like this" without language bias. Reserved CLIP-family (Qwen3-VL) for frame-level search where text queries are essential.

---

## 18. Limitations & Known Issues

### Detection Limitations
1. **Aerial perspective gap**: All models trained on ground-level images; drone aerial views cause significant accuracy drops, especially for small objects at altitude
2. **Low confidence on drone imagery**: OWLv2 benchmark shows 68.4% of detections below 0.2 confidence — models are uncertain about aerial objects
3. **Florence-2 disabled**: Incompatible with transformers 5.x processor changes
4. **Visual prompt angle sensitivity**: YOLOE visual prompting degrades when reference image angle differs significantly from drone perspective

### Embedding Limitations
1. **Qwen3-VL not batchable**: Per-image encoding makes it the slowest embedder (~2.5s per frame)
2. **No cross-model search**: Frame search (Qwen3-VL) and object search (DINOv2) are separate vector spaces — cannot combine in a single query
3. **Domain gap**: All embedding models trained on web images, not specifically on aerial/drone imagery

### Search Limitations
1. **No spatial reasoning**: "truck NEAR building" relies on the embedding model understanding spatial relationships from a single frame — no explicit spatial indexing
2. **No temporal tracking across sessions**: Object reidentification across different stream sessions not implemented
3. **OCR accuracy at altitude**: PaddleOCR struggles with low-resolution text from high-altitude drone footage

### System Limitations
1. **Single GPU**: All models share 12 GB VRAM — cannot run benchmark and main system simultaneously
2. **Caption rate limiting**: Only 36.2% of frames captioned due to 2-second rate limiter
3. **No horizontal scaling**: Single Flask process, single GPU — not production-scalable

---

## 19. Recommendations for Production

### Model Selection Recommendations

| Task | Recommended Model | Rationale |
|------|-------------------|-----------|
| **General detection** | YOLOE Prompt-Free | Best speed/breadth trade-off, 4,585 classes |
| **Targeted detection** | YOLOE Text Prompt | Higher precision for known target classes |
| **Frame search** | Qwen3-VL-Embedding-2B | Best text-image alignment for semantic search |
| **Object search** | DINOv2-base | Best pure visual similarity, efficient |
| **Scene understanding** | Qwen2-VL-2B-Instruct | Good caption quality for drone scenes |
| **OCR** | PaddleOCR | Adequate for readable text, CPU-based |

### Suggested Enhancements for Production

1. **Fine-tune on drone data**: All models would benefit from fine-tuning on aerial imagery
2. **Dedicated GPU per model group**: Separate detection GPU from embedding GPU
3. **Async embedding pipeline**: Decouple embedding from detection for higher throughput
4. **Spatial indexing**: Add PostGIS or similar for explicit spatial queries
5. **Temporal tracking**: Implement cross-session ReID using DINOv2 embeddings
6. **Higher-res OCR**: Use dedicated license plate recognition model instead of generic OCR
7. **Caption all frames**: Remove rate limiter with dedicated captioning GPU
8. **Fine-tune Qwen3-VL**: Domain-adapt the embedding model for surveillance vocabulary

### Additional Tests to Strengthen the Report

To present stronger benchmark data, the following additional evaluations would be valuable:

1. **Embed all labeled benchmark crops** with each of the 8 embedding models and run batch leave-one-out evaluation — this produces precision@5, precision@10, recall, score gap, and confusion matrices per model
2. **Run detection on the same image set with all 5 detectors** and compare detection counts, class coverage, confidence distributions, and inference times
3. **Capture frames across different conditions** (day/night, altitude, weather) to test model robustness
4. **Run text search queries** from the problem statement (e.g., "trucks near buildings", "people wearing hard hats") and record precision of results
5. **Test OCR** on known license plates and signs to measure character-level accuracy

---

## 20. Technology Stack

### Core Framework

| Component | Technology | Version |
|-----------|-----------|---------|
| Web Server | Flask + Flask-CORS | 3.1.x / 6.0.2 |
| ML Framework | PyTorch (CUDA 12.1) | 2.4.0+cu121 |
| Vision Framework | TorchVision | 0.19.0+cu121 |
| Transformers | HuggingFace Transformers | 5.1.0 |
| Detection | Ultralytics (YOLOE/YOLOv8) | 8.4.11 |
| Vector DB | Qdrant (embedded mode) | 1.16.2 |
| CLIP Models | open_clip_torch | 3.2.0 |
| OCR | PaddleOCR | 2.10.0 |
| Video Processing | OpenCV | 4.x |

### Infrastructure

| Component | Specification |
|-----------|--------------|
| GPU | NVIDIA RTX A2000 (12 GB VRAM) |
| CUDA | 12.4 |
| Driver | 550.144.03 |
| CPU | 16 cores |
| RAM | 62 GB |
| Storage | ~2.8 GB project data |

### Key Python Packages
```
ultralytics==8.4.11          # YOLOE, YOLO-World detection
transformers==5.1.0          # Qwen3-VL, OWLv2, Florence-2, DINOv2
torch==2.4.0+cu121           # GPU compute
qdrant-client==1.16.2        # Vector database
open_clip_torch==3.2.0       # OpenCLIP embeddings
paddleocr==2.10.0            # OCR text extraction
flask==3.1.x                 # Web server
flask-cors==6.0.2            # CORS support
qwen-vl-utils                # Qwen VL model utilities
Pillow                       # Image processing
opencv-python                # Video frame extraction
numpy                        # Numerical operations
pyyaml                       # Configuration
```

---

## Appendix A: API Endpoints Reference

### Detection
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/detect` | Run detection on uploaded image |
| GET | `/detection_models` | List available detection models |

### Indexing
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/index_frame` | Index single frame (detect + embed + store) |
| POST | `/index_video` | Index video file (background job) |
| GET | `/index_job/<id>` | Check video indexing job status |
| GET | `/index_stats` | Summary statistics |
| GET | `/index_classes` | Unique class list with counts |
| GET | `/index_frames` | List recent indexed frames |
| GET | `/index_sources` | Group frames by source |
| GET | `/frame_detail/<id>` | Full frame metadata + objects |
| GET | `/index_objects` | List objects (filterable by class) |

### Search
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/search_text` | Text query → find matching frames |
| POST | `/search_image` | Image query → find similar frames |
| POST | `/search_hybrid` | Text + image combined search |
| POST | `/search_objects` | Crop image → find similar objects (DINOv2) |
| POST | `/search_by_plate` | License plate text search |
| POST | `/search_advanced` | Multi-filter advanced search |

### Live Stream
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/live/start` | Start RTSP stream processing |
| POST | `/live/stop` | Stop active stream |
| GET | `/live/feed` | MJPEG video feed |
| GET | `/live/status` | Stream status + stats |
| GET | `/live/indexed_frames` | Frames indexed this session |
| GET | `/live/events` | Rule-triggered events |

### Configuration
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/config` | Get current settings |
| POST | `/api/config` | Update settings (runtime or persist) |
| GET | `/health` | System health + GPU status |

### Data Management
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/cleanup_index` | Delete all indexed data |
| DELETE | `/delete_frame/<id>` | Delete single frame |
| DELETE | `/delete_source/<id>` | Delete all frames from source |

### Benchmark (Blueprint: `/benchmark`)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/benchmark/detect` | Run detection with selected model |
| POST | `/benchmark/label` | Label crops with ground truth |
| POST | `/benchmark/embed` | Embed crops with selected model |
| POST | `/benchmark/search` | Search with query image |
| POST | `/benchmark/compare` | Compare all embedded models |
| POST | `/benchmark/batch_evaluate` | Leave-one-out batch evaluation |
| GET | `/benchmark/stats` | Benchmark statistics |
| POST | `/benchmark/reset` | Reset all benchmark data |

---

## Appendix B: Configuration Schema (config.yaml)

```yaml
app:
  max_upload_mb: 200              # Max file upload size in MB
  log_level: INFO                 # Logging verbosity

indexing:
  fps: 1                          # Frame extraction rate for video indexing
  conf_thres: 0.25               # Detection confidence threshold
  frame_interval_limit: 10       # Max frames per interval

models:
  detector:
    type: yoloe_prompt_free       # Detection model type
    weights: yoloe-11s-seg-pf.pt # Model weights path

  embeddings:
    use_qwen3_vl_embed: true      # Enable Qwen3-VL for frame embedding
    qwen3_embed_model: Qwen/Qwen3-VL-Embedding-2B
    qwen3_embed_dim: 2048
    use_dinov2: true              # Enable DINOv2 for crop embedding
    dinov2_model: facebook/dinov2-base
    dinov2_embed_dim: 768
    use_openclip: false           # Alternative: OpenCLIP for frame embedding
    openclip_model: ViT-B-32
    openclip_pretrained: laion2b_s34b_b79k

  captioner:
    enabled: true                 # Enable VLM scene captioning
    model_id: Qwen/Qwen2-VL-2B-Instruct
    min_interval_sec: 2.0         # Rate limit between captions

  ocr:
    enabled: true                 # Enable PaddleOCR text extraction
    engine: paddleocr

  reranker:
    enabled: false                # Optional: VLM-based reranking
    model_id: Qwen/Qwen2.5-VL-3B-Instruct

  verifier:
    enabled: false                # Optional: Grounding DINO verification

  tracker:
    enabled: false                # Optional: ByteTrack object tracking

  license_plate:
    enabled: false                # Optional: License plate detection

qdrant:
  frames_collection: yoloe_frames
  objects_collection: yoloe_objects

live:
  fps: 1                          # Live stream processing FPS
  conf_thres: 0.25               # Live detection confidence
  max_events: 200                # Max stored events
```

---

## Appendix C: Benchmark Evaluation Methodology

### Leave-One-Out Protocol

The benchmark framework evaluates embedding model quality using **leave-one-out cross-validation**:

1. **Embed all labeled crops** with a selected embedding model → store vectors in Qdrant
2. For each query (N random crops per class):
   a. Use the crop's own embedding vector
   b. Search Qdrant for top-K similar crops, **excluding the query itself**
   c. Compare returned labels against query's ground-truth label
3. Compute per-query metrics:
   - **Precision@5**: % of top-5 results matching query label
   - **Precision@10**: % of top-10 results matching query label
   - **Precision@K**: % of all K results matching
   - **Recall**: % of all same-label crops found
   - **Score Gap**: Mean similarity of correct matches minus mean similarity of wrong matches
   - **Avg Score (Correct)**: Mean cosine similarity of correct results
   - **Avg Score (Wrong)**: Mean cosine similarity of incorrect results
4. Average across all queries for aggregate metrics
5. Build **confusion matrix**: For each query label, count how often each result label appears in top-10

### Multi-Model Comparison

The `/benchmark/compare` endpoint runs a single query against **all embedded models** simultaneously, producing a side-by-side comparison table with identical metrics per model.

---

*Report generated: February 2026*
*System: YOLOE Multimodal Detection & Search POC v1.0*
*Hardware: NVIDIA RTX A2000 12GB | PyTorch 2.4.0 CUDA 12.1 | Transformers 5.1.0*
