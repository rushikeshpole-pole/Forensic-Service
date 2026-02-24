# Dashboard Bugfix & GPU Performance Plan

## System Resources
- **GPU**: RTX A2000 — 12 GB VRAM
- **CPU**: 12 cores, **RAM**: 23 GB

## GPU Memory Reality (tested)
| Component | VRAM | Status |
|-----------|------|--------|
| YOLOE-11s-seg | **0.08 GB** | Loaded (tiny!) |
| OpenCLIP ViT-B-32 | **0.57 GB** | On GPU already |
| Qwen2-VL-2B (float16) | **4.12 GB** | Currently WASTED on CPU! |
| PaddleOCR | **~0.5-1 GB** | Currently WASTED on CPU! |
| **Total** | **~5.3-5.8 GB** | **6+ GB free headroom** |

> MEMORY.md was wrong: YOLOE-11s uses 0.08 GB, not 8 GB. ALL models fit on GPU comfortably.

---

## Fix 1: Search bar at top of sidebar (`index.html`)
Move "Search Indexed Objects" panel above "Upload & Index Frame" panel in the sidebar.

## Fix 2: "unknown (47)" source group (`web_app.py`)
In `index_sources()`, change fallback from `"unknown"` to label `"Uploaded Images"` with `source_type = "uploaded_image"`.

## Fix 3: Live Events showing old session (`web_app.py`)
- Change `/live/events` to return `live_state["events"]` (in-memory) instead of reading from disk
- Clear events file on `/live/start`

## Fix 4: Dual live feed — raw + annotated (`web_app.py` + `index.html`)
**Will it slow the server?** No. Detection runs once per frame. Two feeds just serve two JPEG buffers — negligible overhead.

Implementation:
- Store both `latest_frame_raw` and `latest_frame_annotated` in `live_state`
- New endpoint `/live/feed_raw` serves the raw MJPEG stream
- Existing `/live/feed` serves annotated stream
- Frontend: show both side by side in the live feed container

## Fix 5: ALL models on GPU (`web_app.py`) — the big performance win
**Qwen2-VL-2B captioner → GPU (float16)**
- Change `device_map="cpu"` → `device_map="cuda"`, `torch_dtype=torch.float32` → `torch.float16`
- Caption time: **60-130s → ~2-5s** (30-60x speedup)

**PaddleOCR → GPU**
- Change `use_gpu=False` → `use_gpu=True`
- OCR time per crop: **~300ms → ~30-50ms** (6-10x speedup)

**Batch OpenCLIP embeddings**
- New function: collect all crops, preprocess, stack into batch, single `model.encode_image(batch)` call
- 10 objects: **~500ms (10 calls) → ~80ms (1 call)**

## Fix 6: Decouple live feed from indexing (`web_app.py`)
Even with GPU speedup, indexing still takes a few seconds. The live feed should stay smooth.
- Main loop: read → detect → annotate both frames → push to MJPEG → evaluate rules
- Background: submit `_index_live_frame()` to `ThreadPoolExecutor(max_workers=1)`
- Live feed stays at ~1-2 FPS, indexing runs async

## Fix 7: Enriched session summary (`web_app.py` + `index.html`)
- Backend: aggregate captions, tags, OCR texts from manifest frames into summary
- Frontend: display captions list, OCR findings, narrative, plus existing class distribution

---

## Implementation Order

### Phase A: GPU Performance (`web_app.py`)

**A.1 — Qwen2-VL-2B → GPU float16**
- `get_qwen_captioner()`: change `device_map="cpu"` → `device_map="cuda"`, `torch_dtype=torch.float32` → `torch.float16`
- Update `generate_caption()`: inputs `.to("cuda")` instead of `.to("cpu")`

**A.2 — PaddleOCR → GPU**
- `get_paddle_ocr()`: change `use_gpu=False` → `use_gpu=True`

**A.3 — Batch OpenCLIP embeddings**
- New `encode_image_embeddings_batch_openclip(pil_images)` function
- Update object loop in `index_frame()`: collect all crops, batch encode, then assign embeddings

### Phase B: Live Feed Architecture (`web_app.py` + `index.html`)

**B.1 — Dual feed backend**
- Add `latest_frame_raw` + lock to `live_state`
- In `_live_worker()`: store raw JPEG before annotation, store annotated JPEG after
- New `/live/feed_raw` endpoint (same pattern as `/live/feed`)

**B.2 — Decouple indexing from feed loop**
- Add `ThreadPoolExecutor(max_workers=1)` in `_live_worker()`
- Submit `_index_live_frame()` to executor instead of calling synchronously
- Shutdown executor on stop

**B.3 — Dual feed frontend**
- Show two `<img>` tags side by side: "Raw Feed" + "Detection Feed"
- Both in `#live-feed-container`

**B.4 — Fix live events (return in-memory only)**
- `/live/events` returns `live_state["events"]`
- `/live/start` calls `save_events([])`

### Phase C: Frontend Fixes (`index.html`)

**C.1 — Move search panel to top of sidebar**

**C.2 — Fix unknown source label (`web_app.py`)**

### Phase D: Enriched Summary (`web_app.py` + `index.html`)

**D.1 — Backend: aggregate VLM data in `/session_summary`**
- Collect non-empty captions from manifest frames
- Aggregate tags with frequency counts
- Collect OCR texts from Qdrant object payloads
- Build narrative summary string

**D.2 — Frontend: render rich summary modal**
- Add "Scene Descriptions" section (captions)
- Add "Text Detected" section (OCR)
- Add narrative at top

---

## Expected Performance After Changes

| Operation | Before | After | Speedup |
|-----------|--------|-------|---------|
| VLM Caption | 60-130s (CPU fp32) | ~2-5s (GPU fp16) | **30-60x** |
| OCR per crop | ~300ms (CPU) | ~30-50ms (GPU) | **6-10x** |
| 10 embeddings | ~500ms (10 GPU calls) | ~80ms (1 batch call) | **6x** |
| Full frame index | 60-130s | ~3-8s | **15-40x** |
| Live feed FPS | ~0.01 (frozen) | ~1-2 FPS | **100x+** |

## Files Modified
| File | Changes |
|------|---------|
| `web_app.py` | A.1-A.3: GPU perf; B.1-B.2, B.4: live feed + events; C.2: unknown fix; D.1: summary |
| `templates/index.html` | B.3: dual feed UI; C.1: sidebar reorder; D.2: rich summary |

## MEMORY.md Update
Correct the wrong GPU memory info: YOLOE-11s uses 0.08 GB not 8 GB. All models fit on GPU.
