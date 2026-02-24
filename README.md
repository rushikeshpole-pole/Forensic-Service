# Open-World Video Search & Live Alert System

**YOLOE + Grounding DINO + Qwen3-VL + PaddleOCR + ByteTrack**

## System Overview

A comprehensive two-phase system for video search and live alerting:

### Phase 1: Offline Gallery Indexing
- Extract frames from 3+ hours of video
- Prompt-free YOLOE detection
- Grounding DINO verification for precision
- Dual-stage embeddings (OpenCLIP + Qwen3-VL)
- PaddleOCR for text recognition
- Scene captioning with Qwen3-VL
- Searchable vector database

### Phase 2: Live Stream Rules Engine
- RTSP/RTMP stream processing
- Real-time detection + tracking (ByteTrack)
- Rule-based alerting system
- Event logging with frame references

## Features

- ✅ Multimodal search (text + image + hybrid)
- ✅ OCR queries (license plates, signage)
- ✅ Spatial filters (zones, proximity)
- ✅ Temporal filters (stationary objects, time ranges)
- ✅ Multi-object queries (person + ladder)
- ✅ Negative search (frames without people)
- ✅ Live stream alerts

## Build & Run

### Option 1: Docker Build (takes 15-30 minutes)

```bash
cd /home/deair/multimodal_detection
docker build -t multimodal_detection:1.0 .
```

### Option 2: Docker Compose (recommended)

```bash
docker-compose up -d
```

### Run Container

```bash
# Interactive mode with GPU
docker run --gpus all -it --rm \
  -v $(pwd)/workspace:/workspace \
  -v $(pwd)/data:/workspace/data \
  -p 8000:8000 -p 8080:8080 -p 8888:8888 -p 6333:6333 \
  --name multimodal_container \
  multimodal_detection:1.0
```

### Test GPU Access

```bash
docker exec -it multimodal_container python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
```

## API Endpoints

### Indexing APIs
- `POST /index_video` - Index video file
- `GET /index_job/:id` - Check indexing progress
- `POST /index_frame` - Index single frame

### Search APIs
- `POST /search_text` - Text-based search
- `POST /search_image` - Image-based search
- `POST /search_hybrid` - Combined text + image search
- `GET /object/:id` - Object details
- `GET /frame/:id` - Frame details

### Live Stream APIs
- `POST /live/start` - Start stream processing
- `POST /live/stop` - Stop stream
- `GET /live/events` - Get recent events

## Project Structure

```
/workspace
├── src/                      # Source code
│   ├── indexing/            # Video indexing pipeline
│   ├── detection/           # Detection models (YOLOE, DINO)
│   ├── embeddings/          # OpenCLIP + Qwen3-VL
│   ├── ocr/                 # PaddleOCR pipeline
│   ├── tracking/            # ByteTrack
│   ├── search/              # Search engine
│   ├── live/                # Live stream processing
│   └── api/                 # Flask/FastAPI endpoints
├── data/
│   ├── videos/              # Input videos
│   ├── frames/              # Extracted frames
│   ├── crops/               # Object crops
│   └── thumbnails/          # Frame thumbnails
├── models/                   # Model weights
├── vector_db/               # Qdrant storage
├── metadata/                # Object/frame metadata
├── outputs/                 # Results
└── logs/                    # Application logs
```

## Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| Detection | YOLOE-11s-seg-pf | Prompt-free object detection |
| Verification | Grounding DINO | Precision verification |
| Embeddings (Stage 1) | OpenCLIP | Fast recall |
| Embeddings (Stage 2) | Qwen3-VL | Precision reranking |
| OCR | PaddleOCR | Text recognition |
| Tracking | ByteTrack | Multi-frame tracking |
| Scene Understanding | Qwen3-VL | Captioning + attributes |

## Test Scenarios

1. Index 3 hours of video (10,800 frames at 1 FPS)
2. Text search: "person in hi-vis vest"
3. Image search: reference ladder → find all ladders
4. OCR search: "DANGER" sign
5. License plate query
6. Multi-object: person + ladder in same frame
7. Negative search: frames without people
8. Temporal: objects stationary > 60 seconds
9. Live alert: vehicle in restricted zone
10. Spatial: objects near gate

## Configuration

Edit `config.yaml`:

```yaml
indexing:
  fps: 1  # Frames per second
  confidence: 0.25

detection:
  yoloe_model: "yoloe-11s-seg-pf.pt"
  dino_model: "IDEA-Research/grounding-dino-base"

embeddings:
  clip_model: "ViT-B-32"
  qwen_model: "Qwen/Qwen-VL-Chat"

ocr:
  languages: ["en", "ch"]

tracking:
  max_age: 30
  min_hits: 3

vector_db:
  host: "localhost"
  port: 6333
  collection_objects: "objects"
  collection_frames: "frames"
```

## Performance Notes

- **Indexing**: ~3-5 seconds per frame (detection + OCR + embedding)
- **Search**: <1 second for text/image queries
- **Live stream**: Processes 1-2 FPS reliably
- **Storage**: ~100MB per 1000 frames (crops + thumbnails + metadata)

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size or use smaller models
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

### Slow PaddleOCR
```bash
# Use CPU for OCR if needed
export USE_GPU=False
```

### Qdrant Connection Issues
```bash
# Check Qdrant is running
docker ps | grep qdrant
curl http://localhost:6333/health
```

## License

This project is for the FlytBase AI Hackathon.
