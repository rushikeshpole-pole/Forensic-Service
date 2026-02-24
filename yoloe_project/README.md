# YOLOE Web Dashboard

Real-time object detection and segmentation using YOLOE with a web interface.

## Quick Start

```bash
# Install dependencies
pip install ultralytics flask opencv-python-headless numpy pillow psutil qdrant-client transformers

# Start server
python web_app.py

# Open browser
http://localhost:8000
```

## Features

- **Text Prompt** - Detect by class names (e.g., "person, car, dog")
- **Visual Prompt** - Detect by reference image
- **Prompt-Free** - Auto-detect from 4,585 classes
- **Detailed Metrics** - Timing, GPU usage, model info
- **Search & Index** - Index frames and search objects using CLIP + Qdrant

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md) for:
- System architecture
- API documentation
- Model details
- Troubleshooting
- Configuration options

## Project Structure

```
├── web_app.py              # Flask backend
├── templates/index.html    # Dashboard UI
├── yoloe-11s-seg.pt       # Text/Visual model
├── yoloe-11s-seg-pf.pt    # Prompt-free model
├── uploads/               # Uploaded images
├── detection_results/     # Output images
└── DOCUMENTATION.md       # Full documentation
```

## API Usage

```bash
# Text Prompt
curl -X POST -F "method=text" -F "classes=person,car" \
  -F "target_image=@image.jpg" http://localhost:8000/detect

# Visual Prompt
curl -X POST -F "method=visual" -F "class_name=person" \
  -F "target_image=@scene.jpg" -F "reference_image=@person.jpg" \
  http://localhost:8000/detect

# Prompt-Free
curl -X POST -F "method=prompt_free" \
  -F "target_image=@image.jpg" http://localhost:8000/detect

# Index a single frame
curl -X POST -F "frame_image=@frame.jpg" \
  http://localhost:8000/index_frame

# Text search
curl -X POST -H "Content-Type: application/json" \
  -d '{"query":"person with yellow vest"}' \
  http://localhost:8000/search_text

# Image search
curl -X POST -F "query_image=@crop.jpg" \
  http://localhost:8000/search_image
```

## Requirements

- Python 3.10+
- NVIDIA GPU (recommended)
- 8GB+ RAM
