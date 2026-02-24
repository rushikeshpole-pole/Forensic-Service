# Open-World Video Search & Live Alert System
# YOLOE + DINO + Qwen3-VL + PaddleOCR + ByteTrack
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    ffmpeg \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

# Upgrade pip
RUN pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 support
RUN pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# Install core CV and ML libraries
RUN pip install \
    numpy>=1.24.0 \
    opencv-python-headless>=4.8.0 \
    pillow>=10.0.0 \
    scipy \
    scikit-image \
    imageio \
    imageio-ffmpeg

# Install Ultralytics YOLOE
RUN pip install ultralytics>=8.4.0

# Install Grounding DINO dependencies
RUN pip install \
    transformers>=4.40.0 \
    accelerate \
    timm \
    einops \
    supervision \
    groundingdino-py

# Install OpenCLIP for embeddings
RUN pip install open-clip-torch

# Install Qwen VL dependencies
RUN pip install \
    qwen-vl-utils \
    tiktoken \
    transformers-stream-generator

# Install PaddleOCR
RUN pip install \
    paddlepaddle-gpu \
    paddleocr

# Install ByteTrack for object tracking
RUN pip install \
    lap \
    cython-bbox \
    filterpy

# Install vector database (Qdrant)
RUN pip install qdrant-client

# Install web frameworks
RUN pip install \
    flask>=3.0.0 \
    flask-cors \
    fastapi>=0.104.0 \
    uvicorn[standard] \
    python-multipart \
    websockets

# Install video processing
RUN pip install \
    av \
    decord

# Install utilities
RUN pip install \
    requests \
    tqdm \
    psutil \
    pyyaml \
    python-dotenv \
    aiofiles \
    redis

# Install development tools
RUN pip install \
    jupyter \
    notebook \
    ipywidgets

# Set working directory
WORKDIR /workspace

# Create project structure
RUN mkdir -p \
    /workspace/models \
    /workspace/data/videos \
    /workspace/data/frames \
    /workspace/data/crops \
    /workspace/data/thumbnails \
    /workspace/outputs \
    /workspace/vector_db \
    /workspace/metadata \
    /workspace/logs \
    /workspace/src

# Expose ports
# 8000: Flask/FastAPI
# 8080: Alternative web service
# 8888: Jupyter
# 6333: Qdrant
EXPOSE 8000 8080 8888 6333

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["/bin/bash"]
