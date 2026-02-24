from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.dml.color import RGBColor
import os

# Create presentation
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

def add_title_slide(prs, title, subtitle):
    """Add a title slide"""
    slide_layout = prs.slide_layouts[6]  # Blank
    slide = prs.slides.add_slide(slide_layout)
    
    # Background shape
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(20, 20, 40)
    bg.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(12.333), Inches(1.5))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(54)
    p.font.bold = True
    p.font.color.rgb = RGBColor(124, 58, 237)  # Purple
    p.alignment = PP_ALIGN.CENTER
    
    # Subtitle
    sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(4.2), Inches(12.333), Inches(1))
    tf = sub_box.text_frame
    p = tf.paragraphs[0]
    p.text = subtitle
    p.font.size = Pt(28)
    p.font.color.rgb = RGBColor(0, 212, 255)  # Cyan
    p.alignment = PP_ALIGN.CENTER
    
    return slide

def add_content_slide(prs, title, bullets, notes=""):
    """Add a content slide with bullets"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(15, 15, 30)
    bg.line.fill.background()
    
    # Title bar
    title_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(1.2))
    title_bar.fill.solid()
    title_bar.fill.fore_color.rgb = RGBColor(124, 58, 237)
    title_bar.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    
    # Content
    content_box = slide.shapes.add_textbox(Inches(0.7), Inches(1.6), Inches(12), Inches(5.5))
    tf = content_box.text_frame
    tf.word_wrap = True
    
    for i, bullet in enumerate(bullets):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        
        p.text = f"● {bullet}"
        p.font.size = Pt(22)
        p.font.color.rgb = RGBColor(240, 240, 240)
        p.space_before = Pt(12)
        p.level = 0
    
    if notes:
        slide.notes_slide.notes_text_frame.text = notes
    
    return slide

def add_two_column_slide(prs, title, left_title, left_items, right_title, right_items):
    """Add a two-column slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(15, 15, 30)
    bg.line.fill.background()
    
    # Title bar
    title_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(1.2))
    title_bar.fill.solid()
    title_bar.fill.fore_color.rgb = RGBColor(124, 58, 237)
    title_bar.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    
    # Left column title
    left_title_box = slide.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(5.8), Inches(0.6))
    tf = left_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = left_title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0, 212, 255)
    
    # Left column content
    left_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.2), Inches(5.8), Inches(5))
    tf = left_box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(left_items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"● {item}"
        p.font.size = Pt(18)
        p.font.color.rgb = RGBColor(220, 220, 220)
        p.space_before = Pt(8)
    
    # Right column title
    right_title_box = slide.shapes.add_textbox(Inches(6.8), Inches(1.5), Inches(5.8), Inches(0.6))
    tf = right_title_box.text_frame
    p = tf.paragraphs[0]
    p.text = right_title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0, 212, 255)
    
    # Right column content
    right_box = slide.shapes.add_textbox(Inches(6.8), Inches(2.2), Inches(5.8), Inches(5))
    tf = right_box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(right_items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = f"● {item}"
        p.font.size = Pt(18)
        p.font.color.rgb = RGBColor(220, 220, 220)
        p.space_before = Pt(8)
    
    return slide

def add_architecture_slide(prs):
    """Add architecture diagram slide"""
    slide_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(slide_layout)
    
    # Background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, prs.slide_height)
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(15, 15, 30)
    bg.line.fill.background()
    
    # Title bar
    title_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), prs.slide_width, Inches(1.2))
    title_bar.fill.solid()
    title_bar.fill.fore_color.rgb = RGBColor(124, 58, 237)
    title_bar.line.fill.background()
    
    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.25), Inches(12.333), Inches(0.8))
    tf = title_box.text_frame
    p = tf.paragraphs[0]
    p.text = "System Architecture"
    p.font.size = Pt(36)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    
    # Architecture boxes
    # Client
    client = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(1.8), Inches(12.333), Inches(1))
    client.fill.solid()
    client.fill.fore_color.rgb = RGBColor(0, 150, 200)
    client.line.color.rgb = RGBColor(0, 212, 255)
    client.line.width = Pt(2)
    
    client_text = slide.shapes.add_textbox(Inches(0.5), Inches(2.05), Inches(12.333), Inches(0.5))
    tf = client_text.text_frame
    p = tf.paragraphs[0]
    p.text = "CLIENT (Browser) - Dashboard UI with 7 Tabs, Leaflet.js Maps, MJPEG Feeds"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    
    # Arrow
    arrow = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(6.166), Inches(2.9), Inches(1), Inches(0.5))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = RGBColor(100, 100, 100)
    arrow.line.fill.background()
    
    # Backend
    backend = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(3.5), Inches(12.333), Inches(1.5))
    backend.fill.solid()
    backend.fill.fore_color.rgb = RGBColor(80, 50, 150)
    backend.line.color.rgb = RGBColor(124, 58, 237)
    backend.line.width = Pt(2)
    
    backend_text = slide.shapes.add_textbox(Inches(0.5), Inches(3.7), Inches(12.333), Inches(1.1))
    tf = backend_text.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "BACKEND (Flask + Threading)"
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    
    p = tf.add_paragraph()
    p.text = "Detection | Indexing | Search | Live Stream | Visual Search | Georeferencing | 58 API Endpoints"
    p.font.size = Pt(14)
    p.font.color.rgb = RGBColor(200, 200, 200)
    p.alignment = PP_ALIGN.CENTER
    
    # Arrow
    arrow2 = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(6.166), Inches(5.1), Inches(1), Inches(0.5))
    arrow2.fill.solid()
    arrow2.fill.fore_color.rgb = RGBColor(100, 100, 100)
    arrow2.line.fill.background()
    
    # Models
    models = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(5.7), Inches(4), Inches(1.3))
    models.fill.solid()
    models.fill.fore_color.rgb = RGBColor(50, 100, 50)
    models.line.color.rgb = RGBColor(100, 200, 100)
    models.line.width = Pt(2)
    
    models_text = slide.shapes.add_textbox(Inches(0.5), Inches(5.9), Inches(4), Inches(1))
    tf = models_text.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "AI Models"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    
    p = tf.add_paragraph()
    p.text = "YOLOE | Qwen3-VL | DINOv2 | Qwen2-VL"
    p.font.size = Pt(12)
    p.font.color.rgb = RGBColor(200, 255, 200)
    p.alignment = PP_ALIGN.CENTER
    
    # Database
    db = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(4.8), Inches(5.7), Inches(4), Inches(1.3))
    db.fill.solid()
    db.fill.fore_color.rgb = RGBColor(150, 80, 50)
    db.line.color.rgb = RGBColor(255, 150, 100)
    db.line.width = Pt(2)
    
    db_text = slide.shapes.add_textbox(Inches(4.8), Inches(5.9), Inches(4), Inches(1))
    tf = db_text.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Vector Database"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    
    p = tf.add_paragraph()
    p.text = "Qdrant - yoloe_frames + yoloe_objects"
    p.font.size = Pt(12)
    p.font.color.rgb = RGBColor(255, 220, 200)
    p.alignment = PP_ALIGN.CENTER
    
    # GPU
    gpu = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.1), Inches(5.7), Inches(3.733), Inches(1.3))
    gpu.fill.solid()
    gpu.fill.fore_color.rgb = RGBColor(150, 50, 80)
    gpu.line.color.rgb = RGBColor(255, 100, 150)
    gpu.line.width = Pt(2)
    
    gpu_text = slide.shapes.add_textbox(Inches(9.1), Inches(5.9), Inches(3.733), Inches(1))
    tf = gpu_text.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "GPU (CUDA)"
    p.font.size = Pt(16)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p.alignment = PP_ALIGN.CENTER
    
    p = tf.add_paragraph()
    p.text = "RTX A2000 12GB | ~8.5GB Used"
    p.font.size = Pt(12)
    p.font.color.rgb = RGBColor(255, 200, 220)
    p.alignment = PP_ALIGN.CENTER
    
    return slide

# ===== CREATE SLIDES =====

# Slide 1: Title
add_title_slide(prs, "YOLOE Multi-Modal Detection Platform", "Real-Time Object Detection, Semantic Search & Video Analytics")

# Slide 2: Project Overview
add_content_slide(prs, "Project Overview", [
    "Comprehensive Flask-based web application for real-time object detection",
    "Combines multiple AI models: YOLOE, Qwen3-VL, DINOv2, Qwen2-VL, PaddleOCR",
    "58 API endpoints for detection, indexing, search, and live streaming",
    "Unified dashboard with 7 feature tabs and real-time MJPEG feeds",
    "Supports text-prompted, visual-prompted, and prompt-free detection",
    "Built for drone imagery analysis with georeferencing capabilities"
])

# Slide 3: Key Capabilities
add_two_column_slide(prs, "Key Capabilities",
    "Detection & Analysis",
    [
        "Object Detection - Text, Visual, Prompt-Free (4,585 classes)",
        "Video Indexing - Automatic frame sampling and embedding",
        "Semantic Search - Text-to-image and image-to-image",
        "Live Stream Processing - RTSP/webcam with real-time detection",
        "Visual Search (Re-ID) - Find objects across videos"
    ],
    "Advanced Features",
    [
        "Georeferencing - Pixel-to-GPS for 9 DJI drone models",
        "Auto-Captioning - Scene descriptions via Qwen2-VL",
        "OCR - Text extraction with PaddleOCR",
        "Object Tracking - ByteTrack multi-object tracking",
        "Rules Engine - Real-time event detection",
        "License Plate Detection - Automatic plate recognition"
    ]
)

# Slide 4: Technology Stack
add_two_column_slide(prs, "Technology Stack",
    "Core Technologies",
    [
        "Python 3.10+ with Flask backend",
        "PyTorch + Ultralytics for ML",
        "Transformers 5.1.0 for VLMs",
        "Qdrant vector database (embedded)",
        "CUDA for GPU acceleration"
    ],
    "AI Models",
    [
        "YOLOE-11S - Detection (13.7M params)",
        "Qwen3-VL-Embedding-2B - 2048-dim embeddings",
        "DINOv2-base - 768-dim visual search",
        "Qwen2-VL-2B - Scene captioning",
        "PaddleOCR - Text recognition"
    ]
)

# Slide 5: Architecture
add_architecture_slide(prs)

# Slide 6: Detection Methods
add_content_slide(prs, "Object Detection - 3 Methods", [
    "Text Prompt: User provides class names (e.g., 'person, car, dog')",
    "   → CLIP text encoder → YOLOE detects matching objects",
    "Visual Prompt: User uploads reference image of target object",
    "   → SAVPE visual encoding → One-shot novel object detection",
    "Prompt-Free: Automatic detection using 4,585 built-in classes",
    "   → No user input required → Maximum detection coverage",
    "All methods return bounding boxes, masks, class labels, and confidence scores"
])

# Slide 7: Semantic Search
add_content_slide(prs, "Semantic Search Capabilities", [
    "Frame-Level Search: Search across indexed video frames",
    "   → Text Search: Natural language queries (e.g., 'person with yellow vest')",
    "   → Image Search: Find similar frames using image queries",
    "   → Hybrid Search: Combine text + image for better results",
    "Object-Level Search: Visual similarity matching on object crops",
    "License Plate Search: Find vehicles by plate number",
    "Advanced Filters: Confidence thresholds, class filters, time ranges, geo-fencing"
])

# Slide 8: Live Stream & Visual Search
add_two_column_slide(prs, "Live Stream & Visual Search",
    "Live Stream Processing",
    [
        "Two-thread architecture (reader + detector)",
        "Real-time MJPEG feed with annotations",
        "Automatic indexing of detected frames",
        "Rules engine for event detection",
        "Support for RTSP, webcam, video files"
    ],
    "Visual Search (Re-Identification)",
    [
        "Upload reference image of target",
        "Scan video/stream for matches",
        "DINOv2 embedding comparison",
        "Green boxes = matches, Red = non-matches",
        "Similarity threshold adjustable (default 0.70)"
    ]
)

# Slide 9: Georeferencing
add_content_slide(prs, "Georeferencing for Drone Imagery", [
    "Convert pixel coordinates to GPS lat/lon coordinates",
    "Supports 9 DJI drone camera models (Matrice 3D, 4TD, 30T, 350 RTK)",
    "Pinhole camera model with ZYX Euler rotations",
    "Coordinate chain: Camera → Gimbal → Body → NED → ENU → WGS84",
    "Telemetry input: GPS, altitude, attitude angles, gimbal angles",
    "Click-to-Google-Maps: Click any pixel to get GPS coordinates",
    "Frame footprint: Calculate ground coverage polygon"
])

# Slide 10: Vector Database
add_content_slide(prs, "Vector Database (Qdrant)", [
    "Two collections: yoloe_frames (2048-dim) and yoloe_objects (2048-dim)",
    "yoloe_frames stores: frame embeddings, annotations, captions, telemetry",
    "yoloe_objects stores: object crop embeddings, class labels, geo-coordinates",
    "Cosine similarity for semantic search",
    "Embedded Qdrant (local mode) - no external database required",
    "SHA-256 deduplication prevents re-indexing identical frames",
    "Payloads include: detected_objects, OCR texts, license plates, timestamps"
])

# Slide 11: Performance Metrics
add_two_column_slide(prs, "Performance & Resources",
    "GPU Memory Usage (~8.5GB / 12GB)",
    [
        "YOLOE-11S: ~0.5GB",
        "Qwen3-VL-Embedding-2B: ~4GB",
        "Qwen2-VL-2B Captioner: ~4GB",
        "DINOv2-base: ~0.35GB",
        "PaddleOCR: ~0.2GB"
    ],
    "System Requirements",
    [
        "Python 3.10+",
        "NVIDIA GPU with CUDA (12GB+ VRAM recommended)",
        "16GB+ system RAM",
        "~10GB disk space for models + data",
        "Thread-safe GPU operations with _gpu_lock"
    ]
)

# Slide 12: API Overview
add_content_slide(prs, "API Endpoints (58 Total)", [
    "Core: /health, /api/config - Health checks and configuration",
    "Detection: /detect - Text/visual/prompt-free detection",
    "Indexing: /index_frame, /index_video - Frame and video indexing",
    "Search: /search_text, /search_image, /search_objects - Semantic search",
    "Live: /live/start, /live/feed, /live/events - Stream processing",
    "Visual Search: /visual_search/start, /visual_search/matches - Re-ID",
    "Geo: /pixel_to_latlon - Coordinate conversion",
    "Benchmark: 14 routes under /benchmark for model evaluation"
])

# Slide 13: Use Cases
add_content_slide(prs, "Target Use Cases", [
    "Drone surveillance and monitoring - Automated object detection in aerial imagery",
    "Security and surveillance - Real-time threat detection from CCTV streams",
    "Search and rescue - Visual search for missing persons across video footage",
    "Traffic monitoring - Vehicle detection, license plate recognition, flow analysis",
    "Industrial inspection - Automated defect detection and equipment monitoring",
    "Smart city analytics - Crowd counting, event detection, urban planning data",
    "Forensic video analysis - Fast object search across hours of surveillance video"
])

# Slide 14: Thank You
add_title_slide(prs, "Thank You", "YOLOE Multi-Modal Detection Platform")

# Save presentation
output_path = "/home/deair/multimodal_detection/yoloe_project/YOLOE_Project_Presentation.pptx"
prs.save(output_path)

print(f"✓ Presentation created successfully!")
print(f"✓ Location: {output_path}")
print(f"✓ Total slides: {len(prs.slides)}")
