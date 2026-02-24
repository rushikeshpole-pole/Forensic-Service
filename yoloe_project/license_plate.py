"""
License plate detection and OCR module.
Specialized detection for license plates with optimized OCR.
"""

import cv2
import numpy as np
from PIL import Image


class PlateDetector:
    """License plate detector and OCR engine."""

    def __init__(self, config):
        """
        Initialize plate detector.

        Args:
            config: Configuration dict with detector_model, ocr_engine, min_plate_width
        """
        self.config = config
        self.detector = None
        self.ocr = None
        self.min_plate_width = config.get("min_plate_width", 50)

        # Lazy load detector
        self._load_detector()

    def _load_detector(self):
        """Lazy load YOLO plate detector."""
        try:
            from ultralytics import YOLO
            model_name = self.config.get("detector_model", "yolov8n")
            self.detector = YOLO(f"{model_name}.pt")
            print(f"✓ Loaded plate detector: {model_name}")
        except Exception as e:
            print(f"✗ Failed to load plate detector: {e}")
            self.detector = None

    def _get_ocr(self):
        """Lazy load OCR engine."""
        if self.ocr is None:
            try:
                from paddleocr import PaddleOCR
                self.ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang='en',
                    show_log=False,
                    use_gpu=True
                )
                print("✓ Loaded PaddleOCR for license plates")
            except Exception as e:
                print(f"✗ Failed to load PaddleOCR: {e}")
                self.ocr = None
        return self.ocr

    def detect_plates(self, image, conf_threshold=0.25):
        """
        Detect license plate regions in image.

        Args:
            image: PIL Image or numpy array
            conf_threshold: Detection confidence threshold

        Returns:
            List of detected plate regions with bboxes
        """
        if self.detector is None:
            return []

        try:
            # Convert PIL to cv2 if needed
            if isinstance(image, Image.Image):
                image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

            results = self.detector.predict(
                source=image,
                save=False,
                verbose=False,
                conf=conf_threshold
            )

            plates = []
            for box in results[0].boxes:
                bbox = box.xyxy[0].tolist()
                confidence = float(box.conf[0])

                # Filter by minimum width
                width = bbox[2] - bbox[0]
                if width < self.min_plate_width:
                    continue

                plates.append({
                    "bbox": [int(b) for b in bbox],
                    "confidence": confidence
                })

            return plates

        except Exception as e:
            print(f"Plate detection error: {e}")
            return []

    def extract_text(self, crop, preprocess=True):
        """
        Extract text from license plate crop using OCR.

        Args:
            crop: PIL Image or numpy array of plate region
            preprocess: Whether to apply preprocessing

        Returns:
            Dict with text and confidence
        """
        ocr = self._get_ocr()
        if ocr is None:
            return {"text": "", "confidence": 0.0}

        try:
            # Convert PIL to cv2 if needed
            if isinstance(crop, Image.Image):
                crop = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)

            # Preprocess for better OCR
            if preprocess:
                crop = self._preprocess_plate(crop)

            # Run OCR
            result = ocr.ocr(crop, cls=True)

            if not result or not result[0]:
                return {"text": "", "confidence": 0.0}

            # Extract text and confidence
            texts = []
            confidences = []

            for line in result[0]:
                text = line[1][0]
                conf = line[1][1]
                texts.append(text)
                confidences.append(conf)

            # Combine results
            full_text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

            # Clean up plate text (remove spaces, special chars)
            clean_text = self._clean_plate_text(full_text)

            return {
                "text": clean_text,
                "raw_text": full_text,
                "confidence": avg_confidence
            }

        except Exception as e:
            print(f"Plate OCR error: {e}")
            return {"text": "", "confidence": 0.0}

    def _preprocess_plate(self, image):
        """
        Preprocess license plate image for better OCR.

        Args:
            image: numpy array (BGR)

        Returns:
            Preprocessed image
        """
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 11, 17, 17)

        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            filtered,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

        # Resize if too small
        h, w = thresh.shape
        if h < 50:
            scale = 50 / h
            thresh = cv2.resize(thresh, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        return thresh

    def _clean_plate_text(self, text):
        """
        Clean OCR text for license plate format.

        Args:
            text: Raw OCR text

        Returns:
            Cleaned text
        """
        # Remove spaces
        text = text.replace(" ", "")

        # Keep only alphanumeric characters
        text = "".join(c for c in text if c.isalnum())

        # Convert to uppercase
        text = text.upper()

        return text

    def detect_and_read(self, image, conf_threshold=0.25):
        """
        Detect plates and extract text in one call.

        Args:
            image: PIL Image or numpy array
            conf_threshold: Detection confidence threshold

        Returns:
            List of dicts with bbox, text, confidence
        """
        plates = self.detect_plates(image, conf_threshold)

        # Convert to numpy if needed
        if isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        results = []
        for plate in plates:
            # Extract crop
            bbox = plate["bbox"]
            x1, y1, x2, y2 = bbox
            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            # Run OCR
            ocr_result = self.extract_text(crop)

            results.append({
                "bbox": bbox,
                "text": ocr_result["text"],
                "raw_text": ocr_result.get("raw_text", ""),
                "detection_confidence": plate["confidence"],
                "ocr_confidence": ocr_result["confidence"]
            })

        return results
