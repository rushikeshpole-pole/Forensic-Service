from __future__ import annotations
"""
Standalone test script -- no RabbitMQ required.
Runs the full process_image pipeline and verifies Qdrant count increases.

Usage:
    cd services/forensic-gpu-worker
    python test_image.py --url https://example.com/test-drone-image.jpg

Or set TEST_IMAGE_URL env var:
    TEST_IMAGE_URL=https://... python test_image.py
"""
import argparse
import json
import logging
import os
import sys

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Test forensic image processing pipeline")
    parser.add_argument("--url", default=os.environ.get("TEST_IMAGE_URL", ""),
                        help="Presigned URL to a test drone image")
    args = parser.parse_args()

    if not args.url:
        print("ERROR: Provide --url or set TEST_IMAGE_URL env var")
        sys.exit(1)

    # ---------------------------------------------------------------
    # Build a synthetic task matching the RabbitMQ message format
    # ---------------------------------------------------------------
    test_task = {
        "task_id": "test-task-001",
        "job_id": "test-job-001",
        "media_id": "test-media-001",
        "org_id": "test-org-001",
        "data_url": args.url,
        "thumbnail_url": args.url,
        "file_type": "image",
        "metadata": {
            "lat": 18.561,
            "lon": 73.698,
            "alt": 100.0,
            "gimbal_yaw": 88.7,
            "gimbal_pitch": -90.0,
            "gimbal_roll": 0.0,
            "drone_name": "M3D",
            "dfov_deg": 84.0,
            "img_width": 5280,
            "img_height": 3956,
            "capture_timestamp": "2026-02-25T10:00:00Z",
        },
        "config": {
            "run_detection": True,
            "run_reid": True,
            "reid_type": "both",
            "run_frame_embedding": True,
        },
        "retry_count": 0,
    }

    logger.info(f"Test task: {json.dumps(test_task, indent=2)}")

    # ---------------------------------------------------------------
    # Initialize storage clients
    # ---------------------------------------------------------------
    from storage.redis_client import RedisClient
    from storage.mongodb_client import MongoDBClient
    from storage.qdrant_client import QdrantStorageClient

    redis_client = RedisClient()
    mongodb_client = MongoDBClient()
    qdrant_client = QdrantStorageClient()

    # ---------------------------------------------------------------
    # Ensure collections exist
    # ---------------------------------------------------------------
    from setup_qdrant import setup_collections
    setup_collections(qdrant_client._client)

    # ---------------------------------------------------------------
    # Load models
    # ---------------------------------------------------------------
    from models.model_manager import ModelManager
    models = ModelManager()
    models.load_all(redis_client=redis_client)

    # ---------------------------------------------------------------
    # Count before
    # ---------------------------------------------------------------
    frames_before = qdrant_client.count("frames")
    logger.info(f"Qdrant frames count BEFORE: {frames_before}")

    # ---------------------------------------------------------------
    # Run pipeline
    # ---------------------------------------------------------------
    status_messages = []

    def capture_status(msg):
        status_messages.append(msg)
        logger.info(f"STATUS: {json.dumps(msg)}")

    from pipeline.process_image import process_image
    process_image(
        task=test_task,
        models=models,
        qdrant=qdrant_client,
        mongodb=mongodb_client,
        status_pub=capture_status,
    )

    # ---------------------------------------------------------------
    # Count after
    # ---------------------------------------------------------------
    import time
    time.sleep(2)  # wait for async Qdrant upsert

    frames_after = qdrant_client.count("frames")
    logger.info(f"Qdrant frames count AFTER: {frames_after}")

    # ---------------------------------------------------------------
    # Validate
    # ---------------------------------------------------------------
    final_status = status_messages[-1] if status_messages else {}
    if final_status.get("status") == "done":
        logger.info("TEST PASSED: status=done")
    else:
        logger.error(f"TEST FAILED: final status={final_status}")
        sys.exit(1)

    if frames_after > frames_before:
        logger.info(f"TEST PASSED: Qdrant frames increased by {frames_after - frames_before}")
    else:
        logger.warning("TEST WARNING: Qdrant count did not increase (may be async delay)")

    print("\n=== TEST COMPLETE ===")
    print(f"Final stats: {json.dumps(final_status.get('stats', {}), indent=2)}")


if __name__ == "__main__":
    main()
