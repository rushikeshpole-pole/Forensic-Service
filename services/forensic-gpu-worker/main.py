from __future__ import annotations
import logging
import os
import sys

from dotenv import load_dotenv

# Load .env BEFORE importing anything that reads os.environ
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def main() -> None:
    # Validate required env vars
    required = ["RABBITMQ_URL", "REDIS_URL", "MONGODB_URL", "QDRANT_URL"]
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        logger.error(f"Missing required environment variables: {missing}")
        sys.exit(1)

    logger.info("=== Forensic GPU Worker starting ===")

    # Initialize storage clients
    from storage.redis_client import RedisClient
    from storage.mongodb_client import MongoDBClient
    from storage.qdrant_client import QdrantStorageClient

    logger.info("Initializing storage clients...")
    redis_client = RedisClient()
    mongodb_client = MongoDBClient()
    qdrant_client = QdrantStorageClient()

    # Health checks
    if not redis_client.ping():
        logger.warning("Redis ping failed -- continuing anyway (non-fatal)")
    if not mongodb_client.ping():
        logger.warning("MongoDB ping failed -- continuing anyway (non-fatal)")

    # Ensure Qdrant collections exist
    logger.info("Setting up Qdrant collections...")
    from setup_qdrant import setup_collections
    setup_collections(qdrant_client._client)

    # Load all GPU models
    logger.info("Loading GPU models...")
    from models.model_manager import ModelManager
    models = ModelManager()
    models.load_all(redis_client=redis_client)

    # Start RabbitMQ worker
    logger.info("Starting RabbitMQ worker...")
    from worker import ForensicWorker
    worker = ForensicWorker(
        models=models,
        qdrant=qdrant_client,
        mongodb=mongodb_client,
        redis_client=redis_client,
    )

    logger.info("=== Forensic GPU Worker ready ===")
    worker.run()  # blocks until KeyboardInterrupt or stop()


if __name__ == "__main__":
    main()
