from __future__ import annotations
import logging
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PayloadSchemaType,
)

logger = logging.getLogger(__name__)

FRAMES_COLLECTION = os.environ.get("FRAMES_COLLECTION", "frames")
PERSON_REID_COLLECTION = os.environ.get("PERSON_REID_COLLECTION", "person_reid")
VEHICLE_REID_COLLECTION = os.environ.get("VEHICLE_REID_COLLECTION", "vehicle_reid")

FRAME_DIM = 512    # CLIP ViT-B/32
REID_DIM = 512     # OSNet


def setup_collections(client: QdrantClient) -> None:
    """
    Create all Qdrant collections if they do not already exist.
    Also creates payload indexes on media_id and org_id for fast filtering.
    Safe to run multiple times (skips if already exists).
    """

    def _create_if_not_exists(name: str, vectors_config: dict) -> None:
        try:
            client.get_collection(name)
            logger.info(f"Collection '{name}' already exists -- skipping")
        except Exception:
            logger.info(f"Creating collection '{name}'...")
            client.create_collection(
                collection_name=name,
                vectors_config=vectors_config,
            )
            logger.info(f"Collection '{name}' created")

            # Create payload indexes for fast filtered search
            for field in ["media_id", "org_id"]:
                try:
                    client.create_payload_index(
                        collection_name=name,
                        field_name=field,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                    logger.info(f"  Index created: {name}.{field}")
                except Exception as e:
                    logger.warning(f"  Could not create index {name}.{field}: {e}")

    # frames collection -- named vector "clip"
    _create_if_not_exists(
        FRAMES_COLLECTION,
        vectors_config={
            "clip": VectorParams(size=FRAME_DIM, distance=Distance.COSINE)
        },
    )

    # person_reid collection -- named vector "reid"
    _create_if_not_exists(
        PERSON_REID_COLLECTION,
        vectors_config={
            "reid": VectorParams(size=REID_DIM, distance=Distance.COSINE)
        },
    )

    # vehicle_reid collection -- named vector "reid"
    _create_if_not_exists(
        VEHICLE_REID_COLLECTION,
        vectors_config={
            "reid": VectorParams(size=REID_DIM, distance=Distance.COSINE)
        },
    )

    logger.info("Qdrant collection setup complete")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    url = os.environ.get("QDRANT_URL", "http://localhost:6334")
    api_key = os.environ.get("QDRANT_API_KEY") or None
    client = QdrantClient(
        url=url,
        api_key=api_key if api_key else None,
    )
    setup_collections(client)
    print("Done.")
