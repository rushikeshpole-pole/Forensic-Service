#!/usr/bin/env python3
"""
Cleanup utility for YOLOE detection system.
Safely clears indexed data while preserving models and configuration.
"""

import os
import shutil
import json
from pathlib import Path


def cleanup_index(base_path="/workspace/multimodal_detection/yoloe_project"):
    """
    Safe cleanup preserving models and config.

    Clears:
    - Qdrant collections (objects, frames)
    - index_data/* (frames, frames_annotated, frames_thumb, frames_annotated_thumb,
                     crops, crops_thumb, videos, vector_db)
    - Manifests (index_manifest.json, index_jobs.json, live_events.json)
    - uploads/ temp files
    - detection_results/

    Preserves:
    - models/
    - config.yaml
    - templates/
    - All code files
    """
    base_path = Path(base_path)
    stats = {
        "collections_deleted": [],
        "directories_cleared": [],
        "files_reset": [],
        "errors": []
    }

    # 1. Clear Qdrant collections
    try:
        from qdrant_client import QdrantClient
        vector_db_path = base_path / "index_data" / "vector_db"
        if vector_db_path.exists():
            qdrant_client = QdrantClient(path=str(vector_db_path))
            collections = qdrant_client.get_collections().collections
            for collection in collections:
                collection_name = collection.name
                try:
                    qdrant_client.delete_collection(collection_name)
                    stats["collections_deleted"].append(collection_name)
                    print(f"  Deleted Qdrant collection: {collection_name}")
                except Exception as e:
                    stats["errors"].append(f"Failed to delete collection {collection_name}: {str(e)}")
            try:
                qdrant_client.close()
            except Exception:
                pass
    except Exception as e:
        stats["errors"].append(f"Failed to connect to Qdrant: {str(e)}")

    # 2. Clear index_data subdirectories (ALL of them)
    index_data_path = base_path / "index_data"
    subdirs = [
        "frames", "frames_annotated", "frames_thumb", "frames_annotated_thumb",
        "crops", "crops_thumb", "videos", "vector_db"
    ]
    for subdir in subdirs:
        subdir_path = index_data_path / subdir
        if subdir_path.exists():
            try:
                shutil.rmtree(subdir_path)
                subdir_path.mkdir(parents=True, exist_ok=True)
                stats["directories_cleared"].append(str(subdir))
            except Exception as e:
                stats["errors"].append(f"Failed to clear {subdir}: {str(e)}")
        else:
            subdir_path.mkdir(parents=True, exist_ok=True)

    # 3. Reset manifest files (at correct index_data/ path)
    manifest_files = {
        "index_manifest.json": {"frames": [], "videos": [], "objects_indexed": 0, "class_counts": {}, "sessions": []},
        "index_jobs.json": {},
        "live_events.json": []
    }
    for manifest_file, default_content in manifest_files.items():
        manifest_path = index_data_path / manifest_file
        try:
            with open(manifest_path, 'w') as f:
                json.dump(default_content, f, indent=2)
            stats["files_reset"].append(manifest_file)
        except Exception as e:
            stats["errors"].append(f"Failed to reset {manifest_file}: {str(e)}")

    # 4. Clear uploads/ temp files
    uploads_path = base_path / "uploads"
    if uploads_path.exists():
        try:
            shutil.rmtree(uploads_path)
            uploads_path.mkdir(parents=True, exist_ok=True)
            stats["directories_cleared"].append("uploads")
        except Exception as e:
            stats["errors"].append(f"Failed to clear uploads: {str(e)}")

    # 5. Clear detection_results/
    results_path = base_path / "detection_results"
    if results_path.exists():
        try:
            shutil.rmtree(results_path)
            results_path.mkdir(parents=True, exist_ok=True)
            stats["directories_cleared"].append("detection_results")
        except Exception as e:
            stats["errors"].append(f"Failed to clear detection_results: {str(e)}")

    # Summary
    print(f"Cleanup: {len(stats['collections_deleted'])} collections, "
          f"{len(stats['directories_cleared'])} dirs, "
          f"{len(stats['files_reset'])} manifests, "
          f"{len(stats['errors'])} errors")

    return stats


if __name__ == "__main__":
    print("Starting YOLOE Index Cleanup...")
    print("This will delete all indexed data but preserve models and config.\n")

    response = input("Are you sure you want to proceed? (yes/no): ")
    if response.lower() == 'yes':
        cleanup_index()
    else:
        print("Cleanup cancelled.")
