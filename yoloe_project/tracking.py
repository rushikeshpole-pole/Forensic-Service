"""
ByteTrack multi-object tracking integration.
Maintains track history across frames for temporal analysis.
"""

import numpy as np
from collections import deque
from types import SimpleNamespace


class TrackingState:
    """Maintains track history per video/stream."""

    def __init__(self, track_buffer=30, track_thresh=0.5, match_thresh=0.8):
        self.tracks = {}  # {track_id: track_info}
        self.track_buffer = track_buffer
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.next_track_id = 1
        self.frame_count = 0

        # Use ultralytics built-in ByteTrack
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker
            args = SimpleNamespace(
                track_high_thresh=track_thresh,
                track_low_thresh=max(0.1, track_thresh - 0.3),
                new_track_thresh=track_thresh,
                match_thresh=match_thresh,
                fuse_score=True,
                track_buffer=track_buffer,
            )
            self.tracker = BYTETracker(args, frame_rate=30)
            self.use_ultralytics = True
        except Exception as e:
            print(f"Warning: ByteTrack init failed ({e}), using simple IoU tracking")
            self.tracker = None
            self.use_ultralytics = False

    def update(self, detections, frame_idx):
        """
        Update tracks with new detections.

        Args:
            detections: List of dicts with 'bbox' [x1,y1,x2,y2], 'confidence', 'class'
            frame_idx: Current frame index

        Returns:
            List of (detection, track_id_str) tuples
        """
        self.frame_count = frame_idx
        if not detections:
            return []

        if self.use_ultralytics and self.tracker:
            return self._update_ultralytics(detections, frame_idx)
        return self._update_simple(detections, frame_idx)

    def _update_ultralytics(self, detections, frame_idx):
        """Update using ultralytics BYTETracker."""
        # Build a Results-like object the tracker expects
        results_obj = _DetectionResults(detections)

        online_targets = self.tracker.update(results_obj)

        # online_targets is ndarray Nx5 [x1,y1,x2,y2,track_id] or list of STrack
        # Map tracker output back to input detections via IoU matching
        tracked_bboxes = []
        tracked_ids = []
        if hasattr(online_targets, '__len__') and len(online_targets) > 0:
            if hasattr(online_targets[0], 'xyxy'):
                # List of STrack objects
                for t in online_targets:
                    tracked_bboxes.append(t.xyxy.flatten().tolist())
                    tracked_ids.append(int(t.track_id))
            elif isinstance(online_targets, np.ndarray) and online_targets.ndim == 2:
                for row in online_targets:
                    tracked_bboxes.append(row[:4].tolist())
                    tracked_ids.append(int(row[4]))

        # Match tracked outputs to input detections by best IoU
        results = []
        used_tracks = set()
        for det in detections:
            best_tid = None
            best_iou = 0.3  # minimum IoU to match
            for j, tbbox in enumerate(tracked_bboxes):
                if j in used_tracks:
                    continue
                iou = self._compute_iou(det["bbox"], tbbox)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = j

            if best_tid is not None:
                used_tracks.add(best_tid)
                track_id = tracked_ids[best_tid]
                tid_str = f"track_{track_id}"
            else:
                # Unmatched detection — assign new simple ID
                tid_str = f"track_{self.next_track_id}"
                self.next_track_id += 1

            self._record(tid_str, det, frame_idx)
            results.append((det, tid_str))

        return results

    def _update_simple(self, detections, frame_idx):
        """Simple tracking fallback using IoU matching."""
        results = []

        for det in detections:
            best_track_id = None
            best_iou = 0

            for track_id, track_info in self.tracks.items():
                if track_info["last_seen"] < frame_idx - self.track_buffer:
                    continue
                if track_info["class"] != det["class"]:
                    continue
                if track_info["history"]:
                    last_bbox = track_info["history"][-1]["bbox"]
                    iou = self._compute_iou(det["bbox"], last_bbox)
                    if iou > best_iou and iou > self.match_thresh:
                        best_iou = iou
                        best_track_id = track_id

            if best_track_id is None:
                track_id = f"track_{self.next_track_id}"
                self.next_track_id += 1
            else:
                track_id = best_track_id

            self._record(track_id, det, frame_idx)
            results.append((det, track_id))

        return results

    def _record(self, track_id, det, frame_idx):
        """Record a detection into the track history."""
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "id": track_id,
                "class": det["class"],
                "history": deque(maxlen=100),
                "first_seen": frame_idx,
                "last_seen": frame_idx
            }
        self.tracks[track_id]["history"].append({
            "frame_idx": frame_idx,
            "bbox": det["bbox"],
            "confidence": det["confidence"]
        })
        self.tracks[track_id]["last_seen"] = frame_idx

    def _compute_iou(self, box1, box2):
        """Compute IoU between two boxes [x1, y1, x2, y2]."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def get_history(self, track_id):
        """Get position history for a track."""
        if track_id in self.tracks:
            return list(self.tracks[track_id]["history"])
        return []

    def get_all_tracks(self):
        """Get all active tracks."""
        return {
            track_id: {
                "id": info["id"],
                "class": info["class"],
                "first_seen": info["first_seen"],
                "last_seen": info["last_seen"],
                "length": len(info["history"])
            }
            for track_id, info in self.tracks.items()
        }

    def is_stationary(self, track_id, seconds, fps):
        """Check if object hasn't moved significantly over a time window."""
        if track_id not in self.tracks:
            return False

        history = self.tracks[track_id]["history"]
        required_frames = int(seconds * fps)
        if len(history) < required_frames:
            return False

        recent_history = list(history)[-required_frames:]
        first_bbox = recent_history[0]["bbox"]
        last_bbox = recent_history[-1]["bbox"]

        center1 = [(first_bbox[0] + first_bbox[2]) / 2, (first_bbox[1] + first_bbox[3]) / 2]
        center2 = [(last_bbox[0] + last_bbox[2]) / 2, (last_bbox[1] + last_bbox[3]) / 2]

        distance = np.sqrt((center2[0] - center1[0])**2 + (center2[1] - center1[1])**2)
        bbox_width = first_bbox[2] - first_bbox[0]
        threshold = bbox_width * 0.1

        return distance < threshold

    def cleanup_old_tracks(self, current_frame):
        """Remove tracks that haven't been seen recently."""
        to_remove = [
            tid for tid, info in self.tracks.items()
            if current_frame - info["last_seen"] > self.track_buffer
        ]
        for tid in to_remove:
            del self.tracks[tid]
        return len(to_remove)


class _DetectionResults:
    """Minimal wrapper so BYTETracker.update() can consume our detection dicts."""

    def __init__(self, detections):
        bboxes_xyxy = np.array([d["bbox"] for d in detections], dtype=np.float32)
        scores = np.array([d["confidence"] for d in detections], dtype=np.float32)
        # Map class names to integer ids for the tracker
        class_names = [d["class"] for d in detections]
        unique = list(dict.fromkeys(class_names))
        cls_map = {name: i for i, name in enumerate(unique)}
        cls_ids = np.array([cls_map[c] for c in class_names], dtype=np.float32)

        self._xyxy = bboxes_xyxy
        self._conf = scores
        self._cls = cls_ids

        # xywh: center-x, center-y, width, height
        x1, y1, x2, y2 = bboxes_xyxy[:, 0], bboxes_xyxy[:, 1], bboxes_xyxy[:, 2], bboxes_xyxy[:, 3]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        self._xywh = np.stack([cx, cy, w, h], axis=1)

    @property
    def conf(self):
        return self._conf

    @property
    def xywh(self):
        return self._xywh

    @property
    def xyxy(self):
        return self._xyxy

    @property
    def cls(self):
        return self._cls

    def __len__(self):
        return len(self._conf)

    def __getitem__(self, idx):
        """Support boolean/integer indexing for BYTETracker filtering."""
        new = _DetectionResults.__new__(_DetectionResults)
        new._xyxy = self._xyxy[idx]
        new._conf = self._conf[idx]
        new._cls = self._cls[idx]
        x1, y1, x2, y2 = new._xyxy[:, 0] if new._xyxy.ndim == 2 else [new._xyxy[0]], \
                           new._xyxy[:, 1] if new._xyxy.ndim == 2 else [new._xyxy[1]], \
                           new._xyxy[:, 2] if new._xyxy.ndim == 2 else [new._xyxy[2]], \
                           new._xyxy[:, 3] if new._xyxy.ndim == 2 else [new._xyxy[3]]
        cx = (np.array(x1) + np.array(x2)) / 2
        cy = (np.array(y1) + np.array(y2)) / 2
        w = np.array(x2) - np.array(x1)
        h = np.array(y2) - np.array(y1)
        new._xywh = np.stack([cx, cy, w, h], axis=1) if new._xyxy.ndim == 2 else np.array([cx[0], cy[0], w[0], h[0]]).reshape(1, 4)
        return new
