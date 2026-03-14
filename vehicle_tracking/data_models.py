from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TrackedObject:
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: List[int]
    center: List[int]
    frame_index: int
    timestamp: float
    status: str = "active"
    trajectory: List[List[int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": self.confidence,
            "bbox_xyxy": self.bbox_xyxy,
            "center": self.center,
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "status": self.status,
            "trajectory": self.trajectory,
        }


@dataclass
class FrameTrackingResult:
    frame_index: int
    timestamp: float
    object_count: int
    objects: List[TrackedObject] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp": self.timestamp,
            "object_count": self.object_count,
            "objects": [obj.to_dict() for obj in self.objects],
        }


@dataclass
class TrackStateData:
    track_id: int
    class_id: int
    class_name: str
    status: str
    last_confidence: float
    last_bbox_xyxy: List[int]
    last_center: List[int]
    last_seen_frame: int
    last_seen_timestamp: float
    trajectory: List[List[int]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "status": self.status,
            "last_confidence": self.last_confidence,
            "last_bbox_xyxy": self.last_bbox_xyxy,
            "last_center": self.last_center,
            "last_seen_frame": self.last_seen_frame,
            "last_seen_timestamp": self.last_seen_timestamp,
            "trajectory": self.trajectory,
        }
