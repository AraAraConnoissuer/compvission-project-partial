from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List

from .data_models import FrameTrackingResult, TrackedObject


class TrackingDataExporter:
    """Exports tracking results to JSON and CSV."""

    CSV_FIELDS: List[str] = [
        "frame_index",
        "timestamp",
        "object_count",
        "track_id",
        "status",
        "class_id",
        "class_name",
        "confidence",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "center_x",
        "center_y",
        "trajectory",
    ]

    @staticmethod
    def _ensure_parent(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _base_row(frame_result: FrameTrackingResult) -> Dict[str, object]:
        return {
            "frame_index": frame_result.frame_index,
            "timestamp": frame_result.timestamp,
            "object_count": frame_result.object_count,
        }

    @staticmethod
    def _object_row(frame_result: FrameTrackingResult, obj: TrackedObject) -> Dict[str, object]:
        trajectory_text = "|".join(f"{pt[0]}:{pt[1]}" for pt in obj.trajectory)
        row = TrackingDataExporter._base_row(frame_result)
        row.update(
            {
                "track_id": obj.track_id,
                "status": obj.status,
                "class_id": obj.class_id,
                "class_name": obj.class_name,
                "confidence": obj.confidence,
                "bbox_x1": obj.bbox_xyxy[0],
                "bbox_y1": obj.bbox_xyxy[1],
                "bbox_x2": obj.bbox_xyxy[2],
                "bbox_y2": obj.bbox_xyxy[3],
                "center_x": obj.center[0],
                "center_y": obj.center[1],
                "trajectory": trajectory_text,
            }
        )
        return row

    @staticmethod
    def _empty_row(frame_result: FrameTrackingResult) -> Dict[str, object]:
        row = TrackingDataExporter._base_row(frame_result)
        row.update(
            {
                "track_id": "",
                "status": "",
                "class_id": "",
                "class_name": "",
                "confidence": "",
                "bbox_x1": "",
                "bbox_y1": "",
                "bbox_x2": "",
                "bbox_y2": "",
                "center_x": "",
                "center_y": "",
                "trajectory": "",
            }
        )
        return row

    @staticmethod
    def export_json(frame_results: Iterable[FrameTrackingResult], output_path: str) -> None:
        path = Path(output_path)
        TrackingDataExporter._ensure_parent(path)
        data = [frame_result.to_dict() for frame_result in frame_results]
        with path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @staticmethod
    def export_csv(frame_results: Iterable[FrameTrackingResult], output_path: str) -> None:
        path = Path(output_path)
        TrackingDataExporter._ensure_parent(path)

        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=TrackingDataExporter.CSV_FIELDS)
            writer.writeheader()

            for frame_result in frame_results:
                if not frame_result.objects:
                    writer.writerow(TrackingDataExporter._empty_row(frame_result))
                    continue

                for obj in frame_result.objects:
                    writer.writerow(TrackingDataExporter._object_row(frame_result, obj))
