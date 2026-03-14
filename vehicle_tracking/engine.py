from __future__ import annotations

from typing import Dict, List, Optional

from ultralytics import YOLO
from ultralytics.engine.results import Results


class DetectionTrackingEngine:
    """Runs YOLO detection plus multi-object tracking."""

    DEFAULT_VEHICLE_CLASS_NAMES = ["car", "bus", "truck", "motorcycle"]

    def __init__(
        self,
        model_path: str = "yolov8m.pt",
        conf_threshold: float = 0.1,
        iou_threshold: float = 0.5,
        vehicle_class_ids: Optional[List[int]] = None,
        vehicle_class_names: Optional[List[str]] = None,
        tracker_type: str = "botsort.yaml",
        device: Optional[str] = None,
        imgsz: int = 1280,
    ) -> None:
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.tracker_type = tracker_type
        self.device = device
        self.imgsz = imgsz

        self.model = YOLO(self.model_path)
        self.class_names = self._read_class_names()

        if vehicle_class_ids is None and vehicle_class_names is None:
            vehicle_class_names = self.DEFAULT_VEHICLE_CLASS_NAMES.copy()

        self.vehicle_class_ids = self._resolve_vehicle_class_ids(
            vehicle_class_ids=vehicle_class_ids,
            vehicle_class_names=vehicle_class_names,
        )

    def _read_class_names(self) -> Dict[int, str]:
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            return {int(key): str(value) for key, value in names.items()}
        if isinstance(names, list):
            return {idx: str(name) for idx, name in enumerate(names)}
        return {}

    @staticmethod
    def _normalize_class_name(name: str) -> str:
        normalized = name.strip().lower().replace("-", " ")
        if normalized in {"motorbike", "motor bike", "motorcycle"}:
            return "motorcycle"
        return normalized

    def _resolve_vehicle_class_ids(
        self,
        vehicle_class_ids: Optional[List[int]],
        vehicle_class_names: Optional[List[str]],
    ) -> Optional[List[int]]:
        if vehicle_class_ids is not None:
            return [int(class_id) for class_id in vehicle_class_ids]

        if not vehicle_class_names:
            return None

        normalized_model_names = {
            self._normalize_class_name(name): class_id
            for class_id, name in self.class_names.items()
        }

        resolved_ids: List[int] = []
        unresolved_names: List[str] = []

        for raw_name in vehicle_class_names:
            normalized_name = self._normalize_class_name(raw_name)
            class_id = normalized_model_names.get(normalized_name)
            if class_id is None:
                unresolved_names.append(raw_name)
                continue
            if class_id not in resolved_ids:
                resolved_ids.append(class_id)

        if unresolved_names:
            unresolved_text = ", ".join(unresolved_names)
            print(
                f"[WARN] These class names were not found in model labels: {unresolved_text}."
            )

        if not resolved_ids:
            print("[WARN] No class filter matched model labels. Tracking all classes.")
            return None

        return resolved_ids

    def get_class_name(self, class_id: int) -> str:
        return self.class_names.get(class_id, f"class_{class_id}")

    def detect_and_track(self, frame) -> Results:
        track_kwargs = {
            "source": frame,
            "persist": True,
            "conf": self.conf_threshold,
            "iou": self.iou_threshold,
            "tracker": self.tracker_type,
            "verbose": False,
            "imgsz": self.imgsz,
        }
        if self.vehicle_class_ids is not None:
            track_kwargs["classes"] = self.vehicle_class_ids
        if self.device:
            track_kwargs["device"] = self.device

        results = self.model.track(**track_kwargs)
        if not results:
            raise RuntimeError("YOLO did not return tracking results for the frame.")
        return results[0]
