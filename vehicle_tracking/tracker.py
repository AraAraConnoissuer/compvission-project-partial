from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2

from .data_models import FrameTrackingResult, TrackStateData, TrackedObject
from .engine import DetectionTrackingEngine
from .exporters import TrackingDataExporter
from .visualization import FrameAnnotator


FrameCallback = Callable[[Dict[str, Any]], None]


@dataclass
class _TrackState:
    track_id: int
    class_id: int
    class_name: str
    last_confidence: float
    last_bbox_xyxy: List[int]
    last_center: List[int]
    last_seen_frame: int
    last_seen_timestamp: float
    status: str = "active"
    trajectory: List[List[int]] = field(default_factory=list)


class VehicleTracker:
    """Main tracking API for both standalone script and importable usage."""

    DEFAULT_TRACKED_CLASS_NAMES = ["car", "bus", "truck", "motorcycle"]
    CANONICAL_VEHICLE_IDS: Set[int] = {2, 3, 5, 7}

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
        car_like_class_ids: Optional[List[int]] = None,
        on_frame_processed: Optional[FrameCallback] = None,
        max_history: int = 60,
        max_inactive_frames: int = 30,
        annotate_trajectory: bool = True,
        enable_size_filter: bool = False,
        size_filter_min_ratio: float = 0.35,
        size_filter_max_ratio: float = 2.5,
        size_filter_min_objects: int = 4,
    ) -> None:
        if vehicle_class_ids is None and vehicle_class_names is None:
            vehicle_class_names = self.DEFAULT_TRACKED_CLASS_NAMES.copy()

        self.engine = DetectionTrackingEngine(
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            vehicle_class_ids=vehicle_class_ids,
            vehicle_class_names=vehicle_class_names,
            tracker_type=tracker_type,
            device=device,
            imgsz=imgsz,
        )
        self.annotator = FrameAnnotator(show_trajectory=annotate_trajectory)

        self.car_like_class_ids: Optional[Set[int]] = (
            {int(class_id) for class_id in car_like_class_ids}
            if car_like_class_ids is not None
            else None
        )

        self.on_frame_processed = on_frame_processed
        self.max_history = max_history
        self.max_inactive_frames = max_inactive_frames
        self.enable_size_filter = enable_size_filter
        self.size_filter_min_ratio = size_filter_min_ratio
        self.size_filter_max_ratio = size_filter_max_ratio
        self.size_filter_min_objects = size_filter_min_objects

        if self.size_filter_min_ratio <= 0:
            raise ValueError("size_filter_min_ratio must be > 0.")
        if self.size_filter_max_ratio < self.size_filter_min_ratio:
            raise ValueError(
                "size_filter_max_ratio must be >= size_filter_min_ratio."
            )
        if self.size_filter_min_objects < 1:
            raise ValueError("size_filter_min_objects must be >= 1.")

        self.frame_results: List[FrameTrackingResult] = []
        self.latest_frame_result: Optional[FrameTrackingResult] = None
        self._track_states: Dict[int, _TrackState] = {}
        self._temporary_track_id = -1

    def _next_unknown_track_id(self) -> int:
        temp_id = self._temporary_track_id
        self._temporary_track_id -= 1
        return temp_id

    @staticmethod
    def _build_track_state_snapshot(state: _TrackState) -> Dict[str, Any]:
        return TrackStateData(
            track_id=state.track_id,
            class_id=state.class_id,
            class_name=state.class_name,
            status=state.status,
            last_confidence=state.last_confidence,
            last_bbox_xyxy=state.last_bbox_xyxy.copy(),
            last_center=state.last_center.copy(),
            last_seen_frame=state.last_seen_frame,
            last_seen_timestamp=state.last_seen_timestamp,
            trajectory=[point.copy() for point in state.trajectory],
        ).to_dict()

    def _normalize_vehicle_class(self, class_id: int, class_name: str) -> tuple[int, str]:
        if self.car_like_class_ids is None:
            return class_id, class_name
        if class_id not in self.car_like_class_ids:
            return -1, ""
        if class_id not in self.CANONICAL_VEHICLE_IDS:
            return 2, "car"
        return class_id, class_name

    @staticmethod
    def _bbox_area(bbox_xyxy: List[int]) -> int:
        width = max(0, bbox_xyxy[2] - bbox_xyxy[0])
        height = max(0, bbox_xyxy[3] - bbox_xyxy[1])
        return width * height

    def _filter_box_size_outliers(
        self,
        tracked_objects: List[TrackedObject],
    ) -> List[TrackedObject]:
        if not self.enable_size_filter:
            return tracked_objects
        if len(tracked_objects) < self.size_filter_min_objects:
            return tracked_objects

        objects_with_area: List[Tuple[TrackedObject, int]] = []
        for obj in tracked_objects:
            area = self._bbox_area(obj.bbox_xyxy)
            if area > 0:
                objects_with_area.append((obj, area))

        if len(objects_with_area) < self.size_filter_min_objects:
            return tracked_objects

        average_area = sum(area for _, area in objects_with_area) / len(objects_with_area)
        min_area = average_area * self.size_filter_min_ratio
        max_area = average_area * self.size_filter_max_ratio

        filtered_objects = [
            obj for obj, area in objects_with_area if min_area <= area <= max_area
        ]

        # Avoid dropping every detection in a frame due to a bad average.
        if not filtered_objects:
            return tracked_objects
        return filtered_objects

    def _update_track_states(
        self,
        tracked_objects: List[TrackedObject],
        frame_index: int,
        timestamp: float,
    ) -> None:
        seen_track_ids = set()
        stale_track_ids: List[int] = []

        for obj in tracked_objects:
            seen_track_ids.add(obj.track_id)
            state = self._track_states.get(obj.track_id)

            if state is None:
                state = _TrackState(
                    track_id=obj.track_id,
                    class_id=obj.class_id,
                    class_name=obj.class_name,
                    last_confidence=obj.confidence,
                    last_bbox_xyxy=obj.bbox_xyxy.copy(),
                    last_center=obj.center.copy(),
                    last_seen_frame=frame_index,
                    last_seen_timestamp=timestamp,
                )
                self._track_states[obj.track_id] = state

            state.class_id = obj.class_id
            state.class_name = obj.class_name
            state.last_confidence = obj.confidence
            state.last_bbox_xyxy = obj.bbox_xyxy.copy()
            state.last_center = obj.center.copy()
            state.last_seen_frame = frame_index
            state.last_seen_timestamp = timestamp
            state.status = "active"
            state.trajectory.append(obj.center.copy())

            if len(state.trajectory) > self.max_history:
                state.trajectory = state.trajectory[-self.max_history :]

            obj.status = state.status
            obj.trajectory = [point.copy() for point in state.trajectory]

        for track_id, state in self._track_states.items():
            if track_id in seen_track_ids:
                continue

            frames_missing = frame_index - state.last_seen_frame
            if frames_missing > 0:
                state.status = "inactive"
            if frames_missing > self.max_inactive_frames:
                stale_track_ids.append(track_id)

        for track_id in stale_track_ids:
            del self._track_states[track_id]

    def process_frame(
        self,
        frame,
        frame_index: int,
        timestamp: float,
    ) -> FrameTrackingResult:
        result = self.engine.detect_and_track(frame)
        boxes = result.boxes

        tracked_objects: List[TrackedObject] = []

        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.tolist()
            conf_list = boxes.conf.tolist() if boxes.conf is not None else [0.0] * len(xyxy_list)
            class_list = boxes.cls.tolist() if boxes.cls is not None else [0] * len(xyxy_list)
            id_list = boxes.id.tolist() if boxes.id is not None else [None] * len(xyxy_list)

            for idx, box_values in enumerate(xyxy_list):
                bbox_xyxy = [int(round(value)) for value in box_values]
                center = [
                    int((bbox_xyxy[0] + bbox_xyxy[2]) / 2),
                    int((bbox_xyxy[1] + bbox_xyxy[3]) / 2),
                ]

                class_id = int(class_list[idx]) if idx < len(class_list) else 0
                class_name = self.engine.get_class_name(class_id)
                class_id, class_name = self._normalize_vehicle_class(class_id, class_name)
                if class_id < 0:
                    continue

                confidence = float(conf_list[idx]) if idx < len(conf_list) else 0.0

                raw_track_id = id_list[idx] if idx < len(id_list) else None
                has_valid_track_id = raw_track_id is not None and not (
                    isinstance(raw_track_id, float) and math.isnan(raw_track_id)
                )
                track_id = int(raw_track_id) if has_valid_track_id else self._next_unknown_track_id()

                tracked_objects.append(
                    TrackedObject(
                        track_id=track_id,
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bbox_xyxy=bbox_xyxy,
                        center=center,
                        frame_index=frame_index,
                        timestamp=timestamp,
                    )
                )

        tracked_objects = self._filter_box_size_outliers(tracked_objects)

        self._update_track_states(tracked_objects, frame_index, timestamp)

        frame_result = FrameTrackingResult(
            frame_index=frame_index,
            timestamp=timestamp,
            object_count=len(tracked_objects),
            objects=tracked_objects,
        )

        self.latest_frame_result = frame_result
        self.frame_results.append(frame_result)

        if self.on_frame_processed is not None:
            try:
                self.on_frame_processed(frame_result.to_dict())
            except Exception as callback_error:
                print(
                    f"[WARN] on_frame_processed callback failed on frame "
                    f"{frame_index}: {callback_error}"
                )

        return frame_result

    def annotate_frame(self, frame, frame_result: Optional[FrameTrackingResult] = None):
        result = frame_result or self.latest_frame_result
        if result is None:
            return frame
        return self.annotator.annotate(frame, result)

    def process_video(
        self,
        input_path: str,
        output_path: str,
        display: bool = True,
        export_json_path: Optional[str] = None,
        export_csv_path: Optional[str] = None,
        annotate: bool = True,
        reset_state: bool = True,
    ) -> List[FrameTrackingResult]:
        if reset_state:
            self.reset_runtime_state()

        input_video_path = Path(input_path)
        if not input_video_path.exists():
            raise FileNotFoundError(f"Input video does not exist: {input_path}")

        cap = cv2.VideoCapture(str(input_video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {input_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_video_path = Path(output_path)
        output_video_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to create output video: {output_path}")

        window_name = "Vehicle Tracking"
        frame_index = 0
        processed_frames: List[FrameTrackingResult] = []

        try:
            while True:
                success, frame = cap.read()
                if not success:
                    break

                timestamp = frame_index / fps
                frame_result = self.process_frame(frame, frame_index, timestamp)
                processed_frames.append(frame_result)

                output_frame = self.annotate_frame(frame, frame_result) if annotate else frame
                writer.write(output_frame)

                if display:
                    cv2.imshow(window_name, output_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_index += 1
        finally:
            cap.release()
            writer.release()
            if display:
                cv2.destroyAllWindows()

        if export_json_path:
            TrackingDataExporter.export_json(processed_frames, export_json_path)
        if export_csv_path:
            TrackingDataExporter.export_csv(processed_frames, export_csv_path)

        return processed_frames

    def get_latest_tracks(self) -> List[Dict[str, Any]]:
        if self.latest_frame_result is None:
            return []
        return [obj.to_dict() for obj in self.latest_frame_result.objects]

    def get_latest_frame_data(self) -> Optional[Dict[str, Any]]:
        if self.latest_frame_result is None:
            return None
        return self.latest_frame_result.to_dict()

    def get_track_history(self, track_id: int) -> List[List[int]]:
        state = self._track_states.get(track_id)
        if state is None:
            return []
        return [point.copy() for point in state.trajectory]

    def get_track_state(self, track_id: int) -> Optional[Dict[str, Any]]:
        state = self._track_states.get(track_id)
        if state is None:
            return None
        return self._build_track_state_snapshot(state)

    def get_all_track_states(self, include_inactive: bool = True) -> List[Dict[str, Any]]:
        snapshots: List[Dict[str, Any]] = []
        for track_id in sorted(self._track_states.keys()):
            state = self._track_states[track_id]
            if not include_inactive and state.status != "active":
                continue
            snapshots.append(self._build_track_state_snapshot(state))
        return snapshots

    def export_data(
        self,
        json_path: Optional[str] = None,
        csv_path: Optional[str] = None,
    ) -> None:
        if json_path:
            TrackingDataExporter.export_json(self.frame_results, json_path)
        if csv_path:
            TrackingDataExporter.export_csv(self.frame_results, csv_path)

    def reset_runtime_state(self) -> None:
        self.frame_results = []
        self.latest_frame_result = None
        self._track_states = {}
        self._temporary_track_id = -1
