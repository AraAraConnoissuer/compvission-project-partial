from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from .data_models import FrameTrackingResult


class FrameAnnotator:
    """Draws track boxes, labels, and trajectories on frames."""

    def __init__(
        self,
        show_trajectory: bool = True,
        line_thickness: int = 2,
        font_scale: float = 0.5,
        trajectory_thickness: int = 2,
    ) -> None:
        self.show_trajectory = show_trajectory
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self.trajectory_thickness = trajectory_thickness

    @staticmethod
    def _color_for_track(track_id: int) -> Tuple[int, int, int]:
        seed = abs(int(track_id))
        blue = 40 + (seed * 57) % 200
        green = 40 + (seed * 97) % 200
        red = 40 + (seed * 137) % 200
        return int(blue), int(green), int(red)

    def annotate(self, frame, frame_result: FrameTrackingResult):
        annotated = frame.copy()

        for obj in frame_result.objects:
            x1, y1, x2, y2 = obj.bbox_xyxy
            color = self._color_for_track(obj.track_id)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, self.line_thickness)
            label = f"ID {obj.track_id} | {obj.class_name} | {obj.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_scale,
                color,
                2,
                cv2.LINE_AA,
            )
            cv2.circle(annotated, tuple(obj.center), 4, color, -1)

            if self.show_trajectory and len(obj.trajectory) > 1:
                points = np.array(obj.trajectory, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(
                    annotated,
                    [points],
                    isClosed=False,
                    color=color,
                    thickness=self.trajectory_thickness,
                )

        header = (
            f"Frame: {frame_result.frame_index} | "
            f"Time: {frame_result.timestamp:.2f}s | "
            f"Vehicles: {frame_result.object_count}"
        )
        cv2.putText(
            annotated,
            header,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated
