from __future__ import annotations

from pathlib import Path

import cv2

from vehicle_tracking import VehicleTracker


def frame_callback(frame_data):
    """Example callback that another program can use for live logic."""
    if frame_data["frame_index"] % 30 == 0:
        print(
            f"[Callback] Frame {frame_data['frame_index']} | "
            f"Vehicles: {frame_data['object_count']}"
        )


def run_full_video_example():
    tracker = VehicleTracker(
        model_path="yolov8m.pt",
        conf_threshold=0.35,
        iou_threshold=0.5,
        vehicle_class_ids=[2, 5, 7, 3],
        tracker_type="botsort.yaml",
        on_frame_processed=frame_callback,
    )

    results = tracker.process_video(
        input_path="input_video.mp4",
        output_path="outputs/annotated_video.mp4",
        display=False,
        export_json_path="outputs/tracking_data.json",
        export_csv_path="outputs/tracking_data.csv",
    )

    print(f"Processed {len(results)} frame(s)")

    latest_tracks = tracker.get_latest_tracks()
    if latest_tracks:
        first = latest_tracks[0]
        print(
            "Latest sample -> "
            f"ID={first['track_id']}, "
            f"class={first['class_name']}, "
            f"conf={first['confidence']:.2f}, "
            f"center={first['center']}"
        )


def run_frame_by_frame_example():
    tracker = VehicleTracker(model_path="yolov8m.pt", tracker_type="botsort.yaml")

    video_path = Path("input_video.mp4")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        timestamp = frame_index / fps
        frame_result = tracker.process_frame(frame, frame_index, timestamp)

        for obj in frame_result.objects:
            # Here you can add your own logic: counting, slot assignment, events, etc.
            print(
                f"Frame {frame_result.frame_index}: "
                f"ID={obj.track_id}, class={obj.class_name}, "
                f"conf={obj.confidence:.2f}, center={obj.center}"
            )

        frame_index += 1

    cap.release()


if __name__ == "__main__":
    run_full_video_example()
    # run_frame_by_frame_example()
