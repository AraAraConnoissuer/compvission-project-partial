from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract diverse frames from a video for YOLO annotation"
    )
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument(
        "--output",
        default="raw/images",
        help="Output folder for extracted images",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Take every Nth frame",
    )
    parser.add_argument(
        "--min-diff",
        type=float,
        default=4.0,
        help="Minimum mean grayscale difference (0-255) vs previous saved frame",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after saving this many frames (0 means no limit)",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=0,
        help="Optional width to resize saved images (0 keeps original)",
    )
    parser.add_argument("--jpg-quality", type=int, default=95, help="JPEG quality 0-100")
    parser.add_argument(
        "--manifest",
        default="raw/extraction_manifest.csv",
        help="CSV manifest output path",
    )
    return parser.parse_args()


def frame_difference_score(prev_bgr: np.ndarray, curr_bgr: np.ndarray) -> float:
    prev_small = cv2.resize(prev_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    curr_small = cv2.resize(curr_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, curr_gray)
    return float(np.mean(diff))


def maybe_resize(frame: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        return frame
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    scale = target_width / float(w)
    return cv2.resize(frame, (target_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def main() -> int:
    args = parse_args()

    video_path = Path(args.video)
    output_dir = Path(args.output)
    manifest_path = Path(args.manifest)

    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video: {video_path}")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frame_index = 0
    saved_count = 0
    prev_saved_frame: np.ndarray | None = None
    rows: list[dict[str, object]] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % args.stride != 0:
                frame_index += 1
                continue

            diff_score = -1.0
            if prev_saved_frame is not None:
                diff_score = frame_difference_score(prev_saved_frame, frame)
                if diff_score < args.min_diff:
                    frame_index += 1
                    continue

            save_frame = maybe_resize(frame, args.resize_width)
            file_name = f"frame_{frame_index:06d}.jpg"
            file_path = output_dir / file_name

            ok_write = cv2.imwrite(
                str(file_path),
                save_frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(args.jpg_quality)],
            )
            if not ok_write:
                print(f"[WARN] Failed to save {file_path}")
                frame_index += 1
                continue

            rows.append(
                {
                    "file_name": file_name,
                    "frame_index": frame_index,
                    "timestamp_seconds": round(frame_index / fps, 3),
                    "diff_score": round(diff_score, 3),
                }
            )

            prev_saved_frame = frame.copy()
            saved_count += 1

            if args.max_frames > 0 and saved_count >= args.max_frames:
                break

            frame_index += 1
    finally:
        cap.release()

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["file_name", "frame_index", "timestamp_seconds", "diff_score"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {saved_count} frame(s) to {output_dir}")
    print(f"Manifest written to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
