from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare YOLO train/val folders from labeled raw images"
    )
    parser.add_argument(
        "--images",
        default="raw/images",
        help="Folder containing source images",
    )
    parser.add_argument(
        "--labels",
        default="raw/labels",
        help="Folder containing YOLO .txt labels",
    )
    parser.add_argument(
        "--output",
        default="dataset",
        help="Output dataset root",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio from 0 to 1",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--class-name",
        default="vehicle",
        help="Single class name for dataset.yaml",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="Copy files instead of moving/symlinking",
    )
    return parser.parse_args()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    args = parse_args()

    images_dir = Path(args.images)
    labels_dir = Path(args.labels)
    output_root = Path(args.output)

    if not images_dir.exists():
        print(f"[ERROR] Images folder not found: {images_dir}")
        return 1
    if not labels_dir.exists():
        print(f"[ERROR] Labels folder not found: {labels_dir}")
        return 1

    image_paths = sorted(
        [
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )

    pairs: list[tuple[Path, Path]] = []
    missing_labels: list[Path] = []
    for image_path in image_paths:
        label_path = labels_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))
        else:
            missing_labels.append(image_path)

    if not pairs:
        print("[ERROR] No image/label pairs found.")
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(pairs)

    val_count = int(round(len(pairs) * args.val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_out = output_root / "images" / split_name
        lbl_out = output_root / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for image_path, label_path in split_pairs:
            copy_file(image_path, img_out / image_path.name)
            copy_file(label_path, lbl_out / label_path.name)

    dataset_yaml = output_root / "dataset.yaml"
    dataset_yaml.write_text(
        "\n".join(
            [
                f"path: {output_root.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                f"  0: {args.class_name}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Prepared dataset at: {output_root}")
    print(f"Train images: {len(train_pairs)}")
    print(f"Val images: {len(val_pairs)}")
    if missing_labels:
        print(f"Skipped {len(missing_labels)} image(s) without labels")
    print(f"Wrote: {dataset_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
