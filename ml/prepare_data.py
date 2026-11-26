"""Download and prepare the Clean vs. Dusty solar-panel image dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_class_folders(dataset_root: Path) -> tuple[Path, Path]:
    candidates: dict[str, list[Path]] = {"Clean": [], "Dusty": []}
    for path in dataset_root.rglob("*"):
        if path.is_dir() and path.name in candidates:
            candidates[path.name].append(path)

    pairs = [
        (clean, dusty)
        for clean in candidates["Clean"]
        for dusty in candidates["Dusty"]
        if clean.parent == dusty.parent
    ]
    if len(pairs) != 1:
        raise FileNotFoundError(
            f"Expected one sibling Clean/Dusty folder pair under {dataset_root}; "
            f"found {len(pairs)}. Pass --dataset-root pointing to the correct dataset."
        )
    return pairs[0]


def load_images(folder: Path, label: int) -> tuple[list[np.ndarray], list[int]]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    paths = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No supported images found in {folder}")

    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (28, 28), interpolation=cv2.INTER_AREA)
        images.append(np.transpose(image >> 1, (2, 0, 1)))
        labels.append(label)
    if not images:
        raise ValueError(f"Could not decode any images in {folder}")
    return images, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    dataset_root = args.dataset_root
    if dataset_root is None:
        try:
            import kagglehub
        except ImportError as exc:
            raise SystemExit(
                "Install dependencies with `python -m pip install -r requirements.txt` "
                "or pass --dataset-root."
            ) from exc
        dataset_root = Path(
            kagglehub.dataset_download("pythonafroz/solar-panel-images")
        )
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_root}")

    clean_dir, dusty_dir = find_class_folders(dataset_root)
    clean_x, clean_y = load_images(clean_dir, 0)
    dusty_x, dusty_y = load_images(dusty_dir, 1)
    x = np.asarray(clean_x + dusty_x, dtype=np.uint8)
    y = np.asarray(clean_y + dusty_y, dtype=np.int64)
    if np.min(np.bincount(y, minlength=2)) < 3:
        raise ValueError("At least three readable images per class are required.")

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.30, random_state=42, stratify=y
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, array in (
        ("X_train", x_train), ("y_train", y_train),
        ("X_val", x_val), ("y_val", y_val),
        ("X_test", x_test), ("y_test", y_test),
    ):
        np.save(args.output_dir / f"{name}.npy", array)

    print(f"Clean folder: {clean_dir}")
    print(f"Dusty folder: {dusty_dir}")
    print(
        f"Train: {x_train.shape} | Val: {x_val.shape} | "
        f"Test: {x_test.shape}"
    )


if __name__ == "__main__":
    main()
