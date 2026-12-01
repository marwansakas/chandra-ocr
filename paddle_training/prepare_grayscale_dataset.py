"""Create a grayscale copy of a line-image dataset for a controlled OCR experiment.

The source dataset is never modified. Each output PNG remains a three-channel
RGB file with equal luminance channels, so PaddleOCR's standard BGR decoder
continues to work while colour information is removed.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def ensure_separate(source: Path, output: Path) -> None:
    if source == output:
        raise ValueError("output must be different from the source dataset")
    try:
        output.relative_to(source)
    except ValueError:
        pass
    else:
        raise ValueError("output must not be inside the source dataset")


def convert_dataset(source: Path, output: Path) -> int:
    """Copy labelled samples to *output* with grayscale, RGB-compatible PNGs."""
    from PIL import Image, ImageOps

    images = sorted(source.rglob("image.png"), key=lambda item: item.relative_to(source).as_posix())
    if not images:
        raise ValueError("No image.png files found in the source dataset")
    output.mkdir(parents=True, exist_ok=False)
    for index, image_path in enumerate(images, 1):
        relative = image_path.relative_to(source)
        target_dir = output / relative.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(image_path) as source_image:
            prepared = ImageOps.exif_transpose(source_image).convert("RGB")
        ImageOps.grayscale(prepared).convert("RGB").save(target_dir / "image.png")
        for name in ("ground_truth.txt", "metadata.json"):
            companion = image_path.parent / name
            if companion.is_file():
                shutil.copy2(companion, target_dir / name)
        print(f"[{index}/{len(images)}] {relative.as_posix()}", flush=True)
    return len(images)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Original image.png/ground_truth.txt root")
    parser.add_argument("--output", type=Path, required=True, help="New grayscale dataset root")
    args = parser.parse_args(argv)
    source, output = args.dataset.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f"dataset does not exist: {source}")
    if output.exists():
        parser.error(f"output must not already exist: {output}")
    try:
        ensure_separate(source, output)
        count = convert_dataset(source, output)
    except ValueError as error:
        parser.error(str(error))
    print(f"Created {count} grayscale images in {output}")
    return 0


if __name__ == "__main__":
    main()
