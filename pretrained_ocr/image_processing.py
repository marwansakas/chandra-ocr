"""Deterministic, non-destructive image preparation for OCR experiments."""

from pathlib import Path


IMAGE_MODES = ("rgb", "grayscale")


def load_ocr_image(path: Path, image_mode: str):
    """Load an OCR image as RGB, optionally replacing its colour with luminance.

    OCR backends in this project expect three-channel images.  Grayscale input is
    represented as RGB with three identical luminance channels, preserving the
    models' input contract while removing all colour signal.
    """
    if image_mode not in IMAGE_MODES:
        raise ValueError(f"Unsupported image mode {image_mode!r}; choose one of {IMAGE_MODES}")
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image_mode == "grayscale":
        image = ImageOps.grayscale(image).convert("RGB")
    return image
