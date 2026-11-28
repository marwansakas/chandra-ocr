"""Train, generate and score Palette-style Arabic document images."""

from __future__ import annotations

import argparse
from collections import defaultdict
import io
import os
from pathlib import Path
import random
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageOps

from thesis.diffusion.data import PARTITIONS, file_hash, load_frozen, resolve_relative
from thesis.diffusion.tokenizer import read_literal
from thesis.scripts.generate_synthetic_lines import ArabicRenderer, DEFAULT_FONTS
from thesis.text_diagnostics import read_rows, report, write_csv


PDF_DPI = 200


def dataset_partitions(args):
    if args.splits:
        partitions, _, _ = load_frozen(args.splits, args.dataset_root)
        return partitions
    partitions = defaultdict(list)
    seen_ids, image_splits = set(), {}
    for row in read_rows(args.manifest):
        split, sample_id = row["split"], row["sample_id"]
        if split not in PARTITIONS or not sample_id or sample_id in seen_ids:
            raise ValueError(f"Invalid split or duplicate sample ID: {split}, {sample_id}")
        seen_ids.add(sample_id)
        image = resolve_relative(args.dataset_root, row["image_path"])
        digest = file_hash(image)
        if image_splits.setdefault(digest, split) != split:
            raise ValueError(f"Identical source image occurs across splits: {sample_id}")
        text = row.get("text")
        if text is None or not text.strip():
            if not row.get("label_path"):
                raise ValueError(f"Missing transcript for {sample_id}")
            text = read_literal(resolve_relative(args.dataset_root, row["label_path"]))
        if not text.strip() or text.strip().casefold() == "ignore":
            raise ValueError(f"Invalid transcript for {sample_id}")
        partitions[split].append(dict(sample_id=sample_id, image_path=row["image_path"], text=text))
    return partitions


def compose_lines(lines, gap=18, padding=8):
    canvas = Image.new("L", (max(line.width for line in lines) + 2 * padding,
                              sum(line.height for line in lines) + gap * (len(lines) - 1) + 2 * padding), 255)
    y = padding
    for line in lines:
        canvas.paste(line, (canvas.width - padding - line.width, y))
        y += line.height + gap
    return canvas


def fit_canvas(image, size):
    image = ImageOps.contain(image.convert("L"), size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", size, 255)
    canvas.paste(image, (size[0] - image.width, (size[1] - image.height) // 2))
    return canvas


def target_image(text, renderer):
    lines = []
    for line in text.splitlines():
        if not line.strip():
            lines.append(Image.new("L", (1, 35), 255))
            continue
        image, _ = renderer.render(line.expandtabs(), random.Random(0), max_width=10000)
        image = image.convert("L")
        box = ImageChops.difference(image, Image.new("L", image.size, image.getpixel((0, 0)))).getbbox()
        if box is None:
            raise ValueError(f"Transcript line rendered without ink: {line!r}")
        lines.append(image.crop(box))
    return compose_lines(lines)


def image_tensor(image):
    import numpy as np
    import torch

    return torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0).div_(127.5).sub_(1)


def source_tensor(path, size):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        return image_tensor(fit_canvas(Image.alpha_composite(background, rgba), size))


class TrainingPairs:
    def __init__(self, rows, root, size, renderer, layout):
        self.rows = rows
        self.root = root
        self.size = size
        self.targets = []
        for row in rows:
            text = row["text"]
            if layout == "line":
                text = " ".join(text.split())
            try:
                self.targets.append(fit_canvas(target_image(text, renderer), size))
            except ValueError as error:
                raise ValueError(f"{row['sample_id']}: {error}") from error

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path = resolve_relative(self.root, self.rows[index]["image_path"])
        return source_tensor(path, self.size), image_tensor(self.targets[index])


def train(args):
    import torch
    from torch.utils.data import DataLoader
    from thesis.palette_diffusion import Diffusion, PaletteUNet

    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    size = (args.width or 512, args.height or (64 if args.layout == "line" else 704))
    if any(d < 16 or d % 4 for d in size):
        raise ValueError("Canvas dimensions must be multiples of four and at least 16")
    rows = dataset_partitions(args).get("train", [])
    if not rows:
        raise ValueError("Training split is empty")
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = TrainingPairs(rows, args.dataset_root, size, ArabicRenderer(args.font_dir), args.layout)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    model = PaletteUNet(args.channels).to(device)
    diffusion = Diffusion(args.diffusion_steps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        for source, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = diffusion.loss(model, source.to(device), target.to(device))
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(source)
        print(f"Epoch {epoch}/{args.epochs}  denoising MSE {total / len(data):.6f}", flush=True)
    checkpoint = dict(version=1, channels=args.channels, diffusion_steps=args.diffusion_steps,
                      size=size, layout=args.layout, model=model.state_dict(), epochs=args.epochs,
                      train_samples=len(data), seed=args.seed)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(checkpoint, temporary)
        os.replace(temporary, args.output)
    finally:
        temporary.unlink(missing_ok=True)


class Generator:
    def __init__(self, args):
        import torch
        from thesis.palette_diffusion import Diffusion, PaletteUNet

        self.torch = torch
        self.device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint["version"] != 1:
            raise ValueError("Unsupported Palette checkpoint version")
        self.model = PaletteUNet(checkpoint["channels"]).to(self.device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.diffusion = Diffusion(checkpoint["diffusion_steps"]).to(self.device)
        self.size, self.layout = checkpoint["size"], checkpoint["layout"]
        self.steps = args.steps if args.steps is not None else min(50, checkpoint["diffusion_steps"])

    def image(self, path, seed):
        source = source_tensor(path, self.size).unsqueeze(0).to(self.device)
        random_source = self.torch.Generator(device=self.device).manual_seed(seed)
        generated = self.diffusion.sample(self.model, source, self.steps, random_source)
        pixels = ((generated[0, 0] + 1) * 127.5).round().byte().cpu().numpy()
        return Image.fromarray(pixels)


def write_pdf(path, pages):
    import pymupdf

    if path.suffix.lower() != ".pdf":
        raise ValueError("PDF output must use a .pdf extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open() as document:
        for image in pages:
            page = document.new_page(width=image.width * 72 / PDF_DPI, height=image.height * 72 / PDF_DPI)
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                page.insert_image(page.rect, stream=buffer.getvalue())
        document.save(path, deflate=True)


def read_image_text(image, *, tesseract="tesseract", language="ara", psm=6):
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        try:
            result = subprocess.run([tesseract, "stdin", "stdout", "-l", language, "--psm", str(psm)],
                                    input=buffer.getvalue(), capture_output=True, check=True)
        except FileNotFoundError as error:
            raise RuntimeError("Install Tesseract with Arabic language data or set --tesseract to its executable") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError(error.stderr.decode("utf-8", errors="replace").strip()) from error
    return result.stdout.decode("utf-8").strip()


def read_document(path, **options):
    if path.suffix.lower() != ".pdf":
        with Image.open(path) as image:
            return read_image_text(ImageOps.exif_transpose(image), **options)

    import pymupdf

    with pymupdf.open(path) as document:
        pages = []
        for page in document:
            pix = page.get_pixmap(dpi=PDF_DPI, colorspace=pymupdf.csGRAY)
            image = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            pages.append(read_image_text(image, **options))
        return "\n".join(pages)


def ocr_options(args, default_psm):
    return dict(tesseract=args.tesseract, language=args.language,
                psm=args.psm if args.psm is not None else default_psm)


def generate(args):
    generator = Generator(args)
    pages = [generator.image(path, args.seed + index) for index, path in enumerate(args.images)]
    if generator.layout == "line" and len(pages) > 1:
        pages = [compose_lines(pages, gap=4)]
    write_pdf(args.output, pages)


def evaluate(args):
    rows = dataset_partitions(args).get(args.split, [])
    if not rows:
        raise ValueError(f"Split is empty: {args.split}")
    generator = Generator(args)
    options = ocr_options(args, 7 if generator.layout == "line" else 6)
    predictions = []
    for index, row in enumerate(rows):
        source = resolve_relative(args.dataset_root, row["image_path"])
        path = args.output / "pdfs" / f"{index + 1:06d}.pdf"
        write_pdf(path, [generator.image(source, args.seed + index)])
        try:
            prediction = read_document(path, **options)
        except RuntimeError as error:
            raise RuntimeError(f"OCR failed for {row['sample_id']} ({path}): {error}") from error
        predictions.append(dict(sample_id=row["sample_id"], model=args.checkpoint.stem,
                                reference=row["text"], prediction=prediction,
                                pdf=path.relative_to(args.output).as_posix()))
        print(f"Scored {index + 1}/{len(rows)}", flush=True)
    write_csv(args.output / "predictions.csv", predictions[0].keys(), predictions)
    report(predictions, args.output, mode=args.normalization)


def read_command(args):
    text = read_document(args.document, **ocr_options(args, 6))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text + "\n", encoding="utf-8")
    if args.reference:
        report([dict(reference=read_literal(args.reference), prediction=text, sample_id=args.document.name)],
               args.report_dir, mode=args.normalization)


def dataset_args(parser):
    parser.add_argument("--dataset-root", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--splits", type=Path, help="Existing frozen split directory")
    source.add_argument("--manifest", type=Path, help="Explicit train/validation/test manifest")


def sampling_args(parser):
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", default=42, type=int)


def ocr_args(parser):
    parser.add_argument("--tesseract", default="tesseract")
    parser.add_argument("--language", default="ara")
    parser.add_argument("--psm", type=int)
    parser.add_argument("--normalization", default="standard", choices=("standard", "arabic-light", "raw"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    dataset_args(fit)
    fit.add_argument("--output", required=True, type=Path)
    fit.add_argument("--layout", choices=("line", "page"), default="line")
    fit.add_argument("--font-dir", type=Path, default=DEFAULT_FONTS / "amiri")
    fit.add_argument("--width", type=int)
    fit.add_argument("--height", type=int)
    fit.add_argument("--channels", type=int, default=32)
    fit.add_argument("--diffusion-steps", type=int, default=1000)
    fit.add_argument("--epochs", type=int, default=20)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--device")
    fit.add_argument("--seed", type=int, default=42)
    fit.set_defaults(run=train)
    sample = commands.add_parser("generate")
    sampling_args(sample)
    sample.add_argument("images", type=Path, nargs="+")
    sample.add_argument("--output", required=True, type=Path)
    sample.set_defaults(run=generate)
    evaluation = commands.add_parser("evaluate")
    dataset_args(evaluation)
    sampling_args(evaluation)
    ocr_args(evaluation)
    evaluation.add_argument("--split", choices=PARTITIONS, default="test")
    evaluation.add_argument("--output", required=True, type=Path)
    evaluation.set_defaults(run=evaluate)
    reader = commands.add_parser("read")
    ocr_args(reader)
    reader.add_argument("document", type=Path)
    reader.add_argument("--output", type=Path, required=True)
    reader.add_argument("--reference", type=Path)
    reader.add_argument("--report-dir", type=Path)
    reader.set_defaults(run=read_command)
    args = parser.parse_args()
    if args.command == "read" and bool(args.reference) != bool(args.report_dir):
        parser.error("--reference and --report-dir must be supplied together")
    args.run(args)


if __name__ == "__main__":
    main()
