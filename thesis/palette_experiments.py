"""Notebook-held-out Palette experiments with staged KHATT transfer."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import subprocess
from types import SimpleNamespace

from PIL import Image, ImageOps

from pretrained_ocr.metrics import edit_distance, normalize
from thesis.diffusion.data import audit_dataset, digest_bytes, file_hash, json_bytes, resolve_relative
from thesis.diffusion.tokenizer import read_literal
from thesis.khatt_transfer.data import load_prepared, pixel_hash, split_children
from thesis.khatt_transfer.locking import run_lock
from thesis.palette_documents import (
    DEFAULT_FONTS, Generator, PaletteRenderer, TrainingPairs, evaluate_rows, fit_canvas,
    ocr_args, ocr_options, read_image_text, sample_image, save_checkpoint, source_tensor,
    target_image, train_epoch,
)
from thesis.text_diagnostics import write_csv


ARMS = {"children-only": 0, "khatt-30": 30, "khatt-50": 50, "khatt-70": 70, "khatt-100": 100}
PARTITIONS = ("train", "validation", "test")
VERSION = 1


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(json_bytes(data))
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(args):
    with run_lock(args.study):
        snapshot = args.study / "children.json"
        if snapshot.exists():
            raise FileExistsError(f"Study split already exists: {snapshot}")
        writer_map = read_json(args.writer_map) if args.writer_map else None
        audit = audit_dataset(args.children_root)
        issues = audit["issues"]
        fatal = [row for row in issues if row["reason"] not in
                 {"empty label", "label contains ignore (existing dataset exclusion convention)"}]
        if fatal:
            raise ValueError(f"{len(fatal)} input issues. Examples: {fatal[:5]}")
        excluded = set()
        for group in audit["duplicates"]:
            if group["conflicting_labels"] and args.exclude_conflicting_duplicates:
                excluded.update(group["sample_ids"])
        issues.extend({"sample_id": sid, "reason": "conflicting labels for identical pixels"}
                      for sid in sorted(excluded))
        records = [row for row in audit["records"] if row["sample_id"] not in excluded]
        parts = split_children(records, "notebook", writer_map, args.split_seed,
                               args.validation_fraction, args.test_fraction)
        args.study.mkdir(parents=True, exist_ok=True)
        save_json(snapshot, dict(version=VERSION, root=str(args.children_root.resolve()),
                                 seed=args.split_seed, grouping="writer-map" if writer_map else "notebook",
                                 writer_map_sha256=file_hash(args.writer_map) if args.writer_map else None,
                                 validation_fraction=args.validation_fraction, test_fraction=args.test_fraction,
                                 dataset_fingerprint=audit["fingerprint"],
                                 exclusions=issues, parts=parts))
    print("Children split:", {key: len(value) for key, value in parts.items()}, flush=True)
    print(f"Recorded exclusions: {len(issues)}", flush=True)


def children_snapshot(study):
    path = study / "children.json"
    value = read_json(path)
    if value["version"] != VERSION:
        raise ValueError("Unsupported Palette study snapshot")
    root = Path(value["root"])
    parts = value["parts"]
    owners = {}
    ids = set()
    for name in PARTITIONS:
        if not parts.get(name):
            raise ValueError(f"Empty children partition: {name}")
        for row in parts[name]:
            sid = row["sample_id"]
            if sid in ids or owners.setdefault(row["pixels_sha256"], name) != name:
                raise ValueError(f"Children split overlap: {sid}")
            ids.add(sid)
            for field, hash_field in (("image_path", "image_sha256"), ("label_path", "label_sha256")):
                if file_hash(resolve_relative(root, row[field])) != row[hash_field]:
                    raise ValueError(f"Children input changed since preparation: {sid} ({field})")
            if read_literal(resolve_relative(root, row["label_path"])) != row["text"]:
                raise ValueError(f"Children transcript changed since preparation: {sid}")
    return root, parts, file_hash(path)


def khatt_snapshot(root):
    metadata, _, parts = load_prepared(root)
    if metadata["stage"] != "khatt":
        raise ValueError(f"Expected prepared KHATT train and validation at {root}")
    for rows in parts.values():
        for row in rows:
            # The preparer already restored the mirror's logical text order.
            row["text"] = row["source_text"]
    return parts


def check_khatt(args):
    parts = khatt_snapshot(args.khatt_root)
    print("Prepared KHATT verified:", {name: len(rows) for name, rows in parts.items()}, flush=True)


def khatt_subsets(rows, seed):
    order = sorted(rows, key=lambda row: row["sample_id"])
    random.Random(seed).shuffle(order)
    return {part: order[:math.ceil(len(order) * part / 100)] for part in ARMS.values() if part}


def validation_rows(rows, limit, seed):
    order = sorted(rows, key=lambda row: row["sample_id"])
    random.Random(seed).shuffle(order)
    return order[:limit] if limit else order


def check_ocr(options):
    try:
        result = subprocess.run([options["tesseract"], "--list-langs"], capture_output=True,
                                encoding="utf-8", errors="replace", check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError("Tesseract is unavailable. Set PATH/TESSDATA_PREFIX or pass --tesseract.") from error
    available = {line.strip() for line in result.stdout.splitlines()}
    missing = set(options["language"].split("+")) - available
    if missing:
        raise RuntimeError(f"Tesseract language data missing: {', '.join(sorted(missing))}")


def validate(model, diffusion, source_rows, root, settings, device):
    model.eval()
    edits = chars = 0
    for index, row in enumerate(source_rows):
        source = source_tensor(resolve_relative(root, row["image_path"]), tuple(settings["size"]))
        image = sample_image(model, diffusion, source, settings["steps"], settings["seed"] + index, device)
        reference = normalize(row["text"], settings["normalization"])
        prediction = normalize(read_image_text(image, **settings["ocr"]), settings["normalization"])
        edits += edit_distance(reference, prediction)
        chars += len(reference)
    if not chars:
        raise ValueError("Validation set contains no scorable characters")
    return edits / chars


def font_config(args):
    directories = (args.font_dir, DEFAULT_FONTS, *args.fallback_font_dir)
    return {str(path.resolve()): file_hash(path)
            for directory in directories for path in sorted(directory.rglob("*"))
            if path.suffix.lower() in {".ttf", ".otf"} and path.is_file()}


def stage_settings(args):
    return dict(
        version=VERSION, channels=args.channels, diffusion_steps=args.diffusion_steps,
        size=[args.width, args.height], steps=args.sampling_steps, seed=args.seed,
        batch_size=args.batch_size, patience=args.patience, min_delta=args.min_delta,
        max_epochs=args.max_epochs, validation_limit=args.validation_limit, ink_weight=args.ink_loss_weight,
        normalization=args.normalization, ocr=ocr_options(args, 7), fonts=font_config(args),
    )


def cpu_weights(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def update_selection(state, score, model, settings, epoch):
    if state["best_cer"] is None or score < state["best_cer"]:
        state.update(best_cer=score, best_epoch=epoch, best_model=cpu_weights(model))
    if state["anchor"] is None or score < state["anchor"] - settings["min_delta"]:
        state.update(anchor=score, stale=0)
    else:
        state["stale"] += 1


def fit_stage(folder, root, train, val, settings, renderer, device, lr, initial=None):
    import torch
    from torch.utils.data import DataLoader
    from thesis.palette_diffusion import Diffusion, PaletteUNet

    folder.mkdir(parents=True, exist_ok=True)
    latest, best = folder / "last.pt", folder / "best.pt"
    source = dict(settings, lr=lr, initial=file_hash(initial) if initial else None,
                  train=digest_bytes(json_bytes(train)), validation=digest_bytes(json_bytes(val)))
    torch.manual_seed(settings["seed"])
    model = PaletteUNet(settings["channels"]).to(device)
    diffusion = Diffusion(settings["diffusion_steps"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=.5, patience=max(0, settings["patience"] // 3 - 1),
        threshold=settings["min_delta"], threshold_mode="abs", min_lr=lr / 32,
    )
    state = dict(binding=source, history=[], best_cer=None, anchor=None, stale=0, stop_reason=None)
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["binding"] != source:
            raise ValueError(f"Stage settings or inputs changed: {folder}. Use a new study.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    elif initial:
        model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True)["model"])

    if state["stop_reason"] is None:
        pairs = TrainingPairs(train, root, tuple(settings["size"]), renderer, "line")
        loader = DataLoader(pairs, batch_size=settings["batch_size"], shuffle=True)
        while state["stop_reason"] is None:
            epoch = len(state["history"]) + 1
            torch.manual_seed(settings["seed"] + epoch)
            loss = train_epoch(model, diffusion, optimizer, loader, device,
                               ink_weight=settings["ink_weight"])
            score = validate(model, diffusion, val, root, settings, device)
            if not math.isfinite(loss) or not math.isfinite(score):
                raise ValueError(f"Non-finite training loss or validation CER at {folder}, epoch {epoch}")
            update_selection(state, score, model, settings, epoch)
            scheduler.step(score)
            state["history"].append(dict(epoch=epoch, mse=loss, validation_cer=score,
                                         next_lr=optimizer.param_groups[0]["lr"]))
            if state["stale"] >= settings["patience"]:
                state["stop_reason"] = "validation_plateau"
            elif settings["max_epochs"] and epoch >= settings["max_epochs"]:
                state["stop_reason"] = "epoch_cap"
            state.update(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
            save_checkpoint(latest, state)
            print(f"{folder.parent.name}/{folder.name} epoch {epoch}: "
                  f"MSE {loss:.5f}, validation CER {score:.2%}, stale {state['stale']}", flush=True)
    if not best.is_file():
        save_checkpoint(best, dict(version=1, channels=settings["channels"],
                                   diffusion_steps=settings["diffusion_steps"], size=settings["size"],
                                   layout="line", model=state["best_model"], epochs=state["best_epoch"],
                                   train_samples=len(train), seed=settings["seed"]))
    save_json(folder / "training.json", dict(
        best_epoch=state["best_epoch"], best_validation_cer=state["best_cer"],
        stop_reason=state["stop_reason"], train_samples=len(train), validation_samples=len(val),
        history=state["history"], train_ids=[row["sample_id"] for row in train],
        validation_ids=[row["sample_id"] for row in val],
    ))
    print(f"{folder}: {state['stop_reason']}, best epoch {state['best_epoch']}", flush=True)
    return best


def selected_arms(name):
    return list(ARMS) if name == "all" else [name]


def verify_cross_domain(khatt, children, child_root):
    fingerprints = {row["pixels_sha256"] for rows in khatt.values() for row in rows}
    for rows in children.values():
        for row in rows:
            with Image.open(resolve_relative(child_root, row["image_path"])) as image:
                if pixel_hash(image) in fingerprints:
                    raise ValueError(f"KHATT overlaps the children dataset: {row['sample_id']}")


def train(args):
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run inside a Slurm GPU allocation or choose --device cpu.")
    settings = stage_settings(args)
    check_ocr(settings["ocr"])
    child_root, children, snapshot_hash = children_snapshot(args.study)
    arms = selected_arms(args.arm)
    if any(ARMS[name] for name in arms):
        khatt = khatt_snapshot(args.khatt_root)
        verify_cross_domain(khatt, children, child_root)
        subsets = khatt_subsets(khatt["train"], args.seed)
        khatt_val = validation_rows(khatt["validation"], args.validation_limit, args.seed)
    renderer = PaletteRenderer(args.font_dir, args.fallback_font_dir)
    child_val = validation_rows(children["validation"], args.validation_limit, args.seed)
    device = torch.device(args.device)
    for arm in arms:
        folder = args.study / arm
        with run_lock(folder):
            folder.mkdir(parents=True, exist_ok=True)
            config_path = folder / "run.json"
            config = dict(settings=settings, split=snapshot_hash,
                          khatt_lr=args.khatt_lr, children_lr=args.children_lr,
                          initial_lr=args.baseline_lr)
            if config_path.is_file() and read_json(config_path) != config:
                raise ValueError(f"Arm configuration changed: {folder}. Use a new study.")
            save_json(config_path, config)
            initial = None
            if ARMS[arm]:
                initial = fit_stage(folder / "khatt", args.khatt_root, subsets[ARMS[arm]],
                                    khatt_val, settings, renderer, device, args.khatt_lr)
            lr = args.children_lr if initial else args.baseline_lr
            fit_stage(folder / "children", child_root, children["train"], child_val,
                      settings, renderer, device, lr, initial)


def test(args):
    root, parts, split_hash = children_snapshot(args.study)
    arms = selected_arms(args.arm)
    for arm in arms:
        if not (args.study / arm / "children/best.pt").is_file():
            raise ValueError(f"Finish training the children stage for {arm} before running the test.")
    configs = {arm: read_json(args.study / arm / "run.json") for arm in arms}
    common = configs[arms[0]]
    if any(config != common for config in configs.values()) or common["split"] != split_hash:
        raise ValueError("A comparison requires the same study split and experiment settings for every arm")
    check_ocr(common["settings"]["ocr"])
    results = []
    for arm in arms:
        folder = args.study / arm
        with run_lock(folder):
            settings = common["settings"]
            checkpoint = folder / "children" / "best.pt"
            output = folder / "test"
            completion = output / "completed.json"
            binding = dict(checkpoint=file_hash(checkpoint), split=split_hash, settings=settings,
                           device=args.device)
            if completion.is_file():
                saved = read_json(completion)
                if saved["binding"] != binding:
                    raise ValueError(f"Completed test inputs changed: {arm}")
                result = saved["result"]
            else:
                generator = Generator(SimpleNamespace(
                    checkpoint=checkpoint, device=args.device, steps=settings["steps"]))
                result = evaluate_rows(
                    parts["test"], root, output, arm,
                    lambda path, row, index: generator.image(path, settings["seed"] + index),
                    settings["ocr"], settings["normalization"], export_text=True,
                )
                save_json(completion, dict(binding=binding, result=result))
            results.append(dict(arm=arm, **result))
    if args.arm == "all":
        write_csv(args.study / "comparison.csv", results[0].keys(),
                  sorted(results, key=lambda row: row["cer"]))


def controls(args):
    root, parts, _ = children_snapshot(args.study)
    rows = parts[args.split]
    renderer = PaletteRenderer(args.font_dir, args.fallback_font_dir)
    size = (args.width, args.height)
    output = args.study / f"controls-{args.split}"
    options = ocr_options(args, 7)
    check_ocr(options)

    def raw_image(path, row, index):
        with Image.open(path) as image:
            return fit_canvas(ImageOps.exif_transpose(image), size)

    def rendered_reference(path, row, index):
        return fit_canvas(target_image(" ".join(row["text"].split()), renderer), size)

    with run_lock(output):
        for name, method in (("raw-handwriting", raw_image), ("rendered-reference", rendered_reference)):
            evaluate_rows(rows, root, output / name, name, method, options, args.normalization,
                          export_text=True)


def add_canvas(parser):
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--font-dir", type=Path, default=DEFAULT_FONTS / "amiri")
    parser.add_argument("--fallback-font-dir", type=Path, action="append", default=[])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prepare_args = sub.add_parser("prepare", help="Audit and reserve one children split for every arm")
    prepare_args.add_argument("--children-root", type=Path, required=True)
    prepare_args.add_argument("--writer-map", type=Path, help="Optional JSON mapping sample IDs to verified writer IDs")
    prepare_args.add_argument("--exclude-conflicting-duplicates", action="store_true",
                              help="Exclude and record groups of identical images with contradictory labels")
    prepare_args.add_argument("--split-seed", type=int, default=42)
    prepare_args.add_argument("--validation-fraction", type=float, default=.1)
    prepare_args.add_argument("--test-fraction", type=float, default=.2)
    prepare_args.set_defaults(run=prepare)
    check = sub.add_parser("check-khatt", help="Verify existing local KHATT, without downloading")
    check.set_defaults(run=check_khatt)
    fit = sub.add_parser("train", help="Train or resume each selected arm until validation plateaus")
    fit.set_defaults(run=train)
    fit.add_argument("--channels", type=int, default=32)
    fit.add_argument("--diffusion-steps", type=int, default=1000)
    fit.add_argument("--sampling-steps", type=int, default=25)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--patience", type=int, default=8)
    fit.add_argument("--min-delta", type=float, default=.002)
    fit.add_argument("--max-epochs", type=int, help="Optional cap per stage")
    fit.add_argument("--validation-limit", type=int, default=128, help="Fixed sample of each validation set, 0 for all")
    fit.add_argument("--ink-loss-weight", type=float, default=0,
                     help="Additional weight on darker target pixels, e.g. 2")
    fit.add_argument("--khatt-lr", type=float, default=1e-4)
    fit.add_argument("--children-lr", type=float, default=5e-5)
    fit.add_argument("--baseline-lr", type=float, default=1e-4)
    evaluation = sub.add_parser("test", help="Export and score PDFs on the same held-out children test set")
    evaluation.set_defaults(run=test)
    control = sub.add_parser("controls", help="Measure OCR on source photos and on perfectly typeset targets")
    control.add_argument("--split", choices=("validation", "test"), default="validation")
    control.set_defaults(run=controls)
    for command in (prepare_args, fit, evaluation, control):
        command.add_argument("--study", required=True, type=Path)
    for command in (check, fit):
        command.add_argument("--khatt-root", type=Path, default=Path("thesis/transfer_artifacts/khatt_data"))
    for command in (fit, evaluation):
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        command.add_argument("--arm", choices=("all", *ARMS), default="all")
    for command in (fit, control):
        add_canvas(command)
        ocr_args(command)
    args = parser.parse_args(argv)
    if args.action in ("train", "controls") and any(d < 16 or d % 4 for d in (args.width, args.height)):
        parser.error("Canvas dimensions must be multiples of four and at least 16")
    if args.action == "train" and (
        min(args.batch_size, args.patience, args.max_epochs if args.max_epochs is not None else 1) < 1
        or not 2 <= args.sampling_steps <= args.diffusion_steps
        or args.validation_limit < 0 or not math.isfinite(args.min_delta) or args.min_delta < 0
        or not math.isfinite(args.ink_loss_weight) or args.ink_loss_weight < 0
        or any(not math.isfinite(lr) or lr <= 0 for lr in (args.khatt_lr, args.children_lr, args.baseline_lr))
    ):
        parser.error("Invalid training, validation, sampling, or learning-rate settings")
    args.run(args)


if __name__ == "__main__":
    main()
