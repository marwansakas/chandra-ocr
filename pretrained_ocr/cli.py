"""Validate, run and compare the five pretrained line OCR baselines."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
import time
from statistics import median

from . import __version__
from .dataset import check_output_path, read_dataset, read_test_manifest, select_samples
from .metrics import DEFAULT_NORMALIZATION, aggregate, letter_error_rates, normalize, score
from .image_processing import IMAGE_MODES
from .models import load_backend
from .registry import MODELS

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT / "thesis/datasets/ground_truth_lines"
DEFAULT_OUTPUT = PROJECT / "thesis/predictions/pretrained"


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def packages():
    result = {"python": sys.version.split()[0], "pretrained_ocr": __version__}
    for name in ("torch", "torchvision", "transformers", "pillow", "paddleocr", "paddlepaddle", "paddlepaddle-gpu"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            pass
    return result


def load_selection(args):
    split = read_test_manifest(args.test_manifest) if args.test_manifest else None
    if split and args.manifest:
        raise ValueError("Use only one of --test-manifest and --manifest")
    samples, skipped = read_dataset(args.dataset, sample_ids=split["sample_ids"] if split else None)
    if args.manifest:
        root = args.dataset.resolve()
        by_path = {sample.image: sample for sample in samples}
        selected_paths = []
        for line in args.manifest.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            path = (root / line.split("\t", 1)[0]).resolve()
            if not path.is_relative_to(root) or path not in by_path:
                raise ValueError(f"Manifest contains an invalid or unlabeled image: {path}")
            if path in selected_paths:
                raise ValueError(f"Duplicate image in manifest: {path}")
            selected_paths.append(path)
        samples = [by_path[path] for path in selected_paths]
    selected = select_samples(samples, args.start_line, args.limit)
    if split:
        print(f"Held-out manifest: {split['path']} ({len(split['sample_ids'])} samples)")
    print(f"Dataset: {args.dataset.resolve()}\nEligible: {len(samples)}; selected: {len(selected)}; skipped: {len(skipped)}")
    return selected, skipped, split


def validate(args):
    samples, skipped, _ = load_selection(args)
    counts = {}
    for item in skipped:
        counts[item["reason"]] = counts.get(item["reason"], 0) + 1
    print(json.dumps({"skipped": counts, "first_sample": samples[0].sample_id}, ensure_ascii=True))
    if args.check_images:
        from PIL import Image
        for sample in samples:
            with Image.open(sample.image) as image:
                image.verify()
        print(f"Verified {len(samples)} image files.")
    return 0


def write_reports(output, rows, context):
    # Failures are empty predictions in the primary score so coverage cannot inflate accuracy.
    successful = [row for row in rows if row["status"] == "ok"]
    summary = dict(context)
    per_letter = letter_error_rates(rows, context.get("letter_error_normalization", context["normalization"]))
    summary.update(
        completed_samples=len(rows), successful_samples=len(successful),
        failed_samples=len(rows) - len(successful),
        token_limit_samples=sum(row["hit_token_limit"] for row in rows),
        metrics=aggregate(rows), successful_only_metrics=aggregate(successful), letter_error_rates=per_letter,
        performance=performance_metrics(rows),
    )
    dump_json(output / "run_summary.json", summary)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    columns = ["sample_id", "status", "reference", "prediction", "raw_prediction", "cer", "wer", "exact_match",
               "char_precision", "char_recall", "char_f1", "word_precision", "word_recall", "word_f1",
               "smith_waterman_similarity", "text_alignment_similarity",
               "reference_chars", "reference_words", "predicted_chars", "predicted_words",
               "char_correct", "word_correct", "char_substitutions", "char_deletions", "char_insertions",
               "word_substitutions", "word_deletions", "word_insertions", "char_edits", "word_edits",
               "seconds", "hit_token_limit", "error"]
    with (output / "scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with (output / "sentences_by_cer.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rank", *columns], extrasaction="ignore")
        writer.writeheader()
        ranked = sorted(rows, key=lambda row: (row["cer"] is None, row["cer"] if row["cer"] is not None else 0, row.get("sample_id", "")))
        for rank, row in enumerate(ranked, 1):
            writer.writerow({**row, "rank": rank})
    with (output / "letter_error_rates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("letter", "appearances", "correct_guesses", "errors", "error_rate", "error_percentage", "predicted_appearances"))
        writer.writeheader()
        writer.writerows(per_letter)
    return summary


def performance_metrics(rows):
    seconds = sorted(row["seconds"] for row in rows if row.get("seconds") is not None)
    if not seconds:
        return {"timed_samples": 0, "total_seconds": 0, "mean_seconds": None,
                "median_seconds": None, "p95_seconds": None, "samples_per_second": None,
                "reference_chars_per_second": None}
    total = sum(seconds)
    p95 = seconds[min(len(seconds) - 1, max(0, int(len(seconds) * 0.95 + 0.999999) - 1))]
    return {
        "timed_samples": len(seconds), "total_seconds": total,
        "mean_seconds": total / len(seconds), "median_seconds": median(seconds), "p95_seconds": p95,
        "samples_per_second": len(seconds) / total if total else None,
        "reference_chars_per_second": sum(row["reference_chars"] for row in rows) / total if total else None,
    }


def display_prediction(text):
    """Return the accent-free transcription shown in prediction reports."""
    return normalize(text, DEFAULT_NORMALIZATION)


def run(args):
    spec = MODELS[args.model]
    output_root = DEFAULT_OUTPUT / "held_out" if args.test_manifest else DEFAULT_OUTPUT
    output = (args.output or output_root / spec.key).resolve()
    check_output_path(args.dataset, output)
    samples, skipped, split = load_selection(args)
    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.paddle_model_dir and (args.model != "paddle-arabic" or not args.paddle_model_dir.is_dir()):
        raise ValueError("--paddle-model-dir requires paddle-arabic and an existing exported model directory")
    if args.dry_run:
        print(f"Model: {spec.name}\nCheckpoint: {spec.checkpoint}\nOutput: {output}\nNo weights loaded.")
        return 0
    config = {"model": asdict(spec), "device": args.device, "dtype": args.dtype,
              "attention": args.attention, "max_new_tokens": args.max_new_tokens,
              "normalization": args.normalization, "dataset": str(args.dataset.resolve()),
              "image_mode": args.image_mode,
              "manifest": str(args.manifest.resolve()) if args.manifest else None,
              "paddle_model_dir": str(args.paddle_model_dir.resolve()) if args.paddle_model_dir else None,
              "implementation_version": __version__}
    if split:
        config["test_manifest"] = {key: split[key] for key in ("path", "sha256")}
    config_path = output / "run_config.json"
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise ValueError(f"Output already contains files. Use --resume or a new --output: {output}")
        if not config_path.is_file() or json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Existing run configuration differs; use a new --output directory")
    output.mkdir(parents=True, exist_ok=True)
    dump_json(config_path, config)
    dump_json(output / "skipped_samples.json", skipped)
    fingerprints = {sample.sample_id: sample.fingerprint() for sample in samples}
    context = {
        "model": spec.key, "model_name": spec.name, "config": config,
        "dataset_fingerprint": digest(fingerprints), "selected_samples": len(samples),
        "skipped_samples": len(skipped), "normalization": args.normalization,
        "started_utc": datetime.now(timezone.utc).isoformat(), "packages": packages(),
        "status": "running", "failure_policy": "score_failed_samples_as_empty_predictions",
    }
    rows, backend = [], None
    # Write a non-complete status before loading weights; crashes must not leave a completed report.
    write_reports(output, rows, context)
    try:
        for index, sample in enumerate(samples, 1):
            sample_output = output / "samples" / sample.sample_id
            record_path = sample_output / "metadata.json"
            cached = None
            if args.resume and record_path.is_file():
                cached = json.loads(record_path.read_text(encoding="utf-8"))
                if cached["input_fingerprint"] != fingerprints[sample.sample_id]:
                    raise ValueError(f"Sample changed since the saved prediction: {sample.sample_id}. Use a new --output.")
            if cached and cached["status"] == "ok":
                row = cached
                row["raw_prediction"] = row.get("raw_prediction", row["prediction"])
                row["prediction"] = display_prediction(row["raw_prediction"])
                row.update(score(sample.reference, row["raw_prediction"], args.normalization))
            else:
                if backend is None:
                    print(f"Loading {spec.name}: {spec.checkpoint}", flush=True)
                    backend = load_backend(spec, args)
                    context["backend"] = backend.info
                start = time.perf_counter()
                try:
                    generated = backend.predict(sample.image)
                    row = {"raw_prediction": generated.text, "prediction": display_prediction(generated.text),
                           "status": "ok", "error": "", "generated_tokens": generated.generated_tokens,
                           "hit_token_limit": generated.hit_token_limit, "confidence": generated.confidence}
                except Exception as error:
                    row = {"raw_prediction": "", "prediction": "", "status": "error", "error": f"{type(error).__name__}: {error}",
                           "generated_tokens": None, "hit_token_limit": False, "confidence": None}
                    print(f"Failed {sample.sample_id}: {row['error']}", file=sys.stderr, flush=True)
                row.update(sample_id=sample.sample_id, image_path=str(sample.image), reference=sample.reference,
                           input_fingerprint=fingerprints[sample.sample_id], seconds=time.perf_counter() - start,
                           backend=backend.info)
                row.update(score(sample.reference, row["raw_prediction"], args.normalization))
                sample_output.mkdir(parents=True, exist_ok=True)
                (sample_output / "prediction.txt").write_text(row["prediction"], encoding="utf-8")
                dump_json(record_path, row)
            rows.append(row)
            print(f"[{index}/{len(samples)}] {sample.sample_id}: {row['status']}" +
                  (" (token limit reached)" if row["hit_token_limit"] else ""), flush=True)
        context["status"] = "complete"
    except BaseException:
        context["status"] = "interrupted"
        raise
    finally:
        context["finished_utc"] = datetime.now(timezone.utc).isoformat()
        summary = write_reports(output, rows, context)
    metrics = summary["metrics"]
    performance = summary["performance"]
    print(f"CER: {percent(metrics['cer'])}; WER: {percent(metrics['wer'])}; "
          f"character F1: {percent(metrics['char_f1'])}; word F1: {percent(metrics['word_f1'])}; "
          f"exact lines: {percent(metrics['exact_match_rate'])}")
    print("Character errors (substitutions/deletions/insertions): "
          f"{metrics['char_substitutions']}/{metrics['char_deletions']}/{metrics['char_insertions']}; "
          "word errors (substitutions/deletions/insertions): "
          f"{metrics['word_substitutions']}/{metrics['word_deletions']}/{metrics['word_insertions']}")
    print(f"Speed: median {format_seconds(performance['median_seconds'])}/line; "
          f"p95 {format_seconds(performance['p95_seconds'])}/line; "
          f"{format_rate(performance['reference_chars_per_second'])} reference chars/sec")
    print(f"Successful: {summary['successful_samples']}; failed: {summary['failed_samples']}\nReports: {output}")
    return 1 if summary["failed_samples"] else 0


def percent(value):
    return "n/a" if value is None else f"{100 * value:.2f}%"


def format_seconds(value):
    return "n/a" if value is None else f"{value:.3f}s"


def format_rate(value):
    return "n/a" if value is None else f"{value:.2f}"


def compare(args):
    paths = sorted(args.results.rglob("run_summary.json"))
    if not paths:
        raise ValueError(f"No */run_summary.json files in {args.results}")
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if any(item["status"] != "complete" for item in summaries):
        raise ValueError("Some runs are incomplete; resume them before comparing")
    identities = {(item["dataset_fingerprint"], item["normalization"]) for item in summaries}
    if len(identities) != 1:
        raise ValueError("Runs used different samples, input contents, or normalization. Compare matching runs only.")
    summaries.sort(key=lambda item: item["metrics"]["cer"] if item["metrics"]["cer"] is not None else float("inf"))
    lines = ["| Model | Checkpoint | Image mode | Lines | Failed | CER | WER | Char F1 | Word F1 | Exact lines | Token limit |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in summaries:
        metric = item["metrics"]
        checkpoint = item["config"].get("paddle_model_dir") or item["config"]["model"]["checkpoint"]
        image_mode = item["config"].get("image_mode", "rgb")
        lines.append(f"| {item['model_name']} | {checkpoint} | {image_mode} | {metric['samples']} | {item['failed_samples']} | "
                     f"{percent(metric['cer'])} | {percent(metric['wer'])} | {percent(metric['char_f1'])} | "
                     f"{percent(metric['word_f1'])} | {percent(metric['exact_match_rate'])} | "
                     f"{item['token_limit_samples']} |")
    report = "\n".join(lines) + "\n"
    (args.results / "comparison.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    for command in ("validate", "run"):
        child = sub.add_parser(command)
        child.add_argument("--dataset", "--input-root", type=Path, default=DEFAULT_DATASET)
        child.add_argument("--test-manifest", type=Path,
                           help="Evaluate only sample_id folders listed in an existing test.jsonl; no training")
        child.add_argument("--manifest", type=Path, help="Paddle test_list.txt; score adjacent ground-truth files")
        child.add_argument("--start-line", type=int, default=1, help="1-based index after deterministic sorting/filtering")
        child.add_argument("--limit", type=int)
        if command == "validate":
            child.add_argument("--check-images", action="store_true")
            child.set_defaults(func=validate)
        else:
            child.add_argument("--model", choices=MODELS, required=True)
            child.add_argument("--paddle-model-dir", type=Path, help="Exported PaddleOCR recognition model directory")
            child.add_argument("--image-mode", choices=IMAGE_MODES, default="rgb")
            child.add_argument("--output", type=Path)
            child.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N; Paddle also accepts gpu:N")
            child.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
            child.add_argument("--attention", choices=("eager", "sdpa"), default="eager")
            child.add_argument("--max-new-tokens", type=int, default=512)
            child.add_argument("--normalization", choices=("raw", "standard", "arabic-light"),
                               default=DEFAULT_NORMALIZATION,
                               help="scoring normalization (default: arabic-light, ignores Unicode accents, diacritics and tatweel)")
            child.add_argument("--resume", action="store_true")
            child.add_argument("--dry-run", action="store_true")
            child.set_defaults(func=run)
    child = sub.add_parser("compare")
    child.add_argument("--results", type=Path, default=DEFAULT_OUTPUT)
    child.set_defaults(func=compare)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
