"""Model-independent transcript metrics, letter errors and dataset inventory."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from html import escape
import json
from pathlib import Path
import unicodedata

from pretrained_ocr.metrics import aggregate, normalize, score
from thesis.diffusion.metrics import align
from thesis.diffusion.tokenizer import read_literal


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        if path.suffix.lower() in {".csv", ".tsv"}:
            yield from csv.DictReader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
        elif path.suffix.lower() == ".jsonl":
            for line in handle:
                if line.strip():
                    yield json.loads(line)
        else:
            raise ValueError("Expected a CSV, TSV or JSONL file")


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def letter_sequence(text):
    return "".join(c for c in text if unicodedata.category(c).startswith("L"))


def codepoint(character):
    return f"U+{ord(character):04X}"


def character_label(character):
    """Make whitespace and controls visible without changing the CSV value."""
    return {
        " ": "SPACE",
        "\t": "TAB",
        "\n": "LINE FEED",
        "\r": "CARRIAGE RETURN",
    }.get(character, character)


def write_histogram_chart(path, rows):
    """Write a self-contained, dependency-free chart for every observed character."""
    maximum = max((row["count"] for row in rows), default=1)
    bars = "\n".join(
        "<tr>"
        f"<td class=\"character\">{escape(character_label(row['character']))}</td>"
        f"<td>{row['codepoint']}</td><td>{escape(row['unicode_name'])}</td>"
        f"<td class=\"number\">{row['count']}</td>"
        f"<td><div class=\"bar\" style=\"width:{100 * row['count'] / maximum:.4f}%\"></div></td>"
        "</tr>"
        for row in rows
    )
    page = f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><title>Character histogram</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem; color: #172033; }}
table {{ border-collapse: collapse; width: 100%; max-width: 1100px; }}
th, td {{ border-bottom: 1px solid #d8deea; padding: .45rem .6rem; text-align: left; }}
th {{ position: sticky; top: 0; background: #f8faff; }}
.character {{ font-family: "Noto Naskh Arabic", "Segoe UI", sans-serif; font-size: 1.15rem; direction: auto; }}
.number {{ text-align: right; font-variant-numeric: tabular-nums; }}
.bar {{ height: 1rem; min-width: 2px; background: #2774ae; border-radius: 2px; }}
</style></head><body>
<h1>Character histogram</h1><p>{len(rows)} unique characters. Counts include every character selected by the command.</p>
<table><thead><tr><th>Character</th><th>Code point</th><th>Unicode name</th><th>Count</th><th>Relative frequency</th></tr></thead>
<tbody>{bars}</tbody></table></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def histogram(texts, output, *, all_characters=False, chart=None):
    counts = Counter()
    for text in texts:
        text = unicodedata.normalize("NFC", text)
        counts.update(text if all_characters else letter_sequence(text))
    total = sum(counts.values())
    fields = ("character", "codepoint", "unicode_name", "category", "count", "fraction")
    rows = [
        dict(character=c, codepoint=codepoint(c), unicode_name=unicodedata.name(c, ""),
             category=unicodedata.category(c), count=n, fraction=n / total)
        for c, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    write_csv(output, fields, rows)
    if chart:
        write_histogram_chart(chart, rows)
    return total, len(counts)


def chrf2(reference, prediction):
    """Mean character n-gram precision/recall, orders 1–6, then F2."""
    reference, prediction = "".join(reference.split()), "".join(prediction.split())
    if not reference or not prediction:
        return float(reference == prediction)
    precision = recall = 0.0
    orders = min(6, len(reference), len(prediction))
    for n in range(1, orders + 1):
        expected = Counter(reference[i:i+n] for i in range(len(reference) - n + 1))
        actual = Counter(prediction[i:i+n] for i in range(len(prediction) - n + 1))
        overlap = sum((expected & actual).values())
        precision += overlap / sum(actual.values())
        recall += overlap / sum(expected.values())
    precision, recall = precision / orders, recall / orders
    return 5 * precision * recall / (4 * precision + recall) if precision or recall else 0.0


def paired_rows(predictions, references, id_column, text_column):
    by_id = {}
    for row in references:
        sample_id, text = row.get(id_column), row.get(text_column)
        if not sample_id or sample_id in by_id or not isinstance(text, str):
            raise ValueError(f"Invalid or duplicate reference sample: {sample_id!r}")
        by_id[sample_id] = text
    for row in predictions:
        sample_id = row.get(id_column)
        if sample_id not in by_id:
            raise ValueError(f"No reference for prediction sample: {sample_id!r}")
        yield {**row, "reference": by_id[sample_id]}


def texts_from_paths(rows, root):
    root = root.resolve()
    for row in rows:
        values = {}
        for key, column in (("reference", "ground_truth_path"), ("prediction", "ocr_output_path")):
            if row.get(column):
                path = (root / row[column].replace("\\", "/")).resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"Text path escapes --path-root: {path}")
                values[key] = read_literal(path)
        yield {**row, **values}


def report(rows, output, *, mode="standard", reference_column=None, prediction_column=None,
           model_column="model", default_model="model"):
    """Accept paired text exports, independently of model architecture."""
    scores = defaultdict(list)
    letters = defaultdict(Counter)
    confusions = Counter()
    sample_rows = []
    for index, row in enumerate(rows, 1):
        ref_key = reference_column or next((k for k in ("reference", "reference_literal", "reference_text", "ground_truth", "target") if k in row), None)
        pred_key = prediction_column or next((k for k in ("prediction", "predicted_text", "prediction_text", "hypothesis", "text") if k in row), None)
        reference, prediction = row.get(ref_key), row.get(pred_key)
        if not isinstance(reference, str) or not isinstance(prediction, str):
            raise ValueError(f"Row {index} requires string reference and prediction fields")
        model = row.get(model_column) or default_model
        reference, prediction = normalize(reference, mode), normalize(prediction, mode)
        result = score(reference, prediction, "raw")
        result["chrf2"] = chrf2(reference, prediction)
        scores[model].append(result)
        sample_rows.append(dict(model=model, sample_id=row.get("sample_id", row.get("page_id", index)),
                                reference=reference, prediction=prediction, **result))
        for op, _, expected, actual in align(letter_sequence(reference), letter_sequence(prediction)):
            if expected is not None:
                letters[model, expected]["reference_count"] += 1
            if actual is not None:
                letters[model, actual]["prediction_count"] += 1
            letters[model, actual if op == "insertion" else expected][op] += 1
            if op == "substitution":
                letters[model, actual]["substituted_in"] += 1
            if op != "equal":
                confusions[model, op, expected or "", actual or ""] += 1
    if not sample_rows:
        raise ValueError("No prediction rows to score")
    summaries = {model: aggregate(items) for model, items in scores.items()}
    for model, items in scores.items():
        result = summaries[model]
        result["chrf2"] = sum(item["chrf2"] for item in items) / len(items)
        totals = Counter()
        for (name, _), counts in letters.items():
            if name == model:
                totals.update(counts)
        denominator = totals["reference_count"]
        edits = totals["substitution"] + totals["deletion"] + totals["insertion"]
        result.update(letter_error_rate=edits / denominator if denominator else None,
                      reference_letters=denominator, letter_edits=edits)
    letter_fields = ("model", "letter", "codepoint", "reference_count", "prediction_count", "correct",
                     "substituted_out", "deleted", "inserted", "substituted_in", "accuracy", "error_rate")
    write_csv(output / "letters.csv", letter_fields, (
        dict(model=model, letter=c, codepoint=codepoint(c), reference_count=n["reference_count"],
             prediction_count=n["prediction_count"], correct=n["equal"], substituted_out=n["substitution"],
             deleted=n["deletion"], inserted=n["insertion"], substituted_in=n["substituted_in"],
             accuracy=n["equal"] / n["reference_count"] if n["reference_count"] else None,
             error_rate=(n["substitution"] + n["deletion"]) / n["reference_count"] if n["reference_count"] else None)
        for (model, c), n in sorted(letters.items())
    ))
    write_csv(output / "letter_confusions.csv", ("model", "operation", "expected", "predicted", "count"), (
        dict(model=model, operation=op, expected=a, predicted=b, count=n)
        for (model, op, a, b), n in sorted(confusions.items())
    ))
    write_csv(output / "samples.csv", sample_rows[0].keys(), sample_rows)
    (output / "summary.json").write_text(
        json.dumps(dict(normalization=mode, models=summaries), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    hist = commands.add_parser("histogram")
    source = hist.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Dataset containing ground_truth.txt labels")
    source.add_argument("--manifest", type=Path, help="CSV, TSV or JSONL containing transcript text")
    hist.add_argument("--text-column", default="text")
    hist.add_argument("--label-glob", default="**/ground_truth.txt")
    hist.add_argument("--all-characters", action="store_true")
    hist.add_argument("--output", required=True, type=Path)
    hist.add_argument("--chart", type=Path,
                      help="Optional self-contained HTML bar chart; open it in any browser")
    errors = commands.add_parser("evaluate")
    errors.add_argument("predictions", type=Path)
    errors.add_argument("--output", required=True, type=Path)
    errors.add_argument("--reference-column")
    errors.add_argument("--prediction-column")
    errors.add_argument("--references", type=Path, help="Separate reference table joined by sample ID")
    errors.add_argument("--id-column", default="sample_id")
    errors.add_argument("--reference-text-column", default="text")
    errors.add_argument("--path-root", type=Path, help="Read ground_truth_path and ocr_output_path files")
    errors.add_argument("--model-column", default="model")
    errors.add_argument("--normalization", choices=("raw", "standard", "arabic-light"), default="standard")
    args = parser.parse_args()
    if args.command == "histogram":
        if args.dataset:
            paths = sorted(args.dataset.glob(args.label_glob))
            if not paths:
                parser.error("No label files matched --label-glob")
            texts = (read_literal(path) for path in paths)
        else:
            texts = (row[args.text_column] for row in read_rows(args.manifest))
        total, unique = histogram((t for t in texts if t.strip() and t.strip().casefold() != "ignore"),
                                  args.output, all_characters=args.all_characters, chart=args.chart)
        print(f"{total} occurrences across {unique} characters written to {args.output}")
        if args.chart:
            print(f"Chart written to {args.chart}")
    else:
        rows = read_rows(args.predictions)
        if args.path_root:
            rows = texts_from_paths(rows, args.path_root)
        if args.references:
            rows = paired_rows(rows, read_rows(args.references), args.id_column, args.reference_text_column)
        report(rows, args.output, mode=args.normalization,
               reference_column=args.reference_column, prediction_column=args.prediction_column,
               model_column=args.model_column, default_model=args.predictions.stem)


if __name__ == "__main__":
    main()
