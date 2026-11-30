# Palette-style Arabic document generation

Train a compact conditional pixel-space U-Net on handwriting photos paired with clean images rendered from their transcripts. The U-Net predicts Gaussian noise added to the target. During generation it sees only the source image and the evolving output raster. DDIM sampling produces the clean image, which is placed losslessly in an image-only PDF. The OCR reader runs separately on the rasterized PDF for evaluation. Its predictions are never fed to the generator or used for training.

For the five-arm children/KHATT study, checkpoint selection, and validation-based early stopping, see [Palette experiments](PALETTE_EXPERIMENTS.md).

## Set up

```powershell
py -3.11 -m pip install -r requirements-palette.txt
tesseract --list-langs
```

Install Tesseract with its Arabic `ara.traineddata` before running `read` or `evaluate`. Set `--tesseract` to the full executable path if it is outside PATH, and `--language ara+eng` for mixed Arabic and English if both packs are installed. Training and generation require only the Python dependencies. With no CUDA device the commands use CPU.

## Slurm quick start

Run these Bash commands from the cluster checkout. Load the cluster's Python and CUDA modules as needed, then run the CUDA commands inside a GPU allocation. The [Slurm project guide](SLURM_PROJECT_GUIDE.pdf) also documents the project inventory and a manifest fallback.

```bash
git switch main
git pull --ff-only origin main
python3 -m venv "$HOME/.venvs/chandra-palette"
source "$HOME/.venvs/chandra-palette/bin/activate"
python -m pip install -r requirements-palette.txt
python -c 'import torch; print(torch.cuda.is_available())'
tesseract --list-langs
```

```bash
DATA=thesis/datasets/ground_truth_lines
SPLIT=thesis/datasets/refiner_split_v1
RUN=thesis/transfer_artifacts/palette
SOURCE=(--splits "$SPLIT")

python -c 'from pathlib import Path; import sys; from thesis.diffusion.data import load_frozen; p, _, _ = load_frozen(Path(sys.argv[1]), Path(sys.argv[2])); print({k: len(v) for k, v in p.items()})' "$SPLIT" "$DATA"
python -m thesis.palette_documents train --dataset-root "$DATA" "${SOURCE[@]}" \
  --device cuda --output "$RUN/line.pt"

find "$DATA" -name image.png -print -quit
# Set IMAGE to the photo or line crop you want to convert.
IMAGE="/path/to/your/line.png"
python -m thesis.palette_documents generate --checkpoint "$RUN/line.pt" \
  "$IMAGE" --device cuda --output "$RUN/generated.pdf"

python -m thesis.text_diagnostics histogram --dataset "$DATA" \
  --label-glob '*/ground_truth.txt' --output "$RUN/letter_histogram.csv"

python -m thesis.palette_documents evaluate --dataset-root "$DATA" "${SOURCE[@]}" \
  --checkpoint "$RUN/line.pt" --device cuda --split test --output "$RUN/test"
less -S "$RUN/test/letters.csv"
less -S "$RUN/test/letter_confusions.csv"
```

The listed split and data paths come from the Slurm folder inventory. The preflight verifies their contents before you train. If the pairing fails, use the dataset version that matches the frozen split or set `SOURCE=(--manifest "/path/to/samples.jsonl")` with the schema below. The program reads those filesystem paths directly. Git pulls the code and documentation.

## Train and generate

Use an existing frozen crop split with `--splits <split-directory>`, or specify `--manifest <file>`. CSV, TSV and JSONL manifests require `sample_id`, `split`, `image_path` and either `text` or `label_path`. Paths are relative to `--dataset-root`. Use the existing writer/page split or assign all samples from one writer to a single partition before preparing your own manifest. Use a verified transcription for each source image.

```json
{"sample_id":"writer01-line01","split":"train","image_path":"writer01/line01.png","label_path":"writer01/line01.txt"}
{"sample_id":"writer02-line01","split":"validation","image_path":"writer02/line01.png","text":"هذا نص التحقق"}
{"sample_id":"writer03-line01","split":"test","image_path":"writer03/line01.png","text":"هذا نص الاختبار"}
```

```powershell
py -3.11 -m thesis.palette_documents train --dataset-root D:/arabic-data --manifest D:/arabic-data/samples.jsonl --output runs/palette/line.pt
py -3.11 -m thesis.palette_documents generate --checkpoint runs/palette/line.pt D:/arabic-data/writer03/line01.png --output runs/palette/generated.pdf
```

Use the default line layout for cropped lines. Pass multiple line photos in top-to-bottom order to put their generated images on one PDF page. For whole-page photos, train a separate checkpoint with `--layout page` using page images and transcripts with the intended line breaks. Page targets are re-typeset using the transcript line breaks and standard spacing. The page model must learn the visual correspondence, and the quality depends on resolution, alignment, and the amount of paired training data.

Palette prefers Amiri and uses the bundled fallback faces for individual glyphs such as `≠`. If training reports unsupported Unicode code points, add a directory containing suitable `.ttf` or `.otf` fonts with `--fallback-font-dir /path/to/fonts` or review the named labels if the characters are transcription artifacts. The original characters are preserved.

## Read and compare

```powershell
py -3.11 -m thesis.palette_documents read runs/palette/generated.pdf --psm 7 --output runs/palette/read.txt --reference D:/arabic-data/reference.txt --report-dir runs/palette/single
py -3.11 -m thesis.palette_documents evaluate --dataset-root D:/arabic-data --manifest D:/arabic-data/samples.jsonl --checkpoint runs/palette/line.pt --split test --output runs/palette/test
```

`read` accepts a PDF or ordinary image. Use `--psm 7` for a single line and the default page mode for a block of text. Omit both `--reference` and `--report-dir` to save only the OCR text. Run `evaluate` with `--split train` to inspect fit or `--split validation` to compare settings. Use the held-out test split for final comparison. Each batch report includes the actual generated PDFs and the OCR/reference pairs. OCR errors can contribute to measured generation errors, so compare images directly when investigating a failure.

## Evaluate any existing model

```powershell
py -3.11 -m thesis.text_diagnostics evaluate predictions.jsonl --output runs/model/diagnostics
```

Pass an existing CSV, TSV or JSONL with paired references and predictions. The evaluator recognizes `reference`/`prediction` and MDiff's `reference_literal`/`text`. For other exports, set `--reference-column` and `--prediction-column`. A `model` column separates results within one export. Use the same samples and normalization to compare models. By default, NFC composition and whitespace normalization preserve Arabic letter distinctions and diacritics for text scoring. Previous runs that exported already-normalized text cannot recover the distinctions removed at export.

For a prediction-only export, add `--references test.jsonl` to join the manifest's `sample_id` and `text` fields. For a page OCR evaluation CSV that points to text files, run the command from the repository with `--path-root .`.

- `summary.json` contains CER, WER, exact sample match, character and word precision/recall/F1, local and global alignment similarity, mean sample chrF₂, and pooled letter error rate.
- `samples.csv` contains one row per reference and prediction pair.
- `letters.csv` shows the reference count, prediction count, correct matches, substitutions, deletions and insertions per Unicode letter. Per-letter error rate is substitutions away plus deletions divided by reference occurrences. Insertions are reported separately, and pooled letter error rate includes them. A letter with zero reference occurrences has an empty per-letter rate.
- `letter_confusions.csv` shows the expected and predicted letter for each type of edit. Letter alignment excludes spaces, punctuation, digits and separate combining marks. Equally optimal alignments follow the repository's deterministic tie order.

## Dataset letter histogram

```powershell
py -3.11 -m thesis.text_diagnostics histogram --dataset thesis/labels/surya_line_ground_truth --label-glob '*/ground_truth.txt' --output thesis/transfer_artifacts/palette/page_label_letter_histogram.csv
py -3.11 -m thesis.text_diagnostics histogram --manifest D:/arabic-data/splits/train.jsonl --output runs/palette/train_letter_histogram.csv
py -3.11 -m thesis.text_diagnostics histogram --dataset thesis/datasets/ground_truth_lines --all-characters --output runs/all_characters.csv --chart runs/all_characters.html
```

The inventory lists each observed Unicode letter, its code point, name, count and share. Use `--all-characters` to include digits, separate marks, whitespace and punctuation such as `.`, `/`, `,` and `:`. Add `--chart path/to/histogram.html` to create a self-contained visual bar chart that can be opened in any browser. For a mixed page/line dataset, select one label level with `--label-glob` to avoid double-counting. A manifest inventory reads embedded transcripts from `text` by default, configurable with `--text-column`.

Design reference: [Palette: Image-to-Image Diffusion Models](https://arxiv.org/abs/2111.05826).
