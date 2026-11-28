# Palette study with KHATT pretraining

All five arms use every eligible line in the same children’s training split. The study reserves roughly 10% of the children’s lines for validation and 20% for final test, keeping notebooks and exact duplicate images together. Actual counts depend on notebook sizes. If you have verified writer IDs, pass `--writer-map writer_ids.json`, a mapping from sample folder IDs to writer IDs. Notebook grouping alone does not prove writer isolation. Blank and ignored labels are recorded in the snapshot. Contradictory references for identical images stop preparation unless you explicitly choose `--exclude-conflicting-duplicates`.

| Arm | First stage | Second stage |
| --- | --- | --- |
| `children-only` | Train from scratch on the children’s train split | |
| `khatt-30` | 30% of eligible KHATT train | All children’s train |
| `khatt-50` | 50% of eligible KHATT train | All children’s train |
| `khatt-70` | 70% of eligible KHATT train | All children’s train |
| `khatt-100` | 100% of eligible KHATT train | All children’s train |

The KHATT subsets use nested prefixes of the same seeded shuffle and round up to a whole line. KHATT validation stays separate and identical across its four stages. KHATT test never enters pretraining. Prepared KHATT already restored the source mirror’s text order.

After each epoch the model generates validation rasters from images alone. Arabic OCR reads them, and CER selects the best checkpoint. The same validation examples, sampling settings and seeds are used each time. The default is a fixed 128-line validation sample. Set `--validation-limit 0` for the full validation set. Each stage lowers its learning rate when CER plateaus and stops after eight checks without at least a 0.2 percentage-point improvement. Use `--patience` and `--min-delta` to change those values. No fixed epoch cap is applied by default. `--max-epochs` is available for bounded pilots.

## Check KHATT and prepare on Slurm

```bash
PY="$HOME/.venvs/chandra-palette/bin/python"
DATA=thesis/datasets/ground_truth_lines
KHATT=thesis/transfer_artifacts/khatt_data
STUDY=thesis/transfer_artifacts/palette/khatt-study-v1

"$PY" -m thesis.palette_experiments check-khatt --khatt-root "$KHATT"
```

A passing check means there is no dataset download. If the prepared snapshot is missing, use the existing [KHATT preparation workflow](KHATT_TRANSFER.md). On an internet-enabled node:

```bash
.venv-khatt-transfer/bin/python -m thesis.khatt_transfer prepare-khatt --output "$KHATT"
```

If you already have local `khatt_hf_train/` and `khatt_hf_validation/` snapshots, pass `--hf-root /path/to/their/parent` to that command to reuse them offline. If the prepared directory exists but fails integrity validation, retain it and use a verified snapshot or a different preparation output path.

Prepare once. This step does not use the GPU:

```bash
"$PY" -m thesis.palette_experiments prepare --children-root "$DATA" --study "$STUDY"
```

## Train and test

In your GPU allocation, set the variables above and enable Arabic Tesseract. Then train all arms:

```bash
export PATH="$HOME/.conda/envs/chandra-tesseract/bin:$PATH"
export TESSDATA_PREFIX="$HOME/.local/share/chandra-tessdata"
tesseract --list-langs

"$PY" -m thesis.palette_experiments train --study "$STUDY" --khatt-root "$KHATT"
```

If the allocation ends, rerun the same command with the same options. Each stage resumes from its last saved epoch, including optimizer state, learning rate, and the best model so far. Completed stages are reused. You can also use `--arm children-only`, `--arm khatt-30`, and so on to put each arm in its own GPU allocation. The baseline does not require KHATT. Use the same study and training settings for all five arms.

Run final test once the training and validation choices are fixed:

```bash
"$PY" -m thesis.palette_experiments test --study "$STUDY"
cat "$STUDY/comparison.csv"
```

The study writes `comparison.csv` after scoring all arms. Each arm has a `children/training.json` with epoch history, best epoch and stopping reason, plus a `test/` directory with PDFs, matching OCR text files, per-image scores, per-letter scores and letter confusions. Final test OCR runs on the exported PDF pixels. Validation OCR runs directly on the generated raster to avoid writing temporary PDFs at every epoch. The model receives only images in either case.

## Improvement options to test on validation first

1. **Measure the OCR contribution.** Run `"$PY" -m thesis.palette_experiments controls --study "$STUDY"`. This compares Tesseract reading original handwriting versus correctly typeset reference images on validation. If the rendered reference still has high CER, improve the reader, rendering resolution or OCR settings before treating CER as a pure generator measure.
2. **Give strokes more weight.** In a separate study using the same children’s split seed and dataset, train with `--ink-loss-weight 2`. Compare with the standard loss at `0`. This emphasizes darker target pixels, where Arabic dots and strokes matter.
3. **Increase line resolution.** Compare `--width 768 --height 96` with the default 512 by 64. Pair this with `--batch-size 2` if GPU memory is limited. Run the controls at the same resolution.
4. **Check the labels and image alignment.** Review lines with high errors and correct inaccurate reference text, overly loose or clipped crops, or transcripts that do not match their line image. Freeze a new split whenever the training inputs change.
5. **Compare pretraining against the baseline.** The adult KHATT writer style may help or hurt on children’s handwriting. Compare validation CER across arms before deciding whether to adopt a larger KHATT subset. More epochs or more KHATT data alone do not establish an improvement.
