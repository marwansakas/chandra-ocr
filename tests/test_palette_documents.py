import csv
import json
import subprocess
from PIL import Image, ImageDraw, features
import pytest

from thesis import palette_documents, text_diagnostics


MIXED_ARABIC = "التضاد : هو علاقة عكسية بين كلمتين. مثل : - ليل ≠ نهار"


def test_palette_renders_reported_mixed_font_line():
    pytest.importorskip("fontTools")
    pytest.importorskip("arabic_reshaper")
    pytest.importorskip("bidi")
    renderer = palette_documents.PaletteRenderer(palette_documents.DEFAULT_FONTS / "amiri")
    image = palette_documents.target_image(MIXED_ARABIC, renderer)
    changed = palette_documents.target_image(MIXED_ARABIC.replace("≠", "="), renderer)
    assert image.width > image.height
    assert image.getextrema() == (25, 255)
    assert (image.size, image.tobytes()) != (changed.size, changed.tobytes())
    assert palette_documents.target_image("≠", renderer).getextrema() == (25, 255)


def test_palette_reports_uncovered_glyph_across_training_samples(tmp_path):
    pytest.importorskip("fontTools")
    pytest.importorskip("arabic_reshaper")
    pytest.importorskip("bidi")
    renderer = palette_documents.PaletteRenderer(palette_documents.DEFAULT_FONTS / "amiri")
    rows = [dict(sample_id=name, text="نهار ක") for name in ("line-a", "line-b")]
    with pytest.raises(ValueError, match=r"U\+0D9A \(2 samples\).*line-a.*line-b"):
        palette_documents.TrainingPairs(rows, tmp_path, (64, 24), renderer, "line")


def test_model_independent_letter_report_and_histogram(tmp_path):
    rows = [
        dict(reference_literal="بتك", text="بثك", model="mdiff"),
        dict(reference="بتك", prediction="بتك", model="ar"),
        dict(reference="ج", prediction="", model="mdiff"),
        dict(reference="ب", prediction="بك", model="mdiff"),
    ]
    result = text_diagnostics.report(rows, tmp_path)
    assert result["ar"]["chrf2"] == 1
    assert result["mdiff"]["letter_error_rate"] == .6
    letters = {(row["model"], row["letter"]): row
               for row in text_diagnostics.read_rows(tmp_path / "letters.csv")}
    assert letters["mdiff", "ت"]["substituted_out"] == "1"
    assert letters["mdiff", "ث"]["substituted_in"] == "1"
    assert letters["mdiff", "ج"]["deleted"] == "1"
    assert letters["mdiff", "ك"]["inserted"] == "1"
    assert letters["ar", "ت"]["accuracy"] == "1.0"
    assert text_diagnostics.histogram(["بَ ت!١", "ب"], tmp_path / "hist.csv") == (3, 2)
    assert list(text_diagnostics.read_rows(tmp_path / "hist.csv"))[0]["codepoint"] == "U+0628"
    chart = tmp_path / "histogram.html"
    assert text_diagnostics.histogram(["ب. /,:\t"], tmp_path / "all.csv", all_characters=True, chart=chart) == (7, 7)
    page = chart.read_text(encoding="utf-8")
    assert "U+002E" in page and "U+002F" in page and "TAB" in page


def test_separate_references_and_legacy_page_paths(tmp_path):
    (tmp_path / "reference.txt").write_text("ب", encoding="utf-8")
    (tmp_path / "ocr.md").write_text("ت", encoding="utf-8")
    rows = text_diagnostics.texts_from_paths(
        [{"page_id": "p", "ground_truth_path": "reference.txt", "ocr_output_path": "ocr.md"}], tmp_path)
    assert next(rows)["prediction"] == "ت"
    rows = text_diagnostics.paired_rows(
        [{"sample_id": "test", "text": "ت"}], [{"sample_id": "test", "text": "ب"}], "sample_id", "text")
    assert text_diagnostics.report(rows, tmp_path / "joined")["model"]["letter_error_rate"] == 1


def test_image_only_checkpoint_pdf_and_evaluation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pymupdf")
    if not features.check_feature("raqm"):
        pytest.importorskip("arabic_reshaper")
        pytest.importorskip("bidi")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_image_only_workflow(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(previous_threads)


def run_image_only_workflow(root, monkeypatch):
    rows = []
    for index, split in enumerate(("train", "test")):
        image = Image.new("L", (64, 24), 255)
        ImageDraw.Draw(image).rectangle((1, 1, 6 + index, 20), fill=0)
        image.save(root / f"{split}.png")
        rows.append(dict(sample_id=split, split=split, image_path=f"{split}.png",
                         text=MIXED_ARABIC if split == "train" else "سلام"))
    manifest = root / "dataset.jsonl"
    manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    checkpoint = root / "model.pt"
    data_args = ["--dataset-root", str(root), "--manifest", str(manifest)]
    sample_args = ["--checkpoint", str(checkpoint), "--device", "cpu", "--steps", "2"]

    def run(*args):
        monkeypatch.setattr("sys.argv", ["palette_documents", *args])
        palette_documents.main()

    run("train", *data_args, "--output", str(checkpoint), "--epochs", "1", "--channels", "8",
        "--diffusion-steps", "4", "--width", "64", "--height", "24", "--device", "cpu")
    pdf = root / "image_only.pdf"
    run("generate", *sample_args, str(root / "test.png"), "--output", str(pdf))
    import pymupdf
    with pymupdf.open(pdf) as document:
        assert len(document) == 1 and document[0].get_text() == ""

    def stub_ocr(command, *, input, capture_output, check):
        assert command == ["tesseract", "stdin", "stdout", "-l", "ara", "--psm", "7"]
        assert input.startswith(b"\x89PNG")
        return subprocess.CompletedProcess(command, 0, "سلام\n".encode(), b"")

    monkeypatch.setattr(palette_documents.subprocess, "run", stub_ocr)
    output = root / "report"
    run("evaluate", *data_args, *sample_args, "--split", "test", "--output", str(output))
    with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
        saved = list(csv.DictReader(handle))
    assert saved[0]["reference"] == saved[0]["prediction"] == "سلام"
    assert (output / saved[0]["pdf"]).is_file()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["models"][checkpoint.stem]["letter_error_rate"] == 0
