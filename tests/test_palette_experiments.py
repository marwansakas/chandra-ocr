import json

from PIL import Image
import pytest

from pretrained_ocr.metrics import edit_operations, score
from thesis import palette_documents, palette_experiments
from thesis.khatt_transfer import data as khatt_data
from thesis.text_diagnostics import read_rows


def test_leading_insertions_preserve_counts_and_edit_rate():
    assert edit_operations([], ["extra"]) == (0, 0, 1)
    assert edit_operations(["one"], ["extra", "one"]) == (0, 0, 1)
    result = score("one", "extra one")
    assert result["wer"] == 1
    assert result["word_correct"] == 1
    assert result["word_precision"] == .5


def test_khatt_ratios_are_deterministic_nested_training_only():
    rows = [{"sample_id": str(i)} for i in range(10)]
    subsets = palette_experiments.khatt_subsets(rows, 42)
    assert {key: len(value) for key, value in subsets.items()} == {30: 3, 50: 5, 70: 7, 100: 10}
    assert subsets == palette_experiments.khatt_subsets(list(reversed(rows)), 42)
    assert subsets[30] == subsets[50][:3] == subsets[70][:3] == subsets[100][:3]


def test_suite_runs_all_arms_stops_on_plateau_and_scores_common_test(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pymupdf")
    pytest.importorskip("fontTools")
    pytest.importorskip("arabic_reshaper")
    pytest.importorskip("bidi")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run_fixture(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(previous_threads)


def run_fixture(tmp_path, monkeypatch):
    root = tmp_path / "children"
    khatt = tmp_path / "khatt"
    study = tmp_path / "study"
    for i in range(6):
        folder = root / f"{i:06}_0001_School_Notebook_{i}_Page_001_line_001"
        folder.mkdir(parents=True)
        Image.new("L", (24, 16), 40 + i).save(folder / "image.png")
        (folder / "ground_truth.txt").write_text("سلام", encoding="utf-8")
    khatt.mkdir()
    parts = {}
    for partition, offsets in (("train", range(4)), ("validation", range(4, 6))):
        parts[partition] = [
            khatt_data.add_image(khatt, f"khatt:{partition}:{i}",
                                 Image.new("L", (24, 16), 80 + i), "سلام")
            for i in offsets
        ]
    khatt_data.freeze(khatt, parts, stage="khatt", source={})

    monkeypatch.setattr(palette_experiments, "check_ocr", lambda options: None)
    monkeypatch.setattr(palette_experiments, "read_image_text", lambda image, **options: "سلام")
    monkeypatch.setattr(palette_documents, "read_image_text", lambda image, **options: "سلام")
    common = ["--study", str(study)]
    palette_experiments.main(["prepare", *common, "--children-root", str(root)])
    train = ["train", *common, "--khatt-root", str(khatt), "--device", "cpu", "--channels", "8",
             "--width", "24", "--height", "16", "--diffusion-steps", "4", "--sampling-steps", "2",
             "--patience", "1", "--ink-loss-weight", "2"]
    validate = palette_experiments.validate
    checks = 0

    def interrupted_validation(*args):
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("simulated interruption")
        return validate(*args)

    monkeypatch.setattr(palette_experiments, "validate", interrupted_validation)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        palette_experiments.main(train)
    assert (study / "children-only/children/last.pt").is_file()
    assert not (study / "children-only/children/best.pt").exists()
    monkeypatch.setattr(palette_experiments, "validate", validate)
    palette_experiments.main(train)
    snapshot = json.loads((study / "children.json").read_text(encoding="utf-8"))["parts"]
    expected = [row["sample_id"] for row in snapshot["train"]]
    heldout = [row["sample_id"] for row in snapshot["test"]]
    for arm, ratio in palette_experiments.ARMS.items():
        output = study / arm
        children = json.loads((output / "children/training.json").read_text(encoding="utf-8"))
        assert children["stop_reason"] == "validation_plateau"
        assert children["best_epoch"] == 1
        assert len(children["history"]) == 2
        assert children["train_ids"] == expected
        assert not set(heldout) & (set(children["train_ids"]) | set(children["validation_ids"]))
        if ratio:
            pretraining = json.loads((output / "khatt/training.json").read_text(encoding="utf-8"))
            assert pretraining["train_samples"] == -(-4 * ratio // 100)
            assert pretraining["stop_reason"] == "validation_plateau"

    baseline_last = study / "children-only/children/last.pt"
    timestamp = baseline_last.stat().st_mtime_ns
    palette_experiments.main(train)
    assert baseline_last.stat().st_mtime_ns == timestamp
    palette_experiments.main(["test", *common, "--device", "cpu"])
    comparison = list(read_rows(study / "comparison.csv"))
    assert {row["arm"] for row in comparison} == set(palette_experiments.ARMS)
    assert all(row["cer"] == "0.0" for row in comparison)
    for arm in palette_experiments.ARMS:
        result = study / arm / "test"
        assert [row["sample_id"] for row in read_rows(result / "predictions.csv")] == heldout
        assert (result / "ocr_text/000001.txt").read_text(encoding="utf-8").strip() == "سلام"
        assert (result / "letters.csv").is_file()
