import csv
import tempfile
import unittest
from pathlib import Path

from evaluate_diffusion_predictions import main


class DiffusionReportTests(unittest.TestCase):
    def test_reports_rank_lines_and_include_all_accuracy_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for name, reference, selected in [("a", "كتاب", "كتا"), ("b", "بيت", "بيت")]:
                folder = root / name
                folder.mkdir()
                (folder / "ground_truth.txt").write_text(reference, encoding="utf-8")
                records.append({"image": str(folder / "image.png"), "original_prediction": reference,
                                "prediction": selected, "selected": "original"})
            predictions = root / "predictions.csv"
            with predictions.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
            main(["--predictions", str(predictions)])
            report = root / "diffusion_metrics_paddle_diffusion"
            with (report / "sentences_by_cer.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([Path(row["sample_id"]).parent.name for row in rows], ["b", "a"])
            self.assertIn("wer", rows[0])
            self.assertTrue((report / "letter_error_rates.csv").is_file())
            self.assertTrue((root / "diffusion_metrics_original_paddle" / "run_summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
