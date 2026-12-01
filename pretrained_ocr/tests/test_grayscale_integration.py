import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from pretrained_ocr.cli import main
from pretrained_ocr.models import paddle_arabic
from pretrained_ocr.models.hf_common import Prediction
from pretrained_ocr.registry import MODELS


class IntegrationTests(unittest.TestCase):
    def test_paddle_initialization_keeps_mode_and_model_directory(self):
        seen = {}
        class FakeRecognition:
            def __init__(self, **kwargs):
                seen.update(kwargs)
        options = argparse.Namespace(device="cpu", image_mode="grayscale", paddle_model_dir=Path("custom"))
        with patch.dict(sys.modules, {"paddleocr": argparse.Namespace(TextRecognition=FakeRecognition)}):
            backend = paddle_arabic.Backend(MODELS["paddle-arabic"], options)
        self.assertEqual(backend.options.image_mode, "grayscale")
        self.assertEqual(seen["model_dir"], str(options.paddle_model_dir.resolve()))

    def test_paddle_manifest_selects_labels_and_records_mode(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            for name in ("a", "b"):
                folder = data / name
                folder.mkdir(parents=True)
                (folder / "image.png").write_bytes(b"image")
                (folder / "ground_truth.txt").write_text("كتاب", encoding="utf-8")
            manifest = root / "test.txt"
            manifest.write_text("b/image.png\tvisual label ignored\n", encoding="utf-8")
            output = root / "output"
            backend = argparse.Namespace(info={}, predict=lambda path: Prediction("كتاب"))
            with patch("pretrained_ocr.cli.load_backend", return_value=backend), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["run", "--model", "got-ocr2", "--dataset", str(data),
                                       "--manifest", str(manifest), "--image-mode", "grayscale",
                                       "--output", str(output)]), 0)
            summary = json.loads((output / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["completed_samples"], 1)
            self.assertEqual(summary["config"]["image_mode"], "grayscale")
            self.assertEqual(summary["metrics"]["cer"], 0)


if __name__ == "__main__":
    unittest.main()
