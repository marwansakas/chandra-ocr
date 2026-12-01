import tempfile
import unittest
from pathlib import Path

from prepare_grayscale_dataset import convert_dataset, ensure_separate


class PrepareGrayscaleDatasetTests(unittest.TestCase):
    def test_conversion_preserves_labels_and_removes_colour(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "grayscale"
            sample = source / "child" / "line"
            sample.mkdir(parents=True)
            source_image = sample / "image.png"
            Image.new("RGB", (1, 1), (0, 255, 0)).save(source_image)
            original_bytes = source_image.read_bytes()
            (sample / "ground_truth.txt").write_text("كتاب", encoding="utf-8")
            (sample / "metadata.json").write_text('{"student_id":"1"}', encoding="utf-8")
            self.assertEqual(convert_dataset(source, output), 1)
            with Image.open(output / "child/line/image.png") as image:
                self.assertEqual(image.mode, "RGB")
                pixel = image.getpixel((0, 0))
                self.assertEqual(pixel, (pixel[0], pixel[0], pixel[0]))
            self.assertEqual((output / "child/line/ground_truth.txt").read_text(encoding="utf-8"), "كتاب")
            self.assertEqual(source_image.read_bytes(), original_bytes)

    def test_output_cannot_be_nested_in_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source"
            source.mkdir()
            with self.assertRaises(ValueError):
                ensure_separate(source.resolve(), (source / "derived").resolve())


if __name__ == "__main__":
    unittest.main()
