import tempfile
import unittest
from pathlib import Path

from pretrained_ocr.image_processing import load_ocr_image


class ImageProcessingTests(unittest.TestCase):
    def test_grayscale_removes_colour_but_keeps_rgb_contract(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (1, 1), (255, 0, 0)).save(path)
            image = load_ocr_image(path, "grayscale")
        self.assertEqual(image.mode, "RGB")
        red, green, blue = image.getpixel((0, 0))
        self.assertEqual((red, green, blue), (red, red, red))
        self.assertNotEqual(red, 255)

    def test_unknown_image_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            load_ocr_image(Path("not-read.png"), "binary")


if __name__ == "__main__":
    unittest.main()
