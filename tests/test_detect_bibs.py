from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import detect_bibs


FIXTURE = Path(__file__).parent / "fixtures" / "test_128_bib.jpg"


class DetectBibsTest(unittest.TestCase):
    def setUp(self) -> None:
        if not detect_bibs.load_runtime_dependencies():
            self.skipTest("OpenCV, NumPy, or pytesseract is not installed")
        if shutil.which("tesseract") is None:
            self.skipTest("Tesseract OCR engine is not installed")

    def test_detects_128_on_dark_bib_fixture(self) -> None:
        image = detect_bibs.cv2.imread(str(FIXTURE))
        self.assertIsNotNone(image)

        candidates = detect_bibs.detect_bibs(
            image,
            min_digits=2,
            max_digits=5,
            debug_dir=None,
            image_stem=FIXTURE.stem,
        )

        self.assertIn("128", {candidate.bib for candidate in candidates})

    def test_detects_128_with_lower_body_scan(self) -> None:
        image = detect_bibs.cv2.imread(str(FIXTURE))
        self.assertIsNotNone(image)

        candidates = detect_bibs.detect_bibs(
            image,
            min_digits=2,
            max_digits=5,
            debug_dir=None,
            image_stem=FIXTURE.stem,
            max_side=1200,
            roi="lower-body",
        )

        self.assertIn("128", {candidate.bib for candidate in candidates})


class SearchPathResolutionTest(unittest.TestCase):
    def test_copy_matches_finds_basename_in_nested_photos_dir(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            photos_root = root / "photos"
            nested = photos_root / "runner" / "61K"
            destination = root / "matches"
            nested.mkdir(parents=True)
            source = nested / "Ultrasumela_61K_126-2.jpg"
            source.write_bytes(b"photo")

            copied, missing = detect_bibs.copy_matches(
                ["Ultrasumela_61K_126-2.jpg"],
                photos_root,
                destination,
            )

            self.assertEqual([], missing)
            self.assertEqual([str(destination / "Ultrasumela_61K_126-2.jpg")], copied)
            self.assertEqual(b"photo", (destination / "Ultrasumela_61K_126-2.jpg").read_bytes())


if __name__ == "__main__":
    unittest.main()
