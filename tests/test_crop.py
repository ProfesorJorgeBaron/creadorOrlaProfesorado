import unittest
from pathlib import Path

from generar_orla import compute_vertical_crop_top, name_font_scale_for_background


class CropToAspectTests(unittest.TestCase):
    def test_vertical_crop_top_prioritizes_face_area(self) -> None:
        face_top = 220
        face_bottom = 320
        new_h = 533
        self.assertEqual(compute_vertical_crop_top(face_top, face_bottom, new_h), 100)

    def test_backgrounds_use_larger_name_font(self) -> None:
        self.assertGreater(name_font_scale_for_background(Path("Backgrounds/background.png")), 1.0)
        self.assertGreater(name_font_scale_for_background(Path("Backgrounds/background2.png")), 1.0)


if __name__ == "__main__":
    unittest.main()
