"""Contract tests for the two changed v2 feature groups."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from extract_texture import regional_glcm  # noqa: E402
from legacy.spatial_hsv_v2 import spatial_histograms_v2  # noqa: E402
from search_fish import detect_version, read_index  # noqa: E402


class FeatureV2Tests(unittest.TestCase):
    def test_spatial_order_and_empty_region(self):
        hsv = np.zeros((8, 12, 3), dtype=np.uint8)
        for region in range(6):
            row, col = divmod(region, 3)
            hsv[row * 4 : (row + 1) * 4, col * 4 : (col + 1) * 4] = (region * 30, 200, 200)
        image = Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
        mask = np.ones((8, 12), dtype=bool)
        result, counts = spatial_histograms_v2(image, mask, (0, 0, 12, 8))
        self.assertEqual(result.shape, (6, 48))
        self.assertEqual(counts, [16] * 6)
        np.testing.assert_allclose(result.sum(axis=1), 1)
        self.assertEqual(
            [int(np.argmax(row)) for row in result],
            [((region * 30 * 8 // 180) * 3 + 2) * 2 + 1 for region in range(6)],
        )
        mask[:4, :4] = False
        result, counts = spatial_histograms_v2(image, mask, (0, 0, 12, 8))
        self.assertEqual(counts[0], 0)
        self.assertTrue(np.all(result[0] == 0))
        np.testing.assert_allclose(result.sum(axis=1), [0, 1, 1, 1, 1, 1])

    def test_glcm_same_region_pairs_order_and_fallback(self):
        gray = np.full((8, 8), 80, dtype=np.uint8)
        mask = np.ones_like(gray, dtype=bool)
        vector, pairs, fallback = regional_glcm(gray, mask, (0, 0, 8, 8))
        self.assertEqual(vector.shape, (320,))
        self.assertEqual(len(pairs), 64)
        self.assertEqual(pairs[0], 4)  # first region, d=1, offset=(0,1)
        self.assertEqual(pairs[4], 0)  # first region, d=2, offset=(0,1)
        self.assertEqual(fallback, pairs.count(0))
        np.testing.assert_allclose(vector[:5], [1, 0, 1, 1, 0])
        np.testing.assert_allclose(vector[20:25], 0)
        self.assertTrue(np.isfinite(vector).all())

    def test_v1_database_rejects_explicit_v2(self):
        db = ROOT / "data/fish_features.sqlite"
        if not db.is_file():
            self.skipTest("DB v1 không có trên máy")
        self.assertEqual(detect_version(db), "v1")
        with self.assertRaisesRegex(ValueError, "không thể trộn vector"):
            read_index(db, expected_version="v2")

    def test_v2_database_dimensions_and_rejects_explicit_v1(self):
        db = ROOT / "data/fish_features_v2.sqlite"
        if not db.is_file():
            self.skipTest("DB v2 chưa được xây trên máy")
        self.assertEqual(detect_version(db), "v2")
        images, matrices, _ = read_index(db, expected_version="v2")
        self.assertEqual(len(images), 1000)
        self.assertEqual(
            [matrix.shape[1] for matrix in matrices], [192, 9, 288, 3, 256, 10, 320, 59]
        )
        self.assertTrue(all(np.isfinite(matrix).all() for matrix in matrices))
        with self.assertRaisesRegex(ValueError, "không thể trộn vector"):
            read_index(db, expected_version="v1")


if __name__ == "__main__":
    unittest.main()
