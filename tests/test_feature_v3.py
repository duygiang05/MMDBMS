"""V3 keeps v1 base features and uses v2's regional GLCM only."""

import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from build_database import (
    SIGNATURE,
    V2_SIGNATURE,
    V3_SIGNATURE,
    check_db_target,  # noqa: E402
    process_image,
)
from evaluate_retrieval import main as evaluate_main  # noqa: E402
from extract_spatial_hsv import spatial_histograms  # noqa: E402
from preview_mask import segment_fish  # noqa: E402
from search_fish import detect_version, extract_query, read_index  # noqa: E402


class FeatureV3Tests(unittest.TestCase):
    def test_spatial_regions_distribute_remainder_by_fractional_boundaries(self):
        image = Image.new("RGB", (5, 2), (255, 0, 0))
        mask = np.ones((2, 5), dtype=bool)
        regions, counts = spatial_histograms(image, mask, (0, 0, 5, 2))
        self.assertEqual(counts, [1, 2, 2, 1, 2, 2])
        np.testing.assert_allclose(regions.sum(axis=1), 1)

    def test_v3_base_features_match_v1_exactly(self):
        self.assertNotEqual(V3_SIGNATURE, SIGNATURE)
        self.assertNotEqual(V3_SIGNATURE, V2_SIGNATURE)
        image = ROOT / "data/images/species_101_cheilinus_chlorourus_946.png"
        if not image.is_file():
            self.skipTest("Ảnh mẫu chưa có trên máy")
        v1_image, v1_features = process_image(image, "v1")
        v3_image, v3_features = process_image(image, "v3")
        self.assertEqual(v1_features, v3_features)
        self.assertEqual(v1_image[0:1] + v1_image[3:], v3_image[0:1] + v3_image[3:])
        self.assertEqual(v3_image[1:3], (None, None))
        with tempfile.TemporaryDirectory() as temporary:
            unlabeled = Path(temporary) / "fish_without_label.png"
            unlabeled.write_bytes(image.read_bytes())
            no_label_image, no_label_features = process_image(unlabeled, "v3")
            self.assertEqual(no_label_image[1:3], (None, None))
            self.assertEqual(no_label_features, v3_features)
            with self.assertRaisesRegex(ValueError, "Tên không đúng mẫu"):
                process_image(unlabeled, "v1")

    def test_white_query_changes_only_glcm(self):
        image = ROOT / "data/images/species_101_cheilinus_chlorourus_946.png"
        if not image.is_file():
            self.skipTest("Ảnh mẫu chưa có trên máy")
        with (
            patch("search_fish.predict_alpha", side_effect=AssertionError("RMBG was called")),
            redirect_stdout(StringIO()),
        ):
            v1, _ = extract_query(image, version="v1")
            v3, _ = extract_query(image, version="v3")
        self.assertEqual([len(vector) for vector in v3], [192, 9, 1152, 3, 256, 10, 320, 59])
        for index in (0, 1, 2, 3, 4, 5, 7):
            np.testing.assert_array_equal(v3[index], v1[index])
        self.assertTrue(np.isfinite(v3[6]).all())

    def test_white_query_matches_gallery_mask_and_all_eight_stored_vectors(self):
        image = ROOT / "data/images/species_101_cheilinus_chlorourus_946.png"
        db = ROOT / "data/fish_features_v3.sqlite"
        if not image.is_file() or not db.is_file():
            self.skipTest("Cần ảnh mẫu và DB v3 để đối chiếu luồng kho/truy vấn")
        images, matrices, _ = read_index(db, expected_version="v3")
        row = next(i for i, item in enumerate(images) if item[1] == image.name)
        with Image.open(image) as opened:
            gallery_mask, _, _ = segment_fish(opened)
        with tempfile.TemporaryDirectory() as temporary:
            processed = Path(temporary)
            with (
                patch("search_fish.predict_alpha", side_effect=AssertionError("RMBG was called")),
                redirect_stdout(StringIO()),
            ):
                vectors, _ = extract_query(image, processed, version="v3")
            with Image.open(processed / "query_feature_mask.png") as opened:
                query_mask = np.asarray(opened) > 0
        np.testing.assert_array_equal(query_mask, gallery_mask)
        for query_vector, matrix in zip(vectors, matrices):
            np.testing.assert_array_equal(query_vector, matrix[row])

    def test_protected_db_paths(self):
        for path in ("data/fish_features.sqlite", "data/fish_features_v2.sqlite"):
            with self.assertRaisesRegex(ValueError, "Không ghi v3"):
                check_db_target(ROOT / path, "v3")

    def test_v3_database_dimensions_and_version_guard(self):
        db = ROOT / "data/fish_features_v3.sqlite"
        if not db.is_file():
            self.skipTest("DB v3 chưa được xây trên máy")
        self.assertEqual(detect_version(db), "v3")
        images, matrices, _ = read_index(db, expected_version="v3")
        self.assertEqual(len(images), 1000)
        self.assertEqual(
            [matrix.shape[1] for matrix in matrices], [192, 9, 1152, 3, 256, 10, 320, 59]
        )
        self.assertTrue(all(np.isfinite(matrix).all() for matrix in matrices))
        for other in ("v1", "v2"):
            with self.assertRaisesRegex(ValueError, "không thể trộn vector"):
                read_index(db, expected_version=other)

    def test_v3_evaluation_uses_filename_labels_without_writing_to_db(self):
        db = ROOT / "data/fish_features_v3.sqlite"
        if not db.is_file():
            self.skipTest("DB v3 chưa được xây trên máy")
        with tempfile.TemporaryDirectory() as temporary:
            csv_path = Path(temporary) / "evaluation.csv"
            with (
                patch("database_lifecycle.record_evaluation") as record,
                redirect_stdout(StringIO()),
            ):
                evaluate_main(db, None, csv_path, 1)
            self.assertTrue(csv_path.is_file())
            self.assertEqual(len(csv_path.read_text(encoding="utf-8-sig").splitlines()), 6)
            record.assert_called_once()

    def test_stored_unaffected_groups_match_reference_databases(self):
        paths = [ROOT / f"data/fish_features{suffix}.sqlite" for suffix in ("", "_v2", "_v3")]
        if not all(path.is_file() for path in paths):
            self.skipTest("Cần đủ DB v1, v2 và v3")
        with sqlite3.connect(paths[2]) as connection:
            connection.execute("ATTACH DATABASE ? AS v1", (str(paths[0]),))
            connection.execute("ATTACH DATABASE ? AS v2", (str(paths[1]),))
            exact_base = connection.execute("""
                SELECT COUNT(*) FROM main.images i
                JOIN v1.images a ON a.filename=i.filename
                JOIN main.features f ON f.image_id=i.id
                JOIN v1.features g ON g.image_id=a.id
                WHERE f.hsv_hist=g.hsv_hist AND f.color_moments=g.color_moments
                  AND f.aspect_ratio=g.aspect_ratio AND f.solidity=g.solidity
                  AND f.extent=g.extent AND f.contour_profile=g.contour_profile
                  AND f.fourier_descriptor=g.fourier_descriptor
                  AND f.uniform_lbp=g.uniform_lbp
            """).fetchone()[0]
            exact_glcm = connection.execute("""
                SELECT COUNT(*) FROM main.images i
                JOIN v2.images a ON a.filename=i.filename
                JOIN main.features f ON f.image_id=i.id
                JOIN v2.features g ON g.image_id=a.id
                WHERE f.glcm=g.glcm AND f.glcm_pair_counts=g.glcm_pair_counts
                  AND f.glcm_fallback_count=g.glcm_fallback_count
            """).fetchone()[0]
        self.assertEqual((exact_base, exact_glcm), (1000, 1000))


if __name__ == "__main__":
    unittest.main()
