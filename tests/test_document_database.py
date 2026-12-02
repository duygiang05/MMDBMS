"""V3 documentation objects must be repeatable and leave search rows intact."""

import json
import sqlite3
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backfill_texture import EXTRA_COLUMNS  # noqa: E402
from backfill_texture import V2_SIGNATURE as TEXTURE_SIGNATURE
from build_database import V3_CORE_SCHEMA, V3_SIGNATURE  # noqa: E402
from document_database import COLUMNS, column_dictionary, install, summary  # noqa: E402


class DatabaseDocumentationTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.executescript(V3_CORE_SCHEMA)
        for name, kind in {**EXTRA_COLUMNS, "glcm_fallback_count": "INTEGER"}.items():
            self.db.execute(f"ALTER TABLE features ADD COLUMN {name} {kind}")
        self.db.executemany(
            "INSERT INTO configuration(key,value) VALUES(?,?)",
            [
                ("feature_version", "v3"),
                ("feature_spec", V3_SIGNATURE),
                ("texture_spec", TEXTURE_SIGNATURE),
                ("image_folder", "data/images"),
            ],
        )

    def tearDown(self):
        self.db.close()

    def test_install_is_idempotent_and_reports_vector_dimensions(self):
        self.db.execute("""INSERT INTO images
            (id,filename,width,height,mask_area,
             bbox_x0,bbox_y0,bbox_x1,bbox_y1)
            VALUES(1,'species_1_fish_1.png',640,320,100,0,0,20,10)""")
        arrays = [json.dumps([0] * n) for n in (192, 9, 1152, 6, 256, 10, 320, 59, 64)]
        self.db.execute(
            """INSERT INTO features
            (image_id,hsv_hist,color_moments,spatial_hsv,region_pixel_counts,
             aspect_ratio,solidity,extent,hull_area,contour_profile,
             fourier_descriptor,f1_abs,glcm,uniform_lbp,glcm_pair_counts,
             lbp_valid_centers,glcm_fallback_count)
            VALUES(1,?,?,?,?,1,1,1,100,?,?,1,?,?,?,100,0)""",
            arrays,
        )
        original = self.db.execute("SELECT * FROM features").fetchone()
        install(self.db)
        install(self.db)
        self.assertEqual(self.db.execute("SELECT * FROM features").fetchone(), original)
        self.assertEqual(len(COLUMNS), 9)
        self.assertEqual(len(column_dictionary(self.db, "features")), len(COLUMNS["features"]))
        self.assertEqual(
            self.db.execute("""SELECT COUNT(*) FROM sqlite_master
            WHERE type='view'""").fetchone()[0],
            4,
        )
        self.assertEqual(
            self.db.execute("SELECT complete_v3 FROM v_feature_quality").fetchone()[0], 1
        )
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM v_fish_dataset").fetchone()[0], 1)
        report = summary(self.db)
        self.assertEqual(
            (report["images"], report["features"], report["complete_v3"], report["dimensions"]),
            (1, 1, 1, 2001),
        )
        self.assertEqual(report["integrity"], "ok")

    def test_v3_image_has_no_stored_species_and_checks_geometry(self):
        self.assertNotIn("species", COLUMNS)
        self.assertNotIn("species_id", COLUMNS["images"])
        self.assertNotIn("species_name", COLUMNS["images"])
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("""INSERT INTO images
                (filename,width,height,mask_area,bbox_x0,bbox_y0,bbox_x1,bbox_y1)
                VALUES('x.png',640,320,100,0,0,641,10)""")

    def test_rejects_wrong_version_before_creating_objects(self):
        self.db.execute("UPDATE configuration SET value='v1' WHERE key='feature_version'")
        with self.assertRaisesRegex(ValueError, "Chỉ bổ sung"):
            install(self.db)
        self.assertIsNone(
            self.db.execute("""
            SELECT name FROM sqlite_master WHERE name='gallery_masks'""").fetchone()
        )


if __name__ == "__main__":
    unittest.main()
