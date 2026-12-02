"""Audit tables must record a reproducible Top 5 and protect publications."""

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backfill_texture import EXTRA_COLUMNS  # noqa: E402
from backfill_texture import V2_SIGNATURE as TEXTURE_SIGNATURE
from build_database import V3_CORE_SCHEMA, V3_SIGNATURE  # noqa: E402
from database_lifecycle import VECTOR_DIMS, record_evaluation, record_query  # noqa: E402
from document_database import install  # noqa: E402
from search_fish import GROUPS, WEIGHT_OPTIONS  # noqa: E402


class DatabaseLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "v3.sqlite"
        with closing(sqlite3.connect(self.db)) as connection:
            connection.executescript(V3_CORE_SCHEMA)
            for name, kind in {**EXTRA_COLUMNS, "glcm_fallback_count": "INTEGER"}.items():
                connection.execute(f"ALTER TABLE features ADD COLUMN {name} {kind}")
            connection.executemany(
                "INSERT INTO configuration(key,value) VALUES(?,?)",
                [
                    ("feature_version", "v3"),
                    ("feature_spec", V3_SIGNATURE),
                    ("texture_spec", TEXTURE_SIGNATURE),
                    ("image_folder", str(self.root)),
                ],
            )
            install(connection)
            connection.executemany(
                """
                INSERT INTO images(id,filename,width,height,mask_area,
                                   bbox_x0,bbox_y0,bbox_x1,bbox_y1)
                VALUES(?,?,640,320,100,0,0,20,10)
            """,
                ((i, f"species_1_fish_{i}.png") for i in range(1, 6)),
            )
            connection.execute(
                """
                INSERT INTO index_versions
                (version_id,base_signature_sha256,texture_signature_sha256,dataset_sha256,
                 image_count,feature_count,mask_count,total_dimensions,active)
                VALUES('v3-test',?,?,?,5,5,5,2001,1)
            """,
                ("0" * 64, "1" * 64, "2" * 64),
            )
            connection.commit()
        self.query = self.root / "query.png"
        Image.new("RGB", (20, 10), "white").save(self.query)

    def test_history_contains_five_results_and_eight_contributions(self):
        weights = WEIGHT_OPTIONS["family_equal"]
        raw = {group: np.full(5, 0.2) for group in GROUPS}
        normalized = {group: np.full(5, 0.2) for group in GROUPS}
        result = {
            "images": [(i, f"species_1_fish_{i}.png", 1, "fish") for i in range(1, 6)],
            "order": [0, 1, 2, 3, 4],
            "raw": raw,
            "normalized": normalized,
            "weights": weights,
            "scales": {group: 1.0 for group in GROUPS},
            "vectors": tuple(np.full(size, 0.25) for size in VECTOR_DIMS),
            "total": np.full(5, 0.2),
            "score": np.full(5, 80.0),
            "preview": self.root / "output" / "top5.jpg",
        }
        query_id = record_query(self.db, result, self.query, "family_equal", execution_ms=12.5)
        with closing(sqlite3.connect(self.db)) as connection:
            history = connection.execute(
                """
                SELECT preprocessing_mode,execution_ms,weighting_mode,query_path,
                       query_sha256,query_vector_json,query_vector_sha256
                FROM retrieval_history WHERE query_id=?
            """,
                (query_id,),
            ).fetchone()
            rows = connection.execute(
                """
                SELECT rank,contributions_json,total_distance
                FROM retrieval_results WHERE query_id=? ORDER BY rank
            """,
                (query_id,),
            ).fetchall()
            self.assertEqual(connection.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(history[:3], ("white", 12.5, "family_equal"))
        self.assertFalse(Path(history[3]).is_absolute())
        self.assertEqual((self.db.parent / history[3]).read_bytes(), self.query.read_bytes())
        self.assertEqual(len(history[4]), 64)
        vector = json.loads(history[5])
        self.assertEqual(len(vector), 2001)
        self.assertEqual(set(vector), {0.25})
        self.assertEqual(len(history[6]), 64)
        self.assertEqual([row[0] for row in rows], [1, 2, 3, 4, 5])
        for _, contributions_json, distance in rows:
            contributions = json.loads(contributions_json)
            self.assertEqual(set(contributions), set(GROUPS))
            self.assertAlmostEqual(sum(contributions.values()), distance)

    def test_missing_or_wrong_query_vector_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Thiếu tám nhóm"):
            record_query(self.db, {"vectors": None}, self.query, "family_equal")
        with self.assertRaisesRegex(ValueError, "sai số chiều"):
            record_query(
                self.db,
                {"vectors": tuple(np.zeros(1) for _ in VECTOR_DIMS)},
                self.query,
                "family_equal",
            )
        non_finite = [np.zeros(size) for size in VECTOR_DIMS]
        non_finite[0][0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN/Inf"):
            record_query(self.db, {"vectors": non_finite}, self.query, "family_equal")

    def test_evaluation_and_feature_mutation_invalidate_index(self):
        stats = {
            "family_equal": {
                key: [0.5, 0.25] for key in ("top1", "hit5", "precision5", "recall5", "ap5", "rr5")
            }
        }
        record_evaluation(self.db, stats, 2, self.root / "eval.csv", "exclude_self")
        with closing(sqlite3.connect(self.db)) as connection:
            self.assertEqual(
                connection.execute("SELECT query_count,top1 FROM evaluation_runs").fetchone(),
                (2, 0.375),
            )
            # The core feature table is mutable; a change must invalidate the active snapshot.
            arrays = [json.dumps([0] * size) for size in (192, 9, 1152, 6, 256, 10)]
            connection.execute(
                """INSERT INTO features
                (image_id,hsv_hist,color_moments,spatial_hsv,region_pixel_counts,
                 aspect_ratio,solidity,extent,hull_area,contour_profile,
                 fourier_descriptor,f1_abs)
                VALUES(1,?,?,?,?,1,1,1,1,?,?,1)""",
                arrays,
            )
            self.assertIsNone(
                connection.execute(
                    "SELECT version_id FROM index_versions WHERE active=1"
                ).fetchone()
            )

    def test_feature_dimensions_are_checked_on_write(self):
        with closing(sqlite3.connect(self.db)) as connection:
            arrays = [json.dumps([0] * size) for size in (192, 9, 1152, 6, 256, 10)]
            with self.assertRaisesRegex(sqlite3.IntegrityError, "dimensions invalid"):
                connection.execute(
                    """INSERT INTO features
                    (image_id,hsv_hist,color_moments,spatial_hsv,region_pixel_counts,
                     aspect_ratio,solidity,extent,hull_area,contour_profile,
                     fourier_descriptor,f1_abs)
                    VALUES(1,?,?,?,?,1,1,1,1,?,?,1)""",
                    ["[]", *arrays[1:]],
                )
            connection.execute(
                """INSERT INTO features
                (image_id,hsv_hist,color_moments,spatial_hsv,region_pixel_counts,
                 aspect_ratio,solidity,extent,hull_area,contour_profile,
                 fourier_descriptor,f1_abs)
                VALUES(1,?,?,?,?,1,1,1,1,?,?,1)""",
                arrays,
            )
            with self.assertRaisesRegex(sqlite3.IntegrityError, "dimensions invalid"):
                connection.execute("UPDATE features SET glcm='[]' WHERE image_id=1")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "dimensions invalid"):
                connection.execute("UPDATE features SET hsv_hist='broken' WHERE image_id=1")

    def test_published_vector_cannot_be_edited(self):
        with closing(sqlite3.connect(self.db)) as connection:
            connection.execute("PRAGMA foreign_keys=ON")
            vector = json.dumps([0] * 2001)
            connection.execute(
                """
                INSERT INTO index_entries(version_id,image_id,filename,image_sha256,
                                          mask_sha256,feature_sha256,raw_vector)
                VALUES('v3-test',1,'species_1_fish_1.png',?,?,?,?)
            """,
                ("0" * 64, "1" * 64, "2" * 64, vector),
            )
            with self.assertRaisesRegex(sqlite3.IntegrityError, "cannot be edited"):
                connection.execute("""
                    UPDATE index_entries SET filename='changed.png'
                    WHERE version_id='v3-test' AND image_id=1
                """)


if __name__ == "__main__":
    unittest.main()
