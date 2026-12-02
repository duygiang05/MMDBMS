"""The release DB must retain the gallery and remove local query history."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from scripts.prepare_github_db import EXPECTED_GALLERY_SIZE, prepare


class PrepareGithubDatabaseTests(unittest.TestCase):
    def test_release_keeps_gallery_and_evaluation_but_backs_up_history(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            (data / "images").mkdir(parents=True)
            database = data / "fish_features_v3.sqlite"
            with closing(sqlite3.connect(database)) as connection:
                connection.executescript("""
                    PRAGMA foreign_keys=ON;
                    CREATE TABLE configuration(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE images(id INTEGER PRIMARY KEY);
                    CREATE TABLE features(id INTEGER PRIMARY KEY);
                    CREATE TABLE gallery_masks(id INTEGER PRIMARY KEY);
                    CREATE TABLE index_entries(id INTEGER PRIMARY KEY);
                    CREATE TABLE retrieval_history(id INTEGER PRIMARY KEY);
                    CREATE TABLE retrieval_results(
                        id INTEGER PRIMARY KEY,
                        query_id INTEGER REFERENCES retrieval_history(id) ON DELETE CASCADE
                    );
                    CREATE TABLE evaluation_runs(id INTEGER PRIMARY KEY);
                """)
                connection.executemany(
                    "INSERT INTO configuration(key,value) VALUES(?,?)",
                    [("feature_version", "v3"), ("image_folder", str(data / "images"))],
                )
                for table in ("images", "features", "gallery_masks", "index_entries"):
                    connection.executemany(
                        f"INSERT INTO {table}(id) VALUES(?)",
                        ((number,) for number in range(1, EXPECTED_GALLERY_SIZE + 1)),
                    )
                connection.execute("INSERT INTO retrieval_history(id) VALUES(1)")
                connection.execute("INSERT INTO retrieval_results(id,query_id) VALUES(1,1)")
                connection.execute("INSERT INTO evaluation_runs(id) VALUES(1)")
                connection.commit()

            backup = prepare(database, root / "outputs")

            with closing(sqlite3.connect(database)) as release:
                self.assertEqual(release.execute("SELECT COUNT(*) FROM images").fetchone()[0], 1000)
                self.assertEqual(
                    release.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0], 1
                )
                self.assertEqual(
                    release.execute("SELECT COUNT(*) FROM retrieval_history").fetchone()[0], 0
                )
                self.assertEqual(
                    release.execute("SELECT COUNT(*) FROM retrieval_results").fetchone()[0], 0
                )
                self.assertEqual(
                    release.execute(
                        "SELECT value FROM configuration WHERE key='image_folder'"
                    ).fetchone()[0],
                    "images",
                )
            with closing(sqlite3.connect(backup)) as original:
                self.assertEqual(
                    original.execute("SELECT COUNT(*) FROM retrieval_history").fetchone()[0], 1
                )


if __name__ == "__main__":
    unittest.main()
