"""Exact gallery images cannot be returned after an upload renames the file."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from search_fish import eligible_candidates  # noqa: E402


class EligibleCandidatesTests(unittest.TestCase):
    def test_excludes_all_identical_files_but_keeps_same_size_nonmatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gallery = root / "images"
            gallery.mkdir()
            (gallery / "first.png").write_bytes(b"same image")
            (gallery / "second.png").write_bytes(b"same image")
            (gallery / "different.png").write_bytes(b"other data")
            query = root / "uploaded.png"
            query.write_bytes(b"same image")
            images = [
                (1, "first.png", 1, ""),
                (2, "second.png", 1, ""),
                (3, "different.png", 1, ""),
            ]

            self.assertEqual(
                eligible_candidates(query, images, gallery).tolist(), [False, False, True]
            )


if __name__ == "__main__":
    unittest.main()
