"""The v3 page has one search action and keeps result inspection panels."""

import importlib.util
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


@unittest.skipUnless(
    importlib.util.find_spec("streamlit"), "Cài requirements-streamlit.txt để kiểm tra giao diện"
)
class StreamlitAppTests(unittest.TestCase):
    def test_overlay_marks_only_fish_pixels(self):
        from streamlit_app import create_overlay

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            query_path = folder / "query.png"
            mask_path = folder / "mask.png"
            overlay_path = folder / "overlay.png"
            Image.new("RGB", (4, 2), (20, 40, 60)).save(query_path)
            mask = Image.new("L", (4, 2), 0)
            mask.putpixel((0, 0), 255)
            mask.save(mask_path)

            create_overlay(query_path, mask_path, overlay_path)

            with Image.open(overlay_path) as overlay:
                self.assertEqual(overlay.size, (4, 2))
                self.assertEqual(overlay.getpixel((1, 0)), (20, 40, 60))
                self.assertNotEqual(overlay.getpixel((0, 0)), (20, 40, 60))

    def test_v3_search_shows_top_five_masks_and_distances(self):
        from streamlit.testing.v1 import AppTest

        from search_fish import GROUPS, WEIGHT_OPTIONS

        if not (ROOT / "data/fish_features_v3.sqlite").is_file():
            self.skipTest("Cần DB v3 để mở trang")
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            processed = folder / "preprocessed"
            processed.mkdir()
            for filename in ("query_aligned.png", "query_mask.png", "query_feature_mask.png"):
                Image.new("RGB", (32, 16), "white").save(processed / filename)
            images = []
            for number in range(1, 6):
                name = f"fish_{number}.png"
                Image.new("RGB", (32, 16), (number * 30, 80, 120)).save(folder / name)
                images.append((number, name, None, None))
            values = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
            result = {
                "version": "v3",
                "folder": folder,
                "images": images,
                "order": [0, 1, 2, 3, 4],
                "score": 100 * (1 - values),
                "total": values,
                "raw": {group: values for group in GROUPS},
                "normalized": {group: values for group in GROUPS},
                "weights": WEIGHT_OPTIONS["all_equal"],
                "preview": folder / "search_top5.jpg",
                "query_path": folder / "query.png",
            }
            upload = BytesIO()
            Image.new("RGB", (32, 16), "white").save(upload, format="PNG")

            with (
                patch("search_fish.read_index", return_value="v3-index") as read_index,
                patch("retrieval_service.retrieve", return_value=result) as retrieve,
            ):
                app = AppTest.from_file(str(ROOT / "src/streamlit_app.py")).run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.selectbox), 0)
                self.assertEqual(len(app.get("toggle")), 0)
                self.assertEqual(len(app.get("expander")), 0)
                app.get("file_uploader")[0].upload("fish.png", upload.getvalue(), "image/png").run(
                    timeout=30
                )
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("image")), 1)
                self.assertEqual([button.label for button in app.button], ["Tìm kiếm"])
                app.button[0].click().run(timeout=30)
                self.assertFalse(app.exception)
                self.assertEqual(len(app.get("image")), 9)
                self.assertEqual(len(app.get("dataframe")), 5)
                self.assertTrue(
                    all(len(table.value) == len(GROUPS) for table in app.get("dataframe"))
                )
                self.assertEqual(
                    [box.label for box in app.get("expander")[:2]],
                    ["Xem mask và các bước xử lý", "Xem khoảng cách của 5 kết quả"],
                )
                self.assertEqual(len(app.selectbox), 0)
                self.assertEqual(len(app.get("toggle")), 0)
                read_index.assert_called_once()
                self.assertEqual(read_index.call_args.kwargs["expected_version"], "v3")
                retrieve.assert_called_once()
                self.assertEqual(retrieve.call_args.args[2], "all_equal")
                self.assertIsNone(retrieve.call_args.kwargs["head_side"])


if __name__ == "__main__":
    unittest.main()
