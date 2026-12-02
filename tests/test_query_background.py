"""Checks for the RMBG query branch without downloading model weights."""

import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import query_background
import search_fish
from preview_mask import segment_fish

GALLERY_IMAGE = ROOT / "data/images/species_101_cheilinus_chlorourus_946.png"


class QueryBackgroundTests(unittest.TestCase):
    def test_colored_background_uses_rmbg_mask_and_existing_alignment(self):
        with Image.open(GALLERY_IMAGE) as opened:
            original = opened.convert("RGB")
        source_mask, _, _ = segment_fish(original)
        colored = np.asarray(original).copy()
        colored[~source_mask] = (30, 120, 180)
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "colored_fish.png"
            Image.fromarray(colored).save(image_path)
            with (
                patch(
                    "search_fish.predict_alpha", return_value=source_mask.astype(np.float32)
                ) as model_call,
                patch("search_fish.align", wraps=search_fish.align) as align_call,
                redirect_stdout(StringIO()),
            ):
                vectors, aligned = search_fish.extract_query(
                    image_path, Path(temporary) / "preprocessed"
                )
            model_call.assert_called_once()
            align_call.assert_called_once()
            self.assertTrue(align_call.call_args.kwargs["antialias_mask"])
            np.testing.assert_array_equal(align_call.call_args.args[0], colored)
            np.testing.assert_array_equal(align_call.call_args.args[1], source_mask)
            self.assertEqual(aligned.size, (640, 320))
            self.assertEqual(tuple(vector.shape for vector in vectors), search_fish.EXPECTED_SHAPES)
            self.assertTrue((Path(temporary) / "preprocessed/query_aligned.png").is_file())
            self.assertTrue((Path(temporary) / "preprocessed/query_mask.png").is_file())
            self.assertTrue((Path(temporary) / "preprocessed/query_alpha.png").is_file())
            self.assertTrue((Path(temporary) / "preprocessed/query_source_mask.png").is_file())
            self.assertTrue((Path(temporary) / "preprocessed/query_feature_mask.png").is_file())
            self.assertTrue((Path(temporary) / "preprocessed/query_overlay.png").is_file())
            with Image.open(
                Path(temporary) / "preprocessed/query_source_mask.png"
            ) as source_preview:
                self.assertEqual(source_preview.size, original.size)
            with Image.open(
                Path(temporary) / "preprocessed/query_feature_mask.png"
            ) as feature_preview:
                self.assertEqual(feature_preview.size, (640, 320))
                with Image.open(Path(temporary) / "preprocessed/query_mask.png") as aligned_preview:
                    np.testing.assert_array_equal(
                        np.asarray(feature_preview), np.asarray(aligned_preview) > 0
                    )

    def test_white_background_does_not_load_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            processed = Path(temporary) / "preprocessed"
            processed.mkdir()
            for name in ("query_alpha.png", "query_source_mask.png", "query_overlay.png"):
                (processed / name).write_bytes(b"old preview")
            with (
                patch(
                    "search_fish.predict_alpha", side_effect=AssertionError("model loaded")
                ) as model_call,
                redirect_stdout(StringIO()),
            ):
                vectors, image = search_fish.extract_query(GALLERY_IMAGE, processed)
            self.assertTrue((processed / "query_aligned.png").is_file())
            self.assertTrue((processed / "query_feature_mask.png").is_file())
            self.assertTrue((processed / "query_mask.png").is_file())
            self.assertFalse((processed / "query_alpha.png").exists())
            self.assertFalse((processed / "query_source_mask.png").exists())
            self.assertFalse((processed / "query_overlay.png").exists())
        model_call.assert_not_called()
        self.assertEqual(image.size, (640, 320))
        self.assertEqual(tuple(vector.shape for vector in vectors), search_fish.EXPECTED_SHAPES)

    def test_fast_mode_uses_smaller_rmbg_and_optional_head_side(self):
        with Image.open(GALLERY_IMAGE) as opened:
            original = opened.convert("RGB")
        source_mask, _, _ = segment_fish(original)
        colored = np.asarray(original).copy()
        colored[~source_mask] = (30, 120, 180)
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "colored_fish.png"
            processed = Path(temporary) / "preprocessed"
            Image.fromarray(colored).save(image_path)
            with (
                patch(
                    "search_fish.predict_alpha", return_value=source_mask.astype(np.float32)
                ) as model_call,
                patch("search_fish.align", wraps=search_fish.align) as align_call,
                redirect_stdout(StringIO()),
            ):
                vectors, image = search_fish.extract_query(
                    image_path,
                    processed,
                    rmbg_size=256,
                    head_side="left",
                    save_overlay=False,
                    axis_max_size=1400,
                )
            model_call.assert_called_once()
            self.assertEqual(model_call.call_args.kwargs["input_size"], 256)
            self.assertEqual(align_call.call_args.kwargs["head_side"], "left")
            self.assertEqual(align_call.call_args.kwargs["axis_max_size"], 1400)
            self.assertEqual(image.size, (640, 320))
            self.assertEqual(tuple(vector.shape for vector in vectors), search_fish.EXPECTED_SHAPES)
            self.assertTrue((processed / "query_source_mask.png").is_file())
            self.assertFalse((processed / "query_overlay.png").exists())

    def test_invalid_masks_have_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "sai kích thước"):
            query_background.alpha_to_mask(np.ones((3, 4), np.float32), (5, 3))
        with self.assertRaisesRegex(ValueError, "rỗng"):
            query_background.alpha_to_mask(np.zeros((3, 4), np.float32), (4, 3))
        with self.assertRaisesRegex(ValueError, "diện tích bất thường"):
            query_background.alpha_to_mask(np.ones((10, 10), np.float32), (10, 10))

    def test_mask_keeps_largest_component_and_fills_hole(self):
        alpha = np.zeros((20, 20), np.float32)
        alpha[5:15, 5:15] = 1
        alpha[9, 9] = 0
        alpha[1, 1] = 1
        mask = query_background.alpha_to_mask(alpha, (20, 20))
        self.assertTrue(mask[9, 9])
        self.assertFalse(mask[1, 1])
        self.assertEqual(int(mask.sum()), 100)

    def test_missing_model_dependencies_have_install_instruction(self):
        with patch.object(query_background.importlib.util, "find_spec", return_value=None):
            with self.assertRaisesRegex(
                query_background.BackgroundUnavailable, "requirements-rmbg.txt"
            ):
                query_background._get_runtime()

    def test_missing_checkpoint_and_login_have_clear_instruction(self):
        with (
            patch.object(query_background.importlib.util, "find_spec", return_value=object()),
            patch("huggingface_hub.get_token", return_value=None),
            patch("huggingface_hub.try_to_load_from_cache", return_value=None),
        ):
            with self.assertRaisesRegex(query_background.BackgroundUnavailable, "hf auth login"):
                query_background._get_runtime()


if __name__ == "__main__":
    unittest.main()
