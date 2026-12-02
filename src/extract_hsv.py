"""Bước 3.1: trích histogram HSV 192 chiều cho một số ảnh cá.

Chạy: python src/extract_hsv.py data/images --species 3 22 105 320 368
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from preview_mask import segment_fish

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
H_BINS, S_BINS, V_BINS = 12, 4, 4
DIMENSION = H_BINS * S_BINS * V_BINS


def hsv_histogram(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Chỉ đếm pixel cá. Bin V đổi nhanh nhất, sau đó S rồi H."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("Mask rỗng hoặc không cùng kích thước ảnh")

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    fish_pixels = hsv[mask]
    h = fish_pixels[:, 0].astype(np.int32) // 15  # H: 0..179 => 12 bin.
    s = fish_pixels[:, 1].astype(np.int32) // 64  # S: 0..255 => 4 bin.
    v = fish_pixels[:, 2].astype(np.int32) // 64  # V: 0..255 => 4 bin.
    indices = (h * S_BINS + s) * V_BINS + v
    histogram = np.bincount(indices, minlength=DIMENSION).astype(np.float64)
    histogram /= len(fish_pixels)  # Chuẩn hóa L1, tổng bằng 1.
    return histogram


def hellinger(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != (DIMENSION,) or b.shape != (DIMENSION,):
        raise ValueError("Cần hai histogram cùng 192 chiều")
    overlap = float(np.sum(np.sqrt(a * b)))
    return float(np.sqrt(max(0.0, 1.0 - min(overlap, 1.0))))


def main(folder: Path, species_ids: list[int], output: Path, distances_path: Path):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục: {folder}")
    by_species = {}
    for path in sorted(folder.glob("*.png")):
        match = NAME_RE.fullmatch(path.stem)
        if match:
            by_species.setdefault(int(match.group(1)), []).append(path)

    records = []
    for species_id in species_ids:
        group = by_species.get(species_id, [])
        if not group:
            print(f"Không tìm thấy mã loài {species_id}; bỏ qua")
            continue
        path = group[len(group) // 2]
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask, bbox, _ = segment_fish(image)
        hist = hsv_histogram(image, mask)
        assert len(hist) == DIMENSION and np.isfinite(hist).all() and np.isclose(hist.sum(), 1)
        records.append((path.name, int(mask.sum()), hist))
        top = np.argsort(hist)[-3:][::-1]
        bins = ", ".join(f"bin {k}={hist[k]:.4f}" for k in top)
        print(
            f"{path.name} | pixel cá={int(mask.sum())}, bbox={bbox}, tổng={hist.sum():.6f} | {bins}"
        )

    if not records:
        raise SystemExit("Không có ảnh để trích đặc trưng")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "mask_pixels"] + [f"h{i:03d}" for i in range(DIMENSION)])
        for name, count, hist in records:
            writer.writerow([name, count] + [f"{x:.10f}" for x in hist])

    distances_path.parent.mkdir(parents=True, exist_ok=True)
    with distances_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query\\candidate"] + [name for name, _, _ in records])
        for query_name, _, query_hist in records:
            writer.writerow(
                [query_name]
                + [
                    f"{hellinger(query_hist, candidate_hist):.4f}"
                    for _, _, candidate_hist in records
                ]
            )
    print(f"Đã lưu vector: {output.resolve()}")
    print(f"Đã lưu ma trận Hellinger: {distances_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--csv", type=Path, default=Path("outputs/samples/hsv_vectors_sample.csv"))
    parser.add_argument(
        "--distances", type=Path, default=Path("outputs/samples/hsv_distances_sample.csv")
    )
    args = parser.parse_args()
    main(args.folder, args.species, args.csv, args.distances)
