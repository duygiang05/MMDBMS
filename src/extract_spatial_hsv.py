"""Bước 3.3: Spatial HSV 3 cột x 2 hàng theo mục 2.3.4 báo cáo.

Chạy: python src/extract_spatial_hsv.py data/images --species 3 22 105 320 368
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image

from extract_hsv import DIMENSION, hellinger, hsv_histogram
from preview_mask import segment_fish

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
REGIONS = 6


def spatial_histograms(image: Image.Image, mask: np.ndarray, bbox: tuple[int, int, int, int]):
    """R1-R3 ở hàng trên, R4-R6 ở hàng dưới; chỉ đếm pixel cá.

    Mốc chia trong bbox nửa mở: x0+floor(k*W/3), k=0..3;
    y0+floor(k*H/2), k=0..2, để tái lập các bảng thực nghiệm trong báo cáo.
    """
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    xcuts = [x0 + k * w // 3 for k in range(4)]
    ycuts = [y0 + k * h // 2 for k in range(3)]
    histograms = []
    counts = []
    for row in range(2):
        for col in range(3):
            region = np.zeros_like(mask, dtype=bool)
            region[ycuts[row] : ycuts[row + 1], xcuts[col] : xcuts[col + 1]] = True
            local_mask = mask & region
            n = int(local_mask.sum())
            if n == 0:
                raise ValueError(f"Vùng R{row * 3 + col + 1} không có pixel cá")
            counts.append(n)
            histograms.append(hsv_histogram(image, local_mask))
    result = np.stack(histograms)
    if result.shape != (REGIONS, DIMENSION) or not np.allclose(result.sum(axis=1), 1):
        raise ValueError("Histogram Spatial không hợp lệ")
    if sum(counts) != int(mask.sum()):
        raise ValueError("Tổng pixel sáu vùng khác diện tích mask")
    return result, counts


def spatial_distance(a: np.ndarray, b: np.ndarray):
    if a.shape != (REGIONS, DIMENSION) or b.shape != (REGIONS, DIMENSION):
        raise ValueError("Cần hai ma trận 6 x 192")
    regional = [hellinger(a[r], b[r]) for r in range(REGIONS)]
    return float(np.mean(regional)), regional


def main(
    folder: Path, species_ids: list[int], output: Path, distances_path: Path, regions_path: Path
):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục: {folder}")
    groups = {}
    for path in sorted(folder.glob("*.png")):
        match = NAME_RE.fullmatch(path.stem)
        if match:
            groups.setdefault(int(match.group(1)), []).append(path)

    records = []
    for species_id in species_ids:
        group = groups.get(species_id, [])
        if not group:
            print(f"Không có mã loài {species_id}; bỏ qua")
            continue
        path = group[len(group) // 2]
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask, bbox, _ = segment_fish(image)
        histograms, counts = spatial_histograms(image, mask, bbox)
        records.append((path.name, histograms, counts))
        print(f"{path.name} | R1-R6 pixel: {counts} | tổng={sum(counts)} | mỗi histogram tổng=1")

    if not records:
        raise SystemExit("Không có ảnh để trích Spatial HSV")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["file"]
            + [f"n_R{r + 1}" for r in range(REGIONS)]
            + [f"R{r + 1}_h{k:03d}" for r in range(REGIONS) for k in range(DIMENSION)]
        )
        for name, histograms, counts in records:
            writer.writerow([name] + counts + [f"{v:.10f}" for v in histograms.ravel()])

    distances_path.parent.mkdir(parents=True, exist_ok=True)
    with distances_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query\\candidate"] + [name for name, _, _ in records])
        for name_a, hist_a, _ in records:
            writer.writerow(
                [name_a]
                + [f"{spatial_distance(hist_a, hist_b)[0]:.4f}" for _, hist_b, _ in records]
            )

    regions_path.parent.mkdir(parents=True, exist_ok=True)
    with regions_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query", "candidate"] + [f"d_R{r + 1}" for r in range(REGIONS)] + ["mean"])
        for i, (name_a, hist_a, _) in enumerate(records):
            for name_b, hist_b, _ in records[i + 1 :]:
                mean, regional = spatial_distance(hist_a, hist_b)
                writer.writerow([name_a, name_b] + [f"{v:.4f}" for v in regional] + [f"{mean:.4f}"])
    print(f"Đã lưu vector: {output.resolve()}")
    print(f"Đã lưu ma trận: {distances_path.resolve()}")
    print(f"Đã lưu khoảng cách R1-R6 từng cặp: {regions_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--csv", type=Path, default=Path("outputs/samples/spatial_hsv_sample.csv"))
    parser.add_argument(
        "--distances", type=Path, default=Path("outputs/samples/spatial_hsv_distances_sample.csv")
    )
    parser.add_argument(
        "--regions", type=Path, default=Path("outputs/samples/spatial_hsv_regions_sample.csv")
    )
    args = parser.parse_args()
    main(args.folder, args.species, args.csv, args.distances, args.regions)
