"""Bước 3.2: tính Color Moment RGB 9 chiều đúng mục 2.3.3 của báo cáo.

Chạy: python src/extract_color_moments.py data/images --species 3 22 105 320 368
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image

from preview_mask import segment_fish

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
FIELDS = ["mu_R", "mu_G", "mu_B", "sigma_R", "sigma_G", "sigma_B", "tau_R", "tau_G", "tau_B"]


def color_moments(image: Image.Image, mask: np.ndarray) -> np.ndarray:
    """Mean, độ lệch chuẩn tổng thể, căn bậc ba có dấu của moment trung tâm bậc ba.

    Mỗi kênh RGB được chia 255. Mọi phép chia trung bình dùng N pixel cá,
    không dùng N-1. Kết quả theo thứ tự FIELDS.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("Mask rỗng hoặc khác kích thước ảnh")
    pixels = rgb[mask].astype(np.float64) / 255.0
    mu = pixels.mean(axis=0)
    centered = pixels - mu
    sigma = np.sqrt(np.mean(centered**2, axis=0))
    m3 = np.mean(centered**3, axis=0)
    tau = np.cbrt(m3)  # Giữ dấu âm của moment bậc ba; không dùng skewness.
    result = np.concatenate((mu, sigma, tau))
    if result.shape != (9,) or not np.isfinite(result).all():
        raise ValueError("Vector moment không hợp lệ")
    return result


def report_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Đúng phép thử ở mục 2.3.3.4: RMS ba kênh cho mỗi nhóm, rồi TB ba nhóm."""
    if a.shape != (9,) or b.shape != (9,):
        raise ValueError("Cần hai vector 9 chiều")
    groups = [
        np.sqrt(np.mean((a[start : start + 3] - b[start : start + 3]) ** 2)) for start in (0, 3, 6)
    ]
    return float(np.mean(groups))


def main(folder: Path, species_ids: list[int], output: Path, distances_path: Path) -> None:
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
        mask, _, _ = segment_fish(image)
        vector = color_moments(image, mask)
        records.append((path.name, int(mask.sum()), vector))
        print(path.name)
        print("  mean RGB =", np.round(vector[:3], 4).tolist())
        print("  std RGB  =", np.round(vector[3:6], 4).tolist())
        print("  tau RGB  =", np.round(vector[6:9], 4).tolist())

    if not records:
        raise SystemExit("Không có ảnh để trích Color Moment")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "mask_pixels"] + FIELDS)
        for name, count, vector in records:
            writer.writerow([name, count] + [f"{x:.10f}" for x in vector])

    distances_path.parent.mkdir(parents=True, exist_ok=True)
    with distances_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query\\candidate"] + [name for name, _, _ in records])
        for name_a, _, vector_a in records:
            writer.writerow(
                [name_a]
                + [f"{report_distance(vector_a, vector_b):.4f}" for _, _, vector_b in records]
            )
    print(f"Đã lưu vector: {output.resolve()}")
    print(f"Đã lưu ma trận khoảng cách: {distances_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument(
        "--csv", type=Path, default=Path("outputs/samples/color_moments_sample.csv")
    )
    parser.add_argument(
        "--distances", type=Path, default=Path("outputs/samples/color_moments_distances_sample.csv")
    )
    args = parser.parse_args()
    main(args.folder, args.species, args.csv, args.distances)
