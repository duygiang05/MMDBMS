"""Bước 3.4: Aspect Ratio, Solidity, Extent theo mục 2.2.3 báo cáo.

Chạy: python src/extract_geometry.py data/images --species 3 22 105 320 368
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


def geometry_features(mask: np.ndarray, bbox: tuple[int, int, int, int]):
    """Tính A, AH và ba tỷ số theo cùng đơn vị diện tích pixel.

    AH là số pixel của bao lồi đã tô kín trên mask cùng kích thước ảnh,
    tránh chia diện tích pixel A cho diện tích polygon liên tục khác quy ước.
    """
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Mask rỗng hoặc không phải ảnh một kênh")
    x0, y0, x1, y1 = bbox  # Bbox dạng nửa mở.
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        raise ValueError("Bounding box không hợp lệ")

    area = int(mask.sum())
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Không có đường bao để tạo bao lồi")
    contour = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(contour)
    hull_image = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_image, hull, 1)
    hull_area = int(hull_image.sum())
    if hull_area < area:
        raise ValueError("Diện tích bao lồi nhỏ hơn diện tích cá; cần kiểm tra mặt nạ")

    aspect_ratio = width / height
    solidity = area / hull_area
    extent = area / (width * height)
    return (width, height, area, hull_area, aspect_ratio, solidity, extent)


def main(folder: Path, species_ids: list[int], output: Path):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục: {folder}")
    groups = {}
    for path in sorted(folder.glob("*.png")):
        match = NAME_RE.fullmatch(path.stem)
        if match:
            groups.setdefault(int(match.group(1)), []).append(path)

    rows = []
    for species_id in species_ids:
        group = groups.get(species_id, [])
        if not group:
            print(f"Không có mã loài {species_id}; bỏ qua")
            continue
        path = group[len(group) // 2]
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask, bbox, _ = segment_fish(image)
        width, height, area, hull_area, ar, solidity, extent = geometry_features(mask, bbox)
        print(
            f"{path.name}\n  bbox={width}x{height}, A={area}, AH={hull_area}"
            f"\n  AR={ar:.4f}, Solidity={solidity:.4f}, Extent={extent:.4f}"
        )
        rows.append(
            [
                path.name,
                width,
                height,
                area,
                hull_area,
                f"{ar:.10f}",
                f"{solidity:.10f}",
                f"{extent:.10f}",
            ]
        )

    if not rows:
        raise SystemExit("Không có ảnh để trích hình học")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "file",
                "bbox_width",
                "bbox_height",
                "area_A",
                "hull_area_AH",
                "aspect_ratio",
                "solidity",
                "extent",
            ]
        )
        writer.writerows(rows)
    print(f"Đã lưu bảng hình học: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--csv", type=Path, default=Path("outputs/samples/geometry_sample.csv"))
    args = parser.parse_args()
    main(args.folder, args.species, args.csv)
