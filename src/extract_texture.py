"""Bước 3.8: GLCM và Circular Uniform LBP theo mục 2.1 báo cáo.

Ví dụ: python src/extract_texture.py data/images --species 3 22 105 320 368 \
    --csv texture_sample.csv
"""

import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from preview_mask import segment_fish


NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
LEVELS = 16  # Cấu hình triển khai: lượng tử hóa xám 0..255 thành 0..15.
OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))  # 0°, 45°, 90°, 135° theo Bảng 2.
GLCM_NAMES = ("ASM", "Contrast", "Homogeneity", "Correlation", "Entropy")
P, R = 8, 1  # Ví dụ Circular LBP/Uniform LBP mục 2.1.3–2.1.4.


def glcm_statistics(probabilities: np.ndarray) -> np.ndarray:
    """Năm đại lượng trong mục 2.1.2.6, theo thứ tự GLCM_NAMES."""
    if probabilities.shape != (LEVELS, LEVELS) or not np.isclose(probabilities.sum(), 1):
        raise ValueError("Ma trận GLCM cần 16x16 và có tổng 1")
    i, j = np.indices(probabilities.shape)
    delta = i - j
    asm = np.sum(probabilities**2)
    contrast = np.sum(delta**2 * probabilities)
    homogeneity = np.sum(probabilities / (1 + delta**2))
    pi = probabilities.sum(axis=1)
    pj = probabilities.sum(axis=0)
    mui = np.dot(np.arange(LEVELS), pi)
    muj = np.dot(np.arange(LEVELS), pj)
    vari = np.dot((np.arange(LEVELS) - mui)**2, pi)
    varj = np.dot((np.arange(LEVELS) - muj)**2, pj)
    if vari < 1e-12 or varj < 1e-12:
        correlation = 1.0  # Trường hợp phương sai biên bằng 0, theo quy ước báo cáo.
    else:
        correlation = np.sum((i - mui) * (j - muj) * probabilities) / np.sqrt(vari * varj)
    nonzero = probabilities[probabilities > 0]
    entropy = -np.sum(nonzero * np.log2(nonzero))
    return np.array([asm, contrast, homogeneity, correlation, entropy], dtype=np.float64)


def masked_glcm(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Đếm cặp có cả hai pixel nằm trong cá, có thứ tự, không đối xứng hóa."""
    if gray.shape != mask.shape or gray.dtype != np.uint8:
        raise ValueError("Cần ảnh xám uint8 và mask có cùng kích thước")
    values = (gray // (256 // LEVELS)).astype(np.int32)
    h, w = gray.shape
    features, counts = [], []
    for dr, dc in OFFSETS:
        y0, y1 = max(0, -dr), min(h, h - dr)
        x0, x1 = max(0, -dc), min(w, w - dc)
        valid = mask[y0:y1, x0:x1] & mask[y0 + dr:y1 + dr, x0 + dc:x1 + dc]
        source = values[y0:y1, x0:x1][valid]
        target = values[y0 + dr:y1 + dr, x0 + dc:x1 + dc][valid]
        count = len(source)
        if count == 0:
            raise ValueError(f"Không có cặp pixel hợp lệ cho offset {(dr, dc)}")
        matrix = np.bincount(source * LEVELS + target, minlength=LEVELS**2)
        probabilities = matrix.reshape(LEVELS, LEVELS).astype(np.float64) / count
        features.append(glcm_statistics(probabilities))
        counts.append(count)
    return np.concatenate(features), counts


def _uniform_mapping() -> np.ndarray:
    """58 mã uniform theo thứ tự mã gốc tăng dần; non-uniform nhận nhãn 58."""
    mapping = np.full(256, 58, dtype=np.uint8)
    label = 0
    for code in range(256):
        bits = np.array([(code >> p) & 1 for p in range(P)], dtype=np.uint8)
        transitions = int(np.count_nonzero(bits != np.roll(bits, 1)))
        if transitions <= 2:
            mapping[code] = label
            label += 1
    if label != 58:
        raise AssertionError("Phải có đúng 58 mã uniform với P=8")
    return mapping


UNIFORM_MAP = _uniform_mapping()


def circular_uniform_lbp(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """P=8,R=1, bilinear; chỉ tính ở tâm có cả lân cận 3x3 thuộc vùng cá."""
    if gray.shape != mask.shape or gray.dtype != np.uint8:
        raise ValueError("Cần ảnh xám uint8 và mask có cùng kích thước")
    valid_centers = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    ys, xs = np.nonzero(valid_centers)
    if len(xs) == 0:
        raise ValueError("Không có pixel cá với lân cận hợp lệ")
    gray_float = gray.astype(np.float64)
    center = gray_float[ys, xs]
    codes = np.zeros(len(xs), dtype=np.uint8)
    for p in range(P):
        angle = 2 * np.pi * p / P
        sample_x = xs + R * np.cos(angle)
        sample_y = ys - R * np.sin(angle)
        neighbor = ndimage.map_coordinates(gray_float, [sample_y, sample_x],
                                            order=1, mode="nearest", prefilter=False)
        codes |= ((neighbor + 1e-9 >= center).astype(np.uint8) << p)
    histogram = np.bincount(UNIFORM_MAP[codes], minlength=59).astype(np.float64)
    histogram /= len(codes)
    return histogram, len(codes)


def texture_features(image: Image.Image, mask: np.ndarray):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    glcm, pair_counts = masked_glcm(gray, mask)
    lbp, valid_centers = circular_uniform_lbp(gray, mask)
    if glcm.shape != (20,) or lbp.shape != (59,) or not np.isclose(lbp.sum(), 1):
        raise ValueError("Vector đặc trưng kết cấu không hợp lệ")
    return glcm, lbp, pair_counts, valid_centers


def main(folder: Path, species_ids: list[int], csv_path: Path):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục ảnh: {folder}")
    by_species: dict[int, list[Path]] = {}
    for path in sorted(folder.glob("*.png")):
        match = NAME_RE.fullmatch(path.stem)
        if match:
            by_species.setdefault(int(match.group(1)), []).append(path)
    records = []
    for species_id in species_ids:
        group = by_species.get(species_id, [])
        if not group:
            print(f"Không có mã loài {species_id}; bỏ qua")
            continue
        path = group[len(group) // 2]
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask, _, _ = segment_fish(image)
        glcm, lbp, counts, n = texture_features(image, mask)
        records.append((path.name, glcm, lbp, counts, n))
        print(f"{path.name}\n  GLCM 0°: ASM={glcm[0]:.6f}, Contrast={glcm[1]:.4f}, "
              f"Homogeneity={glcm[2]:.6f}, Correlation={glcm[3]:.6f}, Entropy={glcm[4]:.4f}"
              f"\n  ULBP: vị trí={n}, h0={lbp[0]:.4f}, h57={lbp[57]:.4f}, "
              f"non-uniform={lbp[58]:.4f}, tổng={lbp.sum():.6f}")
    if not records:
        raise SystemExit("Không có ảnh hợp lệ")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "pairs_0", "pairs_45", "pairs_90", "pairs_135", "lbp_centers"] +
                        [f"{name}_{angle}" for angle in (0, 45, 90, 135) for name in GLCM_NAMES] +
                        [f"lbp_h{index:02d}" for index in range(59)])
        for name, glcm, lbp, counts, n in records:
            writer.writerow([name] + counts + [n] + [f"{value:.10f}" for value in glcm] +
                            [f"{value:.10f}" for value in lbp])
    print(f"Đã lưu vector GLCM 20 chiều và ULBP 59 chiều: {csv_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--csv", type=Path, default=Path("outputs/samples/texture_sample.csv"))
    args = parser.parse_args()
    main(args.folder, args.species, args.csv)
