"""Bước 3.6: Fourier Descriptor từ contour phức, theo mục 2.2.5 báo cáo.

Ví dụ: python src/extract_fourier.py data/images --species 3 22 105 320 368 \
    --csv fourier_sample.csv --distances fourier_distances_sample.csv
"""

import argparse
import csv
import re
from pathlib import Path

import numpy as np
from PIL import Image

from extract_contour_profile import N_SAMPLES, contour_profile
from preview_mask import segment_fish

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
COEFFICIENTS = tuple(range(2, 12))  # Bảng 16: D2, D3, ..., D11 (10 chiều).


def fourier_descriptor(sampled: np.ndarray) -> tuple[np.ndarray, float, float]:
    """DFT z=x+j*y; bỏ F0, chia biên độ F2..F11 cho |F1|.

    Trả về vector 10 chiều, |F1| và tỷ lệ |F1| / biên độ lớn nhất khác F0.
    """
    if sampled.shape != (N_SAMPLES, 2) or not np.isfinite(sampled).all():
        raise ValueError(f"Cần {N_SAMPLES} điểm contour hữu hạn, mỗi điểm gồm x, y")
    z = sampled[:, 0] + 1j * sampled[:, 1]
    coefficients = np.fft.fft(z) / len(z)  # Hệ số 1/N theo công thức báo cáo.
    amplitudes = np.abs(coefficients)
    reference = float(amplitudes[1])
    largest = float(np.max(amplitudes[1:]))
    reference_ratio = reference / largest if largest > 0 else 0.0
    if reference_ratio < 1e-6:
        raise ValueError("|F1| quá nhỏ để chuẩn hóa; hãy kiểm tra contour và chiều duyệt")
    descriptor = amplitudes[list(COEFFICIENTS)] / reference
    return descriptor, reference, reference_ratio


def main(folder: Path, species_ids: list[int], output: Path, distances: Path):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục: {folder}")

    groups: dict[int, list[Path]] = {}
    for path in sorted(folder.glob("*.png")):
        match = NAME_RE.fullmatch(path.stem)
        if match:
            groups.setdefault(int(match.group(1)), []).append(path)

    records: list[tuple[str, np.ndarray, float, float]] = []
    for species_id in species_ids:
        group = groups.get(species_id, [])
        if not group:
            print(f"Không có mã loài {species_id}; bỏ qua")
            continue
        path = group[len(group) // 2]  # Cùng quy tắc chọn ảnh với các bước mẫu.
        with Image.open(path) as source:
            image = source.convert("RGB")
        mask, _, _ = segment_fish(image)
        _, _, _, _, sampled = contour_profile(mask)
        descriptor, reference, ratio = fourier_descriptor(sampled)
        records.append((path.name, descriptor, reference, ratio))
        print(
            f"{path.name}\n  |F1|={reference:.6f}, tỷ lệ chuẩn hóa={ratio:.6f}"
            f"\n  D2={descriptor[0]:.6f}, D3={descriptor[1]:.6f}, D11={descriptor[-1]:.6f}"
        )

    if not records:
        raise SystemExit("Không có ảnh để trích Fourier Descriptor")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "abs_F1", "F1_relative_to_max"] + [f"D{k}" for k in COEFFICIENTS])
        for name, descriptor, reference, ratio in records:
            writer.writerow(
                [name, f"{reference:.10f}", f"{ratio:.10f}"]
                + [f"{value:.10f}" for value in descriptor]
            )

    # Khoảng cách L2 giữa hai vector 10 chiều chỉ để khảo sát riêng nhóm Fourier.
    distances.parent.mkdir(parents=True, exist_ok=True)
    with distances.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file"] + [record[0] for record in records])
        for name, descriptor, _, _ in records:
            writer.writerow(
                [name] + [f"{np.linalg.norm(descriptor - other[1]):.6f}" for other in records]
            )

    print(f"Đã lưu vector: {output.resolve()}")
    print(f"Đã lưu ma trận khoảng cách L2: {distances.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--csv", type=Path, default=Path("outputs/samples/fourier_sample.csv"))
    parser.add_argument(
        "--distances", type=Path, default=Path("outputs/samples/fourier_distances_sample.csv")
    )
    args = parser.parse_args()
    main(args.folder, args.species, args.csv, args.distances)
