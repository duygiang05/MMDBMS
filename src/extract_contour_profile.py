"""Bước 3.5: Centroid Distance Signature theo mục 2.2.4 báo cáo.

Chạy: python src/extract_contour_profile.py data/images --species 3 22 105 320 368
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
N_SAMPLES = 256  # Cấu hình thử: ví dụ báo cáo có chỉ số 0, 32, ..., 224.


def contour_profile(mask: np.ndarray, n_samples: int = N_SAMPLES):
    """Lấy mẫu đều theo chu vi; cố định điểm trái nhất và chiều duyệt.

    Trả tâm diện tích, chiều dài contour, bán kính trung bình, profile chuẩn hóa,
    các tọa độ contour đã lấy mẫu để vẽ hoặc tính Fourier ở bước tiếp theo.
    """
    if mask.ndim != 2 or not mask.any() or n_samples < 3:
        raise ValueError("Mask hoặc số điểm lấy mẫu không hợp lệ")
    ys, xs = np.nonzero(mask)
    centroid = (float(xs.mean()), float(ys.mean()))  # Tâm theo toàn bộ pixel cá.

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("Không có contour ngoài")
    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0, :].astype(np.float64)
    if len(points) < 3:
        raise ValueError("Contour quá ngắn")

    # Chọn chiều duyệt sao cho diện tích có hướng luôn dương theo OpenCV.
    if cv2.contourArea(contour, oriented=True) < 0:
        points = points[::-1].copy()
    # Cá đầu trái: chọn điểm x nhỏ nhất; nếu nhiều điểm, lấy y gần tâm diện tích.
    left = np.flatnonzero(points[:, 0] == points[:, 0].min())
    start = int(left[np.argmin(np.abs(points[left, 1] - centroid[1]))])
    points = np.roll(points, -start, axis=0)

    closed = np.vstack([points, points[0]])
    lengths = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    perimeter = float(cumulative[-1])
    if perimeter <= 0:
        raise ValueError("Chiều dài contour bằng 0")
    positions = np.arange(n_samples, dtype=np.float64) * perimeter / n_samples
    sampled_x = np.interp(positions, cumulative, closed[:, 0])
    sampled_y = np.interp(positions, cumulative, closed[:, 1])
    sampled = np.column_stack((sampled_x, sampled_y))

    radii = np.hypot(sampled_x - centroid[0], sampled_y - centroid[1])
    mean_radius = float(radii.mean())
    if mean_radius <= 0:
        raise ValueError("Bán kính trung bình bằng 0")
    normalized = radii / mean_radius
    return centroid, perimeter, mean_radius, normalized, sampled


def save_plot(records, path: Path):
    # Import khi thực sự cần vẽ; vector CSV vẫn có thể dùng độc lập.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    for name, _, _, _, profile in records:
        match = NAME_RE.fullmatch(Path(name).stem)
        label = f"species_{match.group(1)}" if match else name[:24]
        ax.plot(np.arange(len(profile)), profile, label=label, linewidth=1.35)
    ax.set(
        xlabel="Chỉ số điểm trên contour (0–255)",
        ylabel="Khoảng cách tới tâm / bán kính TB",
        title="Centroid Distance Profile - năm ảnh cá mẫu",
        xlim=(0, N_SAMPLES - 1),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(folder: Path, species_ids: list[int], output: Path, plot_path: Path):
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
        mask, _, _ = segment_fish(image)
        center, perimeter, mean_radius, profile, sampled = contour_profile(mask)
        assert (
            profile.shape == (N_SAMPLES,)
            and np.isfinite(profile).all()
            and np.isclose(profile.mean(), 1)
        )
        records.append((path.name, center, perimeter, mean_radius, profile))
        print(
            f"{path.name}\n  tâm=({center[0]:.2f}, {center[1]:.2f}), chu vi={perimeter:.2f}, "
            f"bán kính TB={mean_radius:.2f}, P[0]={profile[0]:.4f}, P[32]={profile[32]:.4f}"
        )

    if not records:
        raise SystemExit("Không có ảnh để trích Contour Profile")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["file", "centroid_x", "centroid_y", "perimeter", "mean_radius"]
            + [f"p{i:03d}" for i in range(N_SAMPLES)]
        )
        for name, center, perimeter, radius, profile in records:
            writer.writerow(
                [name, f"{center[0]:.8f}", f"{center[1]:.8f}", f"{perimeter:.8f}", f"{radius:.8f}"]
                + [f"{v:.10f}" for v in profile]
            )
    save_plot(records, plot_path)
    print(f"Đã lưu vector: {output.resolve()}")
    print(f"Đã lưu đồ thị: {plot_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument(
        "--csv", type=Path, default=Path("outputs/samples/contour_profiles_sample.csv")
    )
    parser.add_argument(
        "--plot", type=Path, default=Path("outputs/samples/contour_profiles_sample.png")
    )
    args = parser.parse_args()
    main(args.folder, args.species, args.csv, args.plot)
