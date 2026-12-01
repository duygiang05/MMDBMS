"""Phần 4: tìm Top 5 ảnh cá bằng tám nhóm đặc trưng đã lưu trong SQLite.

Thử với ảnh có sẵn (tự loại chính ảnh truy vấn):
python src/search_fish.py data/images/species_3_acanthaluteres_spilomelanurus_12.png \
    --db data/fish_features.sqlite --csv outputs/search/search_details.csv --preview outputs/search/search_top5.jpg

Ảnh nền tự nhiên được tự thử tách bằng GrabCut, căn ngang và lưu bản xử lý
cạnh kết quả. Hãy kiểm tra ảnh đã xử lý trước khi diễn giải Top 5.

Chuẩn hóa theo phân vị 90 của khoảng cách truy vấn -> CSDL. Mặc định
family_equal: màu, hình dạng, kết cấu mỗi họ đóng góp 1/3; --weighting all_equal
giữ cấu hình cũ 1/8 mỗi đặc trưng. Đây vẫn là hai cấu hình thử nghiệm.
"""

import argparse
import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from backfill_texture import SIGNATURE as TEXTURE_SIGNATURE
from build_database import SIGNATURE as BASE_SIGNATURE
from extract_color_moments import color_moments
from extract_contour_profile import contour_profile
from extract_fourier import fourier_descriptor
from extract_geometry import geometry_features
from extract_hsv import hsv_histogram
from extract_spatial_hsv import spatial_histograms
from extract_texture import texture_features
from normalize_fish import (align, dark_background_mask, grabcut_mask,
                            light_uniform_background_threshold,
                            mostly_white_background, save_png)
from preview_mask import segment_fish


GROUPS = ("hsv", "moments", "spatial", "geometry", "profile", "fourier", "glcm", "lbp")
EXPECTED_SHAPES = ((192,), (9,), (1152,), (3,), (256,), (10,), (20,), (59,))
WEIGHT_OPTIONS = {
    "all_equal": {group: 1 / 8 for group in GROUPS},
    "family_equal": {**{group: 1 / 9 for group in ("hsv", "moments", "spatial")},
                     **{group: 1 / 9 for group in ("geometry", "profile", "fourier")},
                     **{group: 1 / 6 for group in ("glcm", "lbp")}},
}


def extract_query(path: Path, processed_dir: Path | None = None):
    """Tiền xử lý ảnh mới và trích đúng tám nhóm như khi xây CSDL."""
    with Image.open(path) as source:
        original = ImageOps.exif_transpose(source).convert("RGB")
    rgb = np.asarray(original)
    if not mostly_white_background(rgb):
        threshold = light_uniform_background_threshold(rgb)
        if threshold is not None:
            source_mask = dark_background_mask(rgb, threshold)
            method = "ngưỡng nền sáng"
        else:
            height, width = rgb.shape[:2]
            margin_x, margin_y = max(1, round(width * .04)), max(1, round(height * .04))
            source_mask = grabcut_mask(rgb, (margin_x, margin_y,
                                             width - margin_x, height - margin_y))
            method = "GrabCut tự động"
        try:
            aligned, aligned_mask, info = align(rgb, source_mask, head=None,
                                                head_side=None, dorsal=None)
        except ValueError as exc:
            raise ValueError(f"Không thể tự căn ảnh: {exc}. Hãy dùng normalize_fish.py "
                             "với --head hoặc --head-side.") from exc
        if processed_dir is not None:
            overlay = rgb.copy()
            overlay[source_mask] = np.uint8(.55 * overlay[source_mask] +
                                               .45 * np.array([255, 30, 30]))
            save_png(aligned, processed_dir / "query_aligned.png")
            save_png(aligned_mask, processed_dir / "query_mask.png")
            save_png(overlay, processed_dir / "query_overlay.png")
        image = Image.fromarray(aligned)
        print(f"Đã tự tách nền và căn ảnh bằng {method}: {info}")
    elif original.size != (640, 320):
        fitted = ImageOps.contain(original, (640, 320), method=Image.Resampling.LANCZOS)
        image = Image.new("RGB", (640, 320), "white")
        image.paste(fitted, ((640 - fitted.width) // 2, (320 - fitted.height) // 2))
        print(f"Đã đưa ảnh truy vấn {original.size} về 640x320 (giữ tỷ lệ, nền trắng)")
    else:
        image = original
    mask, bbox, _ = segment_fish(image)
    area_ratio = float(mask.mean())
    if not (0.02 <= area_ratio <= 0.80):
        raise ValueError(f"Vùng cá chiếm {area_ratio:.1%}; hãy kiểm tra nền và mặt nạ ảnh truy vấn")
    hist = hsv_histogram(image, mask)
    moments = color_moments(image, mask)
    spatial, region_counts = spatial_histograms(image, mask, bbox)
    _, _, _, _, ar, solidity, extent = geometry_features(mask, bbox)
    _, _, _, profile, sampled = contour_profile(mask)
    fourier, _, _ = fourier_descriptor(sampled)
    glcm, lbp, _, _ = texture_features(image, mask)
    vectors = (hist, moments, spatial.reshape(-1),
               np.array([ar, solidity, extent]), profile, fourier, glcm, lbp)
    print(f"Ảnh truy vấn: {path.name} | mask={int(mask.sum())} pixel ({area_ratio:.1%}) "
          f"| AR={ar:.4f}, Solidity={solidity:.4f}, Extent={extent:.4f}")
    print(f"  HSV tổng={hist.sum():.6f}, vùng R1–R6={region_counts}, "
          f"Moment RGB mean={np.round(moments[:3], 4).tolist()}")
    print(f"  Profile P[0]={profile[0]:.4f}, Fourier D2={fourier[0]:.4f}, "
          f"GLCM Contrast 0°={glcm[1]:.4f}, LBP non-uniform={lbp[58]:.4f}")
    return tuple(np.asarray(v, dtype=np.float64) for v in vectors), image


def read_index(path: Path):
    if not path.is_file():
        raise ValueError(f"Chưa có CSDL: {path}")
    connection = sqlite3.connect(path)
    try:
        settings = dict(connection.execute("SELECT key,value FROM configuration"))
        if (settings.get("feature_spec") != BASE_SIGNATURE or
                settings.get("texture_spec") != TEXTURE_SIGNATURE):
            raise ValueError("CSDL không cùng cấu hình trích xuất với chương trình; kiểm tra các file .py")
        local_folder = path.resolve().parent / "images"
        folder = local_folder if local_folder.is_dir() else Path(settings["image_folder"])
        rows = connection.execute("""
            SELECT i.id,i.filename,i.species_id,i.species_name,
                   f.hsv_hist,f.color_moments,f.spatial_hsv,
                   f.aspect_ratio,f.solidity,f.extent,f.contour_profile,
                   f.fourier_descriptor,f.glcm,f.uniform_lbp
            FROM images i JOIN features f ON f.image_id=i.id ORDER BY i.id
        """).fetchall()
    finally:
        connection.close()
    if len(rows) < 5:
        raise ValueError("Cần ít nhất 5 ảnh đã lập chỉ mục để tìm Top 5")

    images, columns = [], [[] for _ in GROUPS]
    for row in rows:
        (image_id, name, species_id, species_name, hist, moments, spatial, ar, sol, ext,
         profile, fourier, glcm, lbp) = row
        if glcm is None or lbp is None:
            raise ValueError(f"Ảnh id={image_id} thiếu đặc trưng kết cấu")
        images.append((image_id, name, species_id, species_name))
        values = (json.loads(hist), json.loads(moments), json.loads(spatial),
                  [ar, sol, ext], json.loads(profile), json.loads(fourier),
                  json.loads(glcm), json.loads(lbp))
        for collection, value in zip(columns, values):
            collection.append(value)
    matrices = tuple(np.asarray(items, dtype=np.float64) for items in columns)
    for group, matrix, shape in zip(GROUPS, matrices, EXPECTED_SHAPES):
        if matrix.shape != (len(images), *shape) or not np.isfinite(matrix).all():
            raise ValueError(f"Vector {group} trong CSDL có chiều/giá trị không hợp lệ")
    return images, matrices, folder


def hellinger_many(histograms: np.ndarray, query: np.ndarray) -> np.ndarray:
    overlap = np.sum(np.sqrt(np.maximum(histograms, 0) * np.maximum(query, 0)), axis=-1)
    return np.sqrt(np.clip(1.0 - overlap, 0.0, 1.0))


def robust_spread(matrix: np.ndarray) -> np.ndarray:
    """Chia từng tọa độ theo khoảng P90-P10 của 1.000 ảnh; tránh chia cho 0."""
    spread = np.percentile(matrix, 90, axis=0) - np.percentile(matrix, 10, axis=0)
    return np.where(spread > 1e-8, spread, 1.0)


def distances(query: tuple[np.ndarray, ...], database: tuple[np.ndarray, ...],
              spreads: dict[str, np.ndarray] | None = None):
    h, m, s, g, p, f, t, l = database
    qh, qm, qs, qg, qp, qf, qt, ql = query
    raw = {}
    raw["hsv"] = hellinger_many(h, qh)
    dif_m = (m - qm).reshape(-1, 3, 3)
    raw["moments"] = np.sqrt(np.mean(dif_m**2, axis=2)).mean(axis=1)
    raw["spatial"] = hellinger_many(s.reshape(-1, 6, 192), qs.reshape(6, 192)).mean(axis=1)
    geometry_spread = spreads["geometry"] if spreads is not None else robust_spread(g)
    texture_spread = spreads["glcm"] if spreads is not None else robust_spread(t)
    raw["geometry"] = np.sqrt(np.mean(((g - qg) / geometry_spread)**2, axis=1))
    raw["profile"] = np.sqrt(np.mean((p - qp)**2, axis=1))
    raw["fourier"] = np.sqrt(np.mean((f - qf)**2, axis=1))
    raw["glcm"] = np.sqrt(np.mean(((t - qt) / texture_spread)**2, axis=1))
    raw["lbp"] = hellinger_many(l, ql)
    return raw


def rank(raw: dict[str, np.ndarray], eligible: np.ndarray,
         weights: dict[str, float] | None = None):
    if weights is None:
        weights = WEIGHT_OPTIONS["family_equal"]
    if set(weights) != set(GROUPS) or not np.isclose(sum(weights.values()), 1):
        raise ValueError("Trọng số tám nhóm phải có đủ và tổng bằng 1")
    normalized, p90 = {}, {}
    for group in GROUPS:
        scale = float(np.percentile(raw[group][eligible], 90))
        p90[group] = scale
        normalized[group] = np.clip(raw[group] / scale, 0, 1) if scale > 1e-12 else np.zeros_like(raw[group])
    total = sum(weights[group] * normalized[group] for group in GROUPS)
    similarity = np.clip(100 * (1 - total), 0, 100)
    return normalized, p90, total, similarity


def load_weights(path: Path) -> dict[str, float]:
    """Đọc tám trọng số từ JSON do optimize_weights.py tạo."""
    data = json.loads(path.read_text(encoding="utf-8"))
    values = data.get("weights")
    if not isinstance(values, dict) or set(values) != set(GROUPS):
        raise ValueError("File trọng số cần đủ tám tên nhóm đặc trưng")
    weights = {name: float(values[name]) for name in GROUPS}
    if (any(not np.isfinite(value) or value < 0 for value in weights.values())
            or not np.isclose(sum(weights.values()), 1.0, atol=1e-6)):
        raise ValueError("Trọng số phải không âm, hữu hạn và tổng bằng 1")
    return weights


def save_details(path: Path, images, raw, norm, total, score, eligible):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "id", "file", "species_id", "species_name"] +
                        [f"raw_{group}" for group in GROUPS] +
                        [f"norm_{group}" for group in GROUPS] +
                        ["total_distance", "similarity_percent"])
        order = [i for i in np.lexsort((np.array([im[1] for im in images]), total)) if eligible[i]]
        for place, idx in enumerate(order, 1):
            writer.writerow([place, *images[idx]] +
                            [f"{raw[group][idx]:.8f}" for group in GROUPS] +
                            [f"{norm[group][idx]:.8f}" for group in GROUPS] +
                            [f"{total[idx]:.8f}", f"{score[idx]:.4f}"])
    return order


def save_preview(path: Path, query_image: Image.Image, images, order, folder: Path, scores):
    width, cell_h = 336, 216
    canvas = Image.new("RGB", (width * 3, cell_h * 2), "#eeeeee")
    draw = ImageDraw.Draw(canvas)
    paths = [None] + [folder / images[idx][1] for idx in order[:5]]
    for n, file in enumerate(paths):
        col, row = n % 3, n // 3
        if file is None:
            im, label, sub = query_image, "Ảnh truy vấn", ""
        else:
            with Image.open(file) as source:
                im = source.convert("RGB")
            image_id, name, sid, _ = images[order[n - 1]]
            label, sub = f"#{n} | ID {image_id} | species_{sid} | {scores[order[n - 1]]:.2f}%", name
        thumb = ImageOps.contain(im, (320, 160))
        canvas.paste(thumb, (col * width + 8, row * cell_h + 5))
        draw.text((col * width + 8, row * cell_h + 170), label, fill="black")
        draw.text((col * width + 8, row * cell_h + 189), sub[:48], fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=94)


def main(query_path: Path, db_path: Path, csv_path: Path, preview_path: Path,
         weighting: str = "family_equal", weights_json: Path | None = None):
    if not query_path.is_file():
        raise SystemExit(f"Không thấy ảnh truy vấn: {query_path}")
    images, database, folder = read_index(db_path)
    query, query_image = extract_query(query_path, preview_path.parent / "preprocessed")
    raw = distances(query, database)
    eligible = np.array([(folder / name).resolve() != query_path.resolve()
                         for _, name, _, _ in images], dtype=bool)
    if int(eligible.sum()) < 5:
        raise ValueError("Cần ít nhất năm ảnh khác ảnh truy vấn")
    weights = load_weights(weights_json) if weights_json is not None else WEIGHT_OPTIONS[weighting]
    norm, p90, total, score = rank(raw, eligible, weights)
    order = save_details(csv_path, images, raw, norm, total, score, eligible)
    save_preview(preview_path, query_image, images, order, folder, score)
    print(f"Đã so sánh {int(eligible.sum())} ảnh | cấu hình "
          f"{weights_json if weights_json is not None else weighting}")
    print("Trọng số: " + ", ".join(f"{g}={weights[g]:.4f}" for g in GROUPS))
    print("Phân vị 90 dùng chuẩn hóa: " + ", ".join(f"{g}={p90[g]:.4f}" for g in GROUPS))
    print("Top 5 (điểm chỉ là độ gần theo cấu hình thử nghiệm, không phải xác suất cùng loài):")
    for place, idx in enumerate(order[:5], 1):
        image_id, name, species_id, _ = images[idx]
        print(f"{place}. ID={image_id}, species_{species_id} | {name} "
              f"| D={total[idx]:.4f} | tương đồng={score[idx]:.2f}%")
        print("   raw:  " + ", ".join(f"{g}={raw[g][idx]:.4f}" for g in GROUPS))
        print("   norm: " + ", ".join(f"{g}={norm[g][idx]:.4f}" for g in GROUPS))
    print(f"Chi tiết mọi ảnh: {csv_path.resolve()}\nẢnh Top 5: {preview_path.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path, help="Ảnh cá mới hoặc ảnh có sẵn để thử (tự loại chính nó)")
    parser.add_argument("--db", type=Path, default=Path("data/fish_features.sqlite"))
    parser.add_argument("--csv", type=Path, default=Path("outputs/search/search_details.csv"))
    parser.add_argument("--preview", type=Path, default=Path("outputs/search/search_top5.jpg"))
    parser.add_argument("--weighting", choices=tuple(WEIGHT_OPTIONS), default="family_equal",
                        help="Cách chia trọng số; mặc định cân bằng ba họ đặc trưng")
    parser.add_argument("--weights-json", type=Path,
                        help="File trọng số đã điều chỉnh; nếu có, ưu tiên hơn --weighting")
    args = parser.parse_args()
    main(args.query, args.db, args.csv, args.preview, args.weighting, args.weights_json)
