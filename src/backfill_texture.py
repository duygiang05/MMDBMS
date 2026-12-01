"""Bổ sung GLCM 20 chiều và Uniform LBP 59 chiều vào CSDL ảnh cá đã tạo.

Thử 5 ảnh đầu: python src/backfill_texture.py data/images --db data/fish_features.sqlite --limit 5
Nạp tất cả:     python src/backfill_texture.py data/images --db data/fish_features.sqlite
Chạy lại tự bỏ qua ảnh đã có kết cấu; --refresh để tính lại.
"""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from build_database import encode
from extract_texture import LEVELS, OFFSETS, P, R, texture_features
from preview_mask import segment_fish


TEXTURE_SPEC = {
    "gray_conversion": "OpenCV_RGB2GRAY_uint8",
    "glcm": {"levels": LEVELS, "quantization": "gray//16", "offsets_dr_dc": OFFSETS,
             "ordered_pairs": True, "symmetric": False,
             "order": "for each offset: ASM,Contrast,Homogeneity,Correlation,Entropy",
             "dimension": 20},
    "uniform_lbp": {"P": P, "R": R, "sample_order": "right_then_counterclockwise",
                    "interpolation": "bilinear", "valid_centers": "mask_3x3_all_true",
                    "uniform_labels": "ascending_original_code", "non_uniform_label": 58,
                    "dimension": 59},
}
SIGNATURE = json.dumps(TEXTURE_SPEC, sort_keys=True, separators=(",", ":"))
EXTRA_COLUMNS = {
    "glcm": "TEXT",
    "uniform_lbp": "TEXT",
    "glcm_pair_counts": "TEXT",
    "lbp_valid_centers": "INTEGER",
}


def prepare_db(connection: sqlite3.Connection, folder: Path) -> None:
    connection.execute("PRAGMA foreign_keys=ON")
    root = connection.execute("SELECT value FROM configuration WHERE key='image_folder'").fetchone()
    if root is None or root[0] != str(folder.resolve()):
        raise ValueError("Thư mục ảnh khác thư mục đã đăng ký trong CSDL")
    existing = connection.execute("SELECT value FROM configuration WHERE key='texture_spec'").fetchone()
    if existing is not None and existing[0] != SIGNATURE:
        raise ValueError("Cấu hình kết cấu trong CSDL khác chương trình hiện tại")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(features)")}
    if not {"image_id", "hsv_hist", "fourier_descriptor"}.issubset(columns):
        raise ValueError("Bảng features chưa đúng định dạng CSDL cá")
    with connection:
        for name, column_type in EXTRA_COLUMNS.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE features ADD COLUMN {name} {column_type}")
        connection.execute("INSERT OR IGNORE INTO configuration(key,value) VALUES('texture_spec',?)",
                           (SIGNATURE,))


def main(folder: Path, db_path: Path, limit: int | None, refresh: bool) -> None:
    if not folder.is_dir() or not db_path.is_file():
        raise SystemExit("Cần thư mục ảnh và CSDL SQLite đã tạo")
    if limit is not None and limit <= 0:
        raise SystemExit("--limit phải là số dương")
    connection = sqlite3.connect(db_path)
    try:
        prepare_db(connection, folder)
        rows = connection.execute("""
            SELECT i.id,i.filename,i.mask_area,f.glcm,f.uniform_lbp
            FROM images i JOIN features f ON f.image_id=i.id ORDER BY i.id
        """).fetchall()
        if limit is not None:
            rows = rows[:limit]
        counts = {"added": 0, "updated": 0, "skipped": 0, "errors": 0}
        for index, (image_id, filename, area, old_glcm, old_lbp) in enumerate(rows, 1):
            if not refresh and old_glcm is not None and old_lbp is not None:
                counts["skipped"] += 1
                continue
            path = folder / filename
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                mask, _, _ = segment_fish(image)
                if int(mask.sum()) != area:
                    raise ValueError("Diện tích mask khác bản đã lưu; ảnh có thể đã thay đổi")
                glcm, lbp, pairs, n = texture_features(image, mask)
                if (glcm.shape != (20,) or lbp.shape != (59,) or not np.isfinite(glcm).all()
                        or not np.isfinite(lbp).all() or not np.isclose(lbp.sum(), 1)):
                    raise ValueError("Vector GLCM/Uniform LBP không hợp lệ")
                with connection:
                    connection.execute("""
                        UPDATE features SET glcm=?,uniform_lbp=?,glcm_pair_counts=?,
                                            lbp_valid_centers=? WHERE image_id=?
                    """, (encode(glcm), encode(lbp), encode(pairs), n, image_id))
                counts["updated" if old_glcm is not None else "added"] += 1
            except (ValueError, OSError, sqlite3.Error) as exc:
                counts["errors"] += 1
                print(f"LỖI {filename}: {exc}")
            if index % 50 == 0 or index == len(rows):
                print(f"Tiến độ {index}/{len(rows)} | mới={counts['added']} "
                      f"cập nhật={counts['updated']} bỏ qua={counts['skipped']} "
                      f"lỗi={counts['errors']}")

        total, complete, species = connection.execute("""
            SELECT (SELECT count(*) FROM images),
                   (SELECT count(*) FROM features WHERE glcm IS NOT NULL AND uniform_lbp IS NOT NULL),
                   (SELECT count(DISTINCT species_id) FROM images)
        """).fetchone()
        print(f"CSDL: {db_path.resolve()}\nẢnh={total}, đủ kết cấu={complete}, loài={species}")
        for image_id, filename, glcm_text, lbp_text in connection.execute("""
            SELECT i.id,i.filename,f.glcm,f.uniform_lbp FROM images i
            JOIN features f ON f.image_id=i.id WHERE f.glcm IS NOT NULL
            ORDER BY i.id LIMIT 5
        """):
            g, h = json.loads(glcm_text), json.loads(lbp_text)
            print(f"  id={image_id}: {filename} | GLCM={len(g)} chiều "
                  f"Contrast 0°={g[1]:.4f} | LBP={len(h)} chiều, non-uniform={h[58]:.4f}")
        if counts["errors"]:
            raise SystemExit(f"Còn {counts['errors']} ảnh lỗi; gửi các dòng LỖI để kiểm tra")
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features.sqlite"))
    parser.add_argument("--limit", type=int, help="Chỉ nạp n ảnh đầu tiên theo id để kiểm tra")
    parser.add_argument("--refresh", action="store_true", help="Tính lại ảnh đã lưu kết cấu")
    args = parser.parse_args()
    main(args.folder, args.db, args.limit, args.refresh)
