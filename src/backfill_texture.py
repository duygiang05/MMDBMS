"""Bổ sung GLCM (v1: 20, v2/v3: 320) và Uniform LBP 59 chiều vào DB.

V2: python src/backfill_texture.py data/images --db data/fish_features_v2.sqlite --version v2
V3: python src/backfill_texture.py data/images --db data/fish_features_v3.sqlite --version v3
Chạy lại tự bỏ qua ảnh đã có kết cấu; --refresh để tính lại.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from build_database import BASE_SIGNATURES, check_db_target, encode, resolve_registered_image_folder
from extract_lbp import P, R
from extract_texture import DISTANCES as V2_DISTANCES
from extract_texture import GLCM_DIMENSION as V2_DIMENSION
from extract_texture import LEVELS as V2_LEVELS
from extract_texture import texture_features as regional_texture_features
from legacy.texture_v1 import LEVELS, OFFSETS
from legacy.texture_v1 import texture_features as texture_features_v1
from preview_mask import segment_fish

TEXTURE_SPEC = {
    "gray_conversion": "OpenCV_RGB2GRAY_uint8",
    "glcm": {
        "levels": LEVELS,
        "quantization": "gray//16",
        "offsets_dr_dc": OFFSETS,
        "ordered_pairs": True,
        "symmetric": False,
        "order": "for each offset: ASM,Contrast,Homogeneity,Correlation,Entropy",
        "dimension": 20,
    },
    "uniform_lbp": {
        "P": P,
        "R": R,
        "sample_order": "right_then_counterclockwise",
        "interpolation": "bilinear",
        "valid_centers": "mask_3x3_all_true",
        "uniform_labels": "ascending_original_code",
        "non_uniform_label": 58,
        "dimension": 59,
    },
}
SIGNATURE = json.dumps(TEXTURE_SPEC, sort_keys=True, separators=(",", ":"))
V2_TEXTURE_SPEC = {
    **TEXTURE_SPEC,
    "glcm": {
        "levels": V2_LEVELS,
        "quantization": "gray//8",
        "grid": [4, 2],
        "order": "row_major_region,distance,offset,statistic",
        "distances": list(V2_DISTANCES),
        "offsets_dr_dc": OFFSETS,
        "pair_rule": "both_masked_and_same_region",
        "ordered_pairs": True,
        "symmetric": False,
        "empty_pairs": "five_zeros_counted_fallback",
        "statistics": ["ASM", "Contrast", "Homogeneity", "Correlation", "Entropy"],
        "dimension": V2_DIMENSION,
    },
}
V2_SIGNATURE = json.dumps(V2_TEXTURE_SPEC, sort_keys=True, separators=(",", ":"))
EXTRA_COLUMNS = {
    "glcm": "TEXT",
    "uniform_lbp": "TEXT",
    "glcm_pair_counts": "TEXT",
    "lbp_valid_centers": "INTEGER",
}


def prepare_db(connection: sqlite3.Connection, folder: Path, version: str = "v1") -> None:
    if version not in BASE_SIGNATURES:
        raise ValueError(f"Phiên bản đặc trưng không hợp lệ: {version}")
    connection.execute("PRAGMA foreign_keys=ON")
    root = connection.execute("SELECT value FROM configuration WHERE key='image_folder'").fetchone()
    if root is None or resolve_registered_image_folder(connection, root[0]) != folder.resolve():
        raise ValueError("Thư mục ảnh khác thư mục đã đăng ký trong CSDL")
    settings = dict(connection.execute("SELECT key,value FROM configuration"))
    if settings.get("feature_spec") != BASE_SIGNATURES[version]:
        raise ValueError("Cấu hình đặc trưng của DB khác phiên bản yêu cầu")
    if version != "v1" and settings.get("feature_version") != version:
        raise ValueError(f"DB không khai báo đúng phiên bản {version}")
    existing = settings.get("texture_spec")
    signature = V2_SIGNATURE if version in ("v2", "v3") else SIGNATURE
    if existing is not None and existing != signature:
        raise ValueError("Cấu hình kết cấu trong CSDL khác chương trình hiện tại")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(features)")}
    if not {"image_id", "hsv_hist", "fourier_descriptor"}.issubset(columns):
        raise ValueError("Bảng features chưa đúng định dạng CSDL cá")
    with connection:
        columns_to_add = {
            **EXTRA_COLUMNS,
            **({"glcm_fallback_count": "INTEGER"} if version in ("v2", "v3") else {}),
        }
        for name, column_type in columns_to_add.items():
            if name not in columns:
                connection.execute(f"ALTER TABLE features ADD COLUMN {name} {column_type}")
        connection.execute(
            "INSERT OR IGNORE INTO configuration(key,value) VALUES('texture_spec',?)", (signature,)
        )


def main(
    folder: Path, db_path: Path, limit: int | None, refresh: bool, version: str = "v1"
) -> None:
    check_db_target(db_path, version)
    if not folder.is_dir() or not db_path.is_file():
        raise SystemExit("Cần thư mục ảnh và CSDL SQLite đã tạo")
    if limit is not None and limit <= 0:
        raise SystemExit("--limit phải là số dương")
    connection = sqlite3.connect(db_path)
    try:
        prepare_db(connection, folder, version)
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
                mask, bbox, _ = segment_fish(image)
                if int(mask.sum()) != area:
                    raise ValueError("Diện tích mask khác bản đã lưu; ảnh có thể đã thay đổi")
                if version in ("v2", "v3"):
                    glcm, lbp, pairs, n, fallbacks = regional_texture_features(image, mask, bbox)
                else:
                    glcm, lbp, pairs, n = texture_features_v1(image, mask)
                    fallbacks = 0
                if (
                    glcm.shape != ((320,) if version in ("v2", "v3") else (20,))
                    or lbp.shape != (59,)
                    or not np.isfinite(glcm).all()
                    or not np.isfinite(lbp).all()
                    or not np.isclose(lbp.sum(), 1)
                ):
                    raise ValueError("Vector GLCM/Uniform LBP không hợp lệ")
                with connection:
                    if version in ("v2", "v3"):
                        connection.execute(
                            """
                            UPDATE features SET glcm=?,uniform_lbp=?,glcm_pair_counts=?,
                                lbp_valid_centers=?,glcm_fallback_count=? WHERE image_id=?
                        """,
                            (encode(glcm), encode(lbp), encode(pairs), n, fallbacks, image_id),
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE features SET glcm=?,uniform_lbp=?,glcm_pair_counts=?,
                                lbp_valid_centers=? WHERE image_id=?
                        """,
                            (encode(glcm), encode(lbp), encode(pairs), n, image_id),
                        )
                counts["updated" if old_glcm is not None else "added"] += 1
            except (ValueError, OSError, sqlite3.Error) as exc:
                counts["errors"] += 1
                print(f"LỖI {filename}: {exc}")
            if index % 50 == 0 or index == len(rows):
                print(
                    f"Tiến độ {index}/{len(rows)} | mới={counts['added']} "
                    f"cập nhật={counts['updated']} bỏ qua={counts['skipped']} "
                    f"lỗi={counts['errors']}"
                )

        total, complete = connection.execute("""
            SELECT (SELECT count(*) FROM images),
                   (SELECT count(*) FROM features WHERE glcm IS NOT NULL AND uniform_lbp IS NOT NULL)
        """).fetchone()
        if version == "v3":
            print(f"CSDL: {db_path.resolve()}\nẢnh={total}, đủ kết cấu={complete}")
        else:
            species = connection.execute(
                "SELECT count(DISTINCT species_id) FROM images"
            ).fetchone()[0]
            print(f"CSDL: {db_path.resolve()}\nẢnh={total}, đủ kết cấu={complete}, loài={species}")
        if version in ("v2", "v3"):
            fallback_total, affected = connection.execute("""
                SELECT COALESCE(SUM(glcm_fallback_count),0),
                       SUM(CASE WHEN glcm_fallback_count>0 THEN 1 ELSE 0 END)
                FROM features WHERE glcm IS NOT NULL
            """).fetchone()
            print(
                f"GLCM {version}: {fallback_total} tổ hợp thiếu cặp trên {affected or 0} ảnh "
                f"(trong tổng {complete * 64} tổ hợp đã lưu)"
            )
        for image_id, filename, glcm_text, lbp_text in connection.execute("""
            SELECT i.id,i.filename,f.glcm,f.uniform_lbp FROM images i
            JOIN features f ON f.image_id=i.id WHERE f.glcm IS NOT NULL
            ORDER BY i.id LIMIT 5
        """):
            g, h = json.loads(glcm_text), json.loads(lbp_text)
            print(
                f"  id={image_id}: {filename} | GLCM={len(g)} chiều "
                f"Contrast 0°={g[1]:.4f} | LBP={len(h)} chiều, non-uniform={h[58]:.4f}"
            )
        if counts["errors"]:
            raise SystemExit(f"Còn {counts['errors']} ảnh lỗi; gửi các dòng LỖI để kiểm tra")
        if version == "v3":
            # Keep the report-facing catalog and views available on newly built DBs.
            from document_database import install

            install(connection)
            if limit is None:
                from database_lifecycle import publish

                published = publish(db_path)
                print(
                    f"Đã công bố chỉ mục {published['version_id']} với "
                    f"{published['masks']} mask và {published['snapshots']} bản chụp vector"
                )
    finally:
        connection.close()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features.sqlite"))
    parser.add_argument("--limit", type=int, help="Chỉ nạp n ảnh đầu tiên theo id để kiểm tra")
    parser.add_argument("--refresh", action="store_true", help="Tính lại ảnh đã lưu kết cấu")
    parser.add_argument("--version", choices=tuple(BASE_SIGNATURES), default="v1")
    args = parser.parse_args()
    main(args.folder, args.db, args.limit, args.refresh, args.version)
