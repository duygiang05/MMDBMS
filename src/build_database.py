"""Trích sáu nhóm nền tảng và lưu vào SQLite riêng cho từng phiên bản.

V2: python src/build_database.py data/images --db data/fish_features_v2.sqlite --version v2
V3: python src/build_database.py data/images --db data/fish_features_v3.sqlite --version v3

Chạy lại sẽ bỏ qua ảnh đã có. Dùng --refresh để trích lại ảnh đã lưu.
"""

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from extract_color_moments import color_moments
from extract_contour_profile import N_SAMPLES, contour_profile
from extract_fourier import COEFFICIENTS, fourier_descriptor
from extract_geometry import geometry_features
from extract_hsv import DIMENSION, H_BINS, S_BINS, V_BINS, hsv_histogram
from extract_spatial_hsv import spatial_histograms
from legacy.spatial_hsv_v2 import BINS as SPATIAL_BINS_V2
from legacy.spatial_hsv_v2 import spatial_histograms_v2
from preview_mask import WHITE_THRESHOLD, segment_fish

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)\.png$", re.IGNORECASE)
FEATURE_SPEC = {
    "segmentation": {
        "background_rgb_at_least": WHITE_THRESHOLD,
        "component": "largest_8_connected",
        "fill_holes": True,
    },
    "hsv": {
        "bins": [H_BINS, S_BINS, V_BINS],
        "dimension": DIMENSION,
        "masked": True,
        "normalized": "L1",
    },
    "color_moments": {"space": "RGB/255", "order": "mean,std,cuberoot_signed_m3", "dimension": 9},
    "spatial_hsv": {"grid": [3, 2], "order": "R1-R3_top_R4-R6_bottom", "dimension": 6 * DIMENSION},
    "geometry": {"order": "aspect_ratio,solidity,extent", "dimension": 3},
    "contour_profile": {"points": N_SAMPLES, "dimension": N_SAMPLES, "normalize": "mean_radius"},
    "fourier": {
        "coefficients": list(COEFFICIENTS),
        "reference": "abs_F1",
        "dimension": len(COEFFICIENTS),
    },
}
SIGNATURE = json.dumps(FEATURE_SPEC, sort_keys=True, separators=(",", ":"))
V2_FEATURE_SPEC = {
    **FEATURE_SPEC,
    "spatial_hsv": {
        "grid": [3, 2],
        "order": "R1-R3_top_R4-R6_bottom",
        "bins": list(SPATIAL_BINS_V2),
        "dimension": 288,
        "masked": True,
        "normalized": "L1_nonempty_zero_empty",
    },
}
V2_SIGNATURE = json.dumps(V2_FEATURE_SPEC, sort_keys=True, separators=(",", ":"))
# V3 extracts the same six base groups as v1. The variant tag prevents a v3
# database from being mistaken for v1 before its regional GLCM is backfilled.
V3_FEATURE_SPEC = {**FEATURE_SPEC, "variant": "v3_spatial_v1_glcm_v2"}
V3_SIGNATURE = json.dumps(V3_FEATURE_SPEC, sort_keys=True, separators=(",", ":"))
BASE_SIGNATURES = {"v1": SIGNATURE, "v2": V2_SIGNATURE, "v3": V3_SIGNATURE}


def check_db_target(db_path: Path, version: str) -> None:
    if version not in BASE_SIGNATURES:
        raise ValueError(f"Phiên bản đặc trưng không hợp lệ: {version}")
    protected = {
        "v1": Path("data/fish_features.sqlite"),
        "v2": Path("data/fish_features_v2.sqlite"),
        "v3": Path("data/fish_features_v3.sqlite"),
    }
    for owner, path in protected.items():
        if owner != version and db_path.resolve() == path.resolve():
            raise ValueError(f"Không ghi {version} vào DB {owner}: {path}")


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS configuration (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE,
    species_id INTEGER NOT NULL,
    species_name TEXT NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    mask_area INTEGER NOT NULL,
    bbox_x0 INTEGER NOT NULL,
    bbox_y0 INTEGER NOT NULL,
    bbox_x1 INTEGER NOT NULL,
    bbox_y1 INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_species_id ON images(species_id);
CREATE TABLE IF NOT EXISTS features (
    image_id INTEGER PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    hsv_hist TEXT NOT NULL,
    color_moments TEXT NOT NULL,
    spatial_hsv TEXT NOT NULL,
    region_pixel_counts TEXT NOT NULL,
    aspect_ratio REAL NOT NULL,
    solidity REAL NOT NULL,
    extent REAL NOT NULL,
    hull_area INTEGER NOT NULL,
    contour_profile TEXT NOT NULL,
    fourier_descriptor TEXT NOT NULL,
    f1_abs REAL NOT NULL
);
"""
V3_CORE_SCHEMA = (Path(__file__).with_name("schema_v3_core.sql")).read_text(encoding="utf-8")


def resolve_registered_image_folder(connection: sqlite3.Connection, value: str) -> Path:
    """Resolve a gallery path stored relative to its SQLite file or as an old absolute path."""
    configured = Path(value)
    if configured.is_absolute():
        return configured.resolve()
    database_file = connection.execute("PRAGMA database_list").fetchone()[2]
    if not database_file:
        raise ValueError("CSDL trong bộ nhớ không thể dùng đường dẫn ảnh tương đối")
    return (Path(database_file).resolve().parent / configured).resolve()


def initialize(connection: sqlite3.Connection, folder: Path, version: str = "v1") -> None:
    if version not in BASE_SIGNATURES:
        raise ValueError(f"Phiên bản đặc trưng không hợp lệ: {version}")
    connection.executescript(V3_CORE_SCHEMA if version == "v3" else SCHEMA)
    signature = BASE_SIGNATURES[version]
    stored = connection.execute(
        "SELECT value FROM configuration WHERE key='feature_spec'"
    ).fetchone()
    if stored is not None and stored[0] != signature:
        raise ValueError("Cấu hình trích xuất khác CSDL cũ; hãy chọn DB mới hoặc đồng bộ cấu hình")
    connection.execute(
        "INSERT OR IGNORE INTO configuration(key,value) VALUES('feature_spec',?)", (signature,)
    )
    if version in ("v2", "v3"):
        connection.execute(
            "INSERT OR IGNORE INTO configuration(key,value) VALUES('feature_version',?)", (version,)
        )
        stored_version = connection.execute(
            "SELECT value FROM configuration WHERE key='feature_version'"
        ).fetchone()[0]
        if stored_version != version:
            raise ValueError(f"DB là {stored_version}, mã đang chạy {version}")
    stored_folder = connection.execute(
        "SELECT value FROM configuration WHERE key='image_folder'"
    ).fetchone()
    actual_folder = folder.resolve()
    if (
        stored_folder is not None
        and resolve_registered_image_folder(connection, stored_folder[0]) != actual_folder
    ):
        raise ValueError(f"CSDL đang trỏ tới {stored_folder[0]}, không phải {actual_folder}")
    database_file = connection.execute("PRAGMA database_list").fetchone()[2]
    portable_folder = (
        version == "v3"
        and database_file
        and (actual_folder == Path(database_file).resolve().parent / "images")
    )
    folder_setting = "images" if portable_folder else str(actual_folder)
    connection.execute(
        "INSERT OR IGNORE INTO configuration(key,value) VALUES('image_folder',?)", (folder_setting,)
    )
    connection.commit()


def encode(values: np.ndarray | list[int]) -> str:
    if isinstance(values, np.ndarray):
        if not np.isfinite(values).all():
            raise ValueError("Vector chứa NaN hoặc giá trị vô cực")
        values = values.tolist()
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


def process_image(path: Path, version: str = "v1"):
    if version not in BASE_SIGNATURES:
        raise ValueError(f"Phiên bản đặc trưng không hợp lệ: {version}")
    species_id = species_name = None
    if version != "v3":
        match = NAME_RE.fullmatch(path.name)
        if not match:
            raise ValueError(f"Tên không đúng mẫu species_<id>_<loài>_<số>.png: {path.name}")
        species_id = int(match.group(1))
        species_name = match.group(2).replace("_", " ")

    with Image.open(path) as source:
        image = source.convert("RGB")
    if image.size != (640, 320):
        raise ValueError(f"Ảnh {path.name}: cần 640x320, nhận {image.size}")
    mask, bbox, _ = segment_fish(image)
    hist = hsv_histogram(image, mask)
    moments = color_moments(image, mask)
    spatial, counts = (
        spatial_histograms_v2(image, mask, bbox)
        if version == "v2"
        else spatial_histograms(image, mask, bbox)
    )
    _, _, area, hull_area, ar, solidity, extent = geometry_features(mask, bbox)
    _, _, _, profile, sampled = contour_profile(mask)
    fourier, reference, _ = fourier_descriptor(sampled)

    spatial_dim = 48 if version == "v2" else 192
    if (
        hist.shape != (192,)
        or moments.shape != (9,)
        or spatial.shape != (6, spatial_dim)
        or profile.shape != (256,)
        or fourier.shape != (10,)
        or not np.isclose(hist.sum(), 1)
        or not np.allclose(spatial.sum(axis=1), np.asarray(counts) > 0)
        or sum(counts) != area
    ):
        raise ValueError(f"Vector/diện tích không nhất quán: {path.name}")
    image_fields = (path.name, species_id, species_name, image.width, image.height, area, *bbox)
    feature_fields = (
        encode(hist),
        encode(moments),
        encode(spatial.reshape(-1)),
        encode(counts),
        float(ar),
        float(solidity),
        float(extent),
        hull_area,
        encode(profile),
        encode(fourier),
        reference,
    )
    return image_fields, feature_fields


def add_image(
    connection: sqlite3.Connection, path: Path, refresh: bool, version: str = "v1"
) -> str:
    row = connection.execute("SELECT id FROM images WHERE filename=?", (path.name,)).fetchone()
    if row is not None and not refresh:
        return "skipped"

    image_fields, feature_fields = process_image(path, version)
    with connection:
        if version == "v3":
            v3_fields = (image_fields[0], *image_fields[3:])
            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO images(filename,width,height,mask_area,
                                       bbox_x0,bbox_y0,bbox_x1,bbox_y1)
                    VALUES(?,?,?,?,?,?,?,?)
                """,
                    v3_fields,
                )
                image_id = cursor.lastrowid
            else:
                image_id = row[0]
                connection.execute(
                    """
                    UPDATE images SET filename=?,width=?,height=?,mask_area=?,
                                      bbox_x0=?,bbox_y0=?,bbox_x1=?,bbox_y1=? WHERE id=?
                """,
                    (*v3_fields, image_id),
                )
        elif row is None:
            cursor = connection.execute(
                """
                INSERT INTO images(filename,species_id,species_name,width,height,mask_area,
                                   bbox_x0,bbox_y0,bbox_x1,bbox_y1)
                VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
                image_fields,
            )
            image_id = cursor.lastrowid
        else:
            image_id = row[0]
            connection.execute(
                """
                UPDATE images SET filename=?,species_id=?,species_name=?,width=?,height=?,
                       mask_area=?,bbox_x0=?,bbox_y0=?,bbox_x1=?,bbox_y1=? WHERE id=?
            """,
                image_fields + (image_id,),
            )
        connection.execute(
            """
            INSERT INTO features(image_id,hsv_hist,color_moments,spatial_hsv,
                region_pixel_counts,aspect_ratio,solidity,extent,hull_area,
                contour_profile,fourier_descriptor,f1_abs)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(image_id) DO UPDATE SET
                hsv_hist=excluded.hsv_hist,
                color_moments=excluded.color_moments,
                spatial_hsv=excluded.spatial_hsv,
                region_pixel_counts=excluded.region_pixel_counts,
                aspect_ratio=excluded.aspect_ratio,
                solidity=excluded.solidity,
                extent=excluded.extent,
                hull_area=excluded.hull_area,
                contour_profile=excluded.contour_profile,
                fourier_descriptor=excluded.fourier_descriptor,
                f1_abs=excluded.f1_abs
        """,
            (image_id, *feature_fields),
        )
    return "updated" if row is not None else "added"


def main(
    folder: Path, db_path: Path, species_ids: list[int] | None, refresh: bool, version: str = "v1"
) -> None:
    check_db_target(db_path, version)
    if not folder.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục ảnh: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if species_ids:
        selected = set(species_ids)
        by_species: dict[int, list[Path]] = {}
        for path in paths:
            match = NAME_RE.fullmatch(path.name)
            if match:
                by_species.setdefault(int(match.group(1)), []).append(path)
        missing = selected - set(by_species)
        if missing:
            raise SystemExit(f"Không tìm thấy mã loài: {sorted(missing)}")
        paths = [by_species[s][len(by_species[s]) // 2] for s in species_ids]
    if not paths:
        raise SystemExit("Không có ảnh PNG để xử lý")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    try:
        initialize(connection, folder, version)
        counts = {"added": 0, "updated": 0, "skipped": 0, "errors": 0}
        for index, path in enumerate(paths, 1):
            try:
                outcome = add_image(connection, path, refresh, version)
                counts[outcome] += 1
            except (ValueError, OSError, sqlite3.Error) as exc:
                counts["errors"] += 1
                print(f"LỖI {path.name}: {exc}")
            if index % 50 == 0 or index == len(paths):
                print(
                    f"Tiến độ {index}/{len(paths)} | thêm={counts['added']} "
                    f"cập nhật={counts['updated']} bỏ qua={counts['skipped']} "
                    f"lỗi={counts['errors']}"
                )

        images, features = connection.execute("""
            SELECT (SELECT count(*) FROM images), (SELECT count(*) FROM features)
        """).fetchone()
        if version == "v3":
            print(f"CSDL: {db_path.resolve()}\nSố ảnh={images}, số vector={features}")
        else:
            species = connection.execute(
                "SELECT count(DISTINCT species_id) FROM images"
            ).fetchone()[0]
            print(
                f"CSDL: {db_path.resolve()}\nSố ảnh={images}, số vector={features}, số loài={species}"
            )
        for image_id, name, ar, solidity, extent in connection.execute("""
            SELECT i.id,i.filename,f.aspect_ratio,f.solidity,f.extent
            FROM images i JOIN features f ON i.id=f.image_id ORDER BY i.id LIMIT 5
        """):
            print(
                f"  id={image_id}: {name} | AR={ar:.4f}, Solidity={solidity:.4f}, Extent={extent:.4f}"
            )
        if counts["errors"]:
            raise SystemExit(f"Còn {counts['errors']} ảnh lỗi; xem danh sách LỖI ở trên")
    finally:
        connection.close()


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features.sqlite"))
    parser.add_argument(
        "--species", type=int, nargs="+", help="Chọn một ảnh giữa nhóm mỗi mã loài để thử"
    )
    parser.add_argument("--refresh", action="store_true", help="Trích lại ảnh đã có trong DB")
    parser.add_argument("--version", choices=tuple(BASE_SIGNATURES), default="v1")
    args = parser.parse_args()
    main(args.folder, args.db, args.species, args.refresh, args.version)
