"""Publish a reproducible v3 gallery, store masks, and audit retrieval runs."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import uuid
from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from document_database import install
from preview_mask import segment_fish
from search_fish import GROUPS, read_index

VECTOR_DIMS = (192, 9, 1152, 3, 256, 10, 320, 59)
MASK_METHOD = "white_threshold_245_largest_fill"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_query_path(db_path: Path, stored_path: str) -> Path:
    path = Path(stored_path)
    if path.is_absolute():
        return path
    beside_db = db_path.resolve().parent / path
    if beside_db.is_file():
        return beside_db
    # Early CLI records used paths relative to the project working directory.
    return Path(__file__).resolve().parent.parent / path


def archive_query(
    db_path: Path, query_path: Path, expected_sha: str | None = None
) -> tuple[str, str]:
    """Keep an unchanged copy of the input beside the DB using a relative path."""
    if not query_path.is_file():
        raise ValueError(f"Không tìm thấy ảnh truy vấn để lưu lịch sử: {query_path}")
    image_sha = sha256_file(query_path)
    if expected_sha is not None and image_sha != expected_sha:
        raise ValueError(f"Ảnh truy vấn đã thay đổi kể từ khi ghi lịch sử: {query_path}")
    with Image.open(query_path) as source:
        suffix = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "WEBP": ".webp",
            "BMP": ".bmp",
            "TIFF": ".tif",
        }.get(source.format, ".img")
    relative = Path("query_history") / f"{image_sha}{suffix}"
    destination = db_path.resolve().parent / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(destination) != image_sha:
            raise ValueError(f"Bản lưu ảnh truy vấn sai mã băm: {destination}")
    else:
        temporary = destination.with_name(destination.name + f".{uuid.uuid4().hex}.tmp")
        try:
            shutil.copyfile(query_path, temporary)
            if sha256_file(temporary) != image_sha:
                raise ValueError(f"Không sao chép nguyên vẹn ảnh truy vấn: {query_path}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return relative.as_posix(), image_sha


def archive_history(db_path: Path) -> dict:
    """Migrate legacy absolute paths to retained, portable query images."""
    updated, missing = 0, []
    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute("""
            SELECT query_id,query_path,query_sha256 FROM retrieval_history ORDER BY query_id
        """).fetchall()
        with connection:
            for query_id, stored_path, expected_sha in rows:
                source = resolve_query_path(db_path, stored_path)
                if not source.is_file():
                    missing.append(query_id)
                    continue
                relative, _ = archive_query(db_path, source, expected_sha)
                if stored_path != relative:
                    connection.execute(
                        """
                        UPDATE retrieval_history SET query_path=? WHERE query_id=?
                    """,
                        (relative, query_id),
                    )
                    updated += 1
    return {
        "history_rows": len(rows),
        "archived_or_verified": len(rows) - len(missing),
        "paths_updated": updated,
        "missing_query_ids": missing,
    }


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def active_version(connection: sqlite3.Connection) -> str:
    row = connection.execute("SELECT version_id FROM index_versions WHERE active=1").fetchone()
    if row is None:
        raise ValueError(
            "DB v3 chưa có bản chỉ mục hoạt động; chạy database_lifecycle.py --publish"
        )
    return row[0]


def _vector(row) -> str:
    (hsv, moments, spatial, ar, solidity, extent, profile, fourier, glcm, lbp) = row
    groups = (
        json.loads(hsv),
        json.loads(moments),
        json.loads(spatial),
        [ar, solidity, extent],
        json.loads(profile),
        json.loads(fourier),
        json.loads(glcm),
        json.loads(lbp),
    )
    if any(len(group) != dimension for group, dimension in zip(groups, VECTOR_DIMS)):
        raise ValueError("Vector ảnh kho không đúng tám số chiều của v3")
    vector = [float(value) for group in groups for value in group]
    if len(vector) != 2001 or not np.isfinite(vector).all():
        raise ValueError("Bản chụp vector chứa NaN/Inf hoặc sai chiều")
    return canonical_json(vector)


def publish(db_path: Path) -> dict:
    """Validate every gallery file, persist masks, then publish a frozen index."""
    if not db_path.is_file():
        raise ValueError(f"Chưa có CSDL v3: {db_path}")
    images, _, folder = read_index(db_path, "v3")
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        install(connection)
        if connection.execute(
            "SELECT COUNT(*) FROM v_feature_quality WHERE complete_v3=0"
        ).fetchone()[0]:
            raise ValueError("CSDL có vector thiếu chiều; không công bố chỉ mục")
        rows = connection.execute("""
            SELECT i.id,i.filename,i.mask_area,i.bbox_x0,i.bbox_y0,i.bbox_x1,i.bbox_y1,
                   f.hsv_hist,f.color_moments,f.spatial_hsv,f.aspect_ratio,f.solidity,
                   f.extent,f.contour_profile,f.fourier_descriptor,f.glcm,f.uniform_lbp
            FROM images i JOIN features f ON f.image_id=i.id ORDER BY i.id
        """).fetchall()
        if len(rows) != len(images):
            raise ValueError("Thiếu bản ghi features cho ảnh kho")
        records = []
        with connection:
            for row in rows:
                image_id, filename, area, x0, y0, x1, y1 = row[:7]
                path = folder / filename
                if not path.is_file():
                    raise ValueError(f"Thiếu ảnh kho: {path}")
                image_sha = sha256_file(path)
                old = connection.execute(
                    """
                    SELECT image_sha256,mask_sha256,mask_area,mask_png
                    FROM gallery_masks WHERE image_id=?
                """,
                    (image_id,),
                ).fetchone()
                if old is not None and old[0] == image_sha and old[2] == area:
                    if hashlib.sha256(old[3]).hexdigest() != old[1]:
                        raise ValueError(f"Mask lưu bị sai mã băm: {filename}")
                    mask_sha = old[1]
                else:
                    if old is not None and old[0] != image_sha:
                        raise ValueError(
                            f"Ảnh kho đã thay đổi sau khi trích đặc trưng: {filename}; "
                            "hãy build/refresh đặc trưng trước"
                        )
                    with Image.open(path) as source:
                        mask, bbox, _ = segment_fish(source.convert("RGB"))
                    if int(mask.sum()) != area or bbox != (x0, y0, x1, y1):
                        raise ValueError(f"Mask hiện tại khác số đo trong DB: {filename}")
                    buffer = BytesIO()
                    Image.fromarray((mask.astype(np.uint8) * 255)).save(buffer, format="PNG")
                    mask_png = buffer.getvalue()
                    mask_sha = hashlib.sha256(mask_png).hexdigest()
                    connection.execute(
                        """
                        INSERT INTO gallery_masks(image_id,mask_png,image_sha256,mask_sha256,
                                                  mask_area,method)
                        VALUES(?,?,?,?,?,?)
                        ON CONFLICT(image_id) DO UPDATE SET mask_png=excluded.mask_png,
                            image_sha256=excluded.image_sha256,mask_sha256=excluded.mask_sha256,
                            mask_area=excluded.mask_area,method=excluded.method,
                            created_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                    """,
                        (image_id, mask_png, image_sha, mask_sha, area, MASK_METHOD),
                    )
                vector_json = _vector(row[7:])
                feature_sha = hashlib.sha256(vector_json.encode("utf-8")).hexdigest()
                records.append((image_id, filename, image_sha, mask_sha, feature_sha, vector_json))
        manifest = hashlib.sha256()
        for image_id, filename, image_sha, mask_sha, feature_sha, _ in records:
            manifest.update(
                canonical_json([image_id, filename, image_sha, mask_sha, feature_sha]).encode(
                    "utf-8"
                )
            )
            manifest.update(b"\n")
        dataset_sha = manifest.hexdigest()
        version_id = "v3-" + dataset_sha[:20]
        settings = dict(connection.execute("SELECT key,value FROM configuration"))
        base_sha = hashlib.sha256(settings["feature_spec"].encode("utf-8")).hexdigest()
        texture_sha = hashlib.sha256(settings["texture_spec"].encode("utf-8")).hexdigest()
        with connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO index_versions
                (version_id,base_signature_sha256,texture_signature_sha256,dataset_sha256,
                 image_count,feature_count,mask_count,total_dimensions,active)
                VALUES(?,?,?,?,?,?,?,?,0)
            """,
                (
                    version_id,
                    base_sha,
                    texture_sha,
                    dataset_sha,
                    len(records),
                    len(records),
                    len(records),
                    2001,
                ),
            )
            existing = connection.execute(
                "SELECT dataset_sha256 FROM index_versions WHERE version_id=?", (version_id,)
            ).fetchone()[0]
            if existing != dataset_sha:
                raise ValueError("Mã phiên bản trùng nhưng mã băm dữ liệu khác")
            connection.executemany(
                """
                INSERT OR IGNORE INTO index_entries
                (version_id,image_id,filename,image_sha256,mask_sha256,feature_sha256,raw_vector)
                VALUES(?,?,?,?,?,?,?)
            """,
                ((version_id, *record) for record in records),
            )
            snapshot_count = connection.execute(
                """
                SELECT COUNT(*) FROM index_entries WHERE version_id=?
            """,
                (version_id,),
            ).fetchone()[0]
            if snapshot_count != len(records):
                raise ValueError("Bản chụp chỉ mục chưa đủ ảnh")
            frozen = connection.execute(
                """
                SELECT image_id,filename,image_sha256,mask_sha256,feature_sha256,raw_vector
                FROM index_entries WHERE version_id=? ORDER BY image_id
            """,
                (version_id,),
            ).fetchall()
            for stored, current in zip(frozen, records):
                if stored[:5] != current[:5] or stored[5] != current[5]:
                    raise ValueError(f"Bản chụp chỉ mục không khớp ảnh ID={current[0]}")
                if hashlib.sha256(stored[5].encode("utf-8")).hexdigest() != stored[4]:
                    raise ValueError(f"Mã băm vector bản chụp sai ở ảnh ID={current[0]}")
            connection.execute("UPDATE index_versions SET active=0 WHERE active=1")
            connection.execute(
                "UPDATE index_versions SET active=1 WHERE version_id=?", (version_id,)
            )
        return {
            "version_id": version_id,
            "images": len(records),
            "masks": len(records),
            "snapshots": snapshot_count,
            "dataset_sha256": dataset_sha,
        }


def audit(db_path: Path) -> dict:
    """Read-only verification of files, stored masks, frozen vectors, and FKs."""
    _, _, folder = read_index(db_path, "v3")
    errors = []
    manifest = hashlib.sha256()
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        version_id = active_version(connection)
        version = connection.execute(
            """
            SELECT image_count,feature_count,mask_count,dataset_sha256
            FROM index_versions WHERE version_id=?
        """,
            (version_id,),
        ).fetchone()
        rows = connection.execute("""
            SELECT i.id,i.filename,i.mask_area,i.bbox_x0,i.bbox_y0,i.bbox_x1,i.bbox_y1,
                   f.hsv_hist,f.color_moments,f.spatial_hsv,f.aspect_ratio,f.solidity,
                   f.extent,f.contour_profile,f.fourier_descriptor,f.glcm,f.uniform_lbp
            FROM images i JOIN features f ON f.image_id=i.id ORDER BY i.id
        """).fetchall()
        for row in rows:
            image_id, filename, area, x0, y0, x1, y1 = row[:7]
            path = folder / filename
            mask_record = connection.execute(
                """
                SELECT mask_png,image_sha256,mask_sha256,mask_area
                FROM gallery_masks WHERE image_id=?
            """,
                (image_id,),
            ).fetchone()
            snapshot = connection.execute(
                """
                SELECT filename,image_sha256,mask_sha256,feature_sha256,raw_vector
                FROM index_entries WHERE version_id=? AND image_id=?
            """,
                (version_id, image_id),
            ).fetchone()
            if not path.is_file() or mask_record is None or snapshot is None:
                errors.append(f"ID {image_id}: thiếu ảnh, mask hoặc bản chụp")
                continue
            image_sha = sha256_file(path)
            mask_png, saved_image_sha, mask_sha, saved_area = mask_record
            if image_sha != saved_image_sha or image_sha != snapshot[1]:
                errors.append(f"ID {image_id}: ảnh nguồn đổi mã băm")
            if hashlib.sha256(mask_png).hexdigest() != mask_sha or mask_sha != snapshot[2]:
                errors.append(f"ID {image_id}: mask đổi mã băm")
            with Image.open(BytesIO(mask_png)) as source:
                mask = np.asarray(source.convert("L")) > 0
            ys, xs = np.nonzero(mask)
            if (
                int(mask.sum()) != area
                or saved_area != area
                or not len(xs)
                or (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                != (x0, y0, x1, y1)
            ):
                errors.append(f"ID {image_id}: mask khác diện tích/hộp bao")
            vector_json = _vector(row[7:])
            feature_sha = hashlib.sha256(vector_json.encode("utf-8")).hexdigest()
            if snapshot[0] != filename or feature_sha != snapshot[3] or snapshot[4] != vector_json:
                errors.append(f"ID {image_id}: vector hiện hành khác bản chụp")
            manifest.update(
                canonical_json([image_id, filename, image_sha, mask_sha, feature_sha]).encode(
                    "utf-8"
                )
            )
            manifest.update(b"\n")
        if (len(rows), len(rows), len(rows)) != version[:3]:
            errors.append("Số ảnh/vector/mask khác hồ sơ công bố")
        if manifest.hexdigest() != version[3]:
            errors.append("Mã băm tổng tập ảnh khác hồ sơ công bố")
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            errors.append("Khóa ngoại bị lỗi")
        integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
        if integrity != "ok":
            errors.append(f"SQLite integrity_check: {integrity}")
        query_rows = connection.execute("""
            SELECT query_id,query_path,query_sha256,query_vector_json,query_vector_sha256
            FROM retrieval_history ORDER BY query_id
        """).fetchall()
        captured_vectors = 0
        for query_id, stored_path, expected_sha, vector_json, vector_sha in query_rows:
            if vector_json is not None:
                captured_vectors += 1
                try:
                    values = np.asarray(json.loads(vector_json), dtype=np.float64)
                    valid_vector = (
                        values.shape == (2001,)
                        and np.isfinite(values).all()
                        and hashlib.sha256(vector_json.encode("utf-8")).hexdigest() == vector_sha
                    )
                except (TypeError, ValueError):
                    valid_vector = False
                if not valid_vector:
                    errors.append(f"Truy vấn {query_id}: vector truy vấn hoặc SHA-256 không hợp lệ")
            elif vector_sha is not None:
                errors.append(f"Truy vấn {query_id}: thiếu vector nhưng còn mã băm")
            source = resolve_query_path(db_path, stored_path)
            if Path(stored_path).is_absolute() or not source.is_file():
                errors.append(f"Truy vấn {query_id}: thiếu bản lưu ảnh tương đối")
            elif sha256_file(source) != expected_sha:
                errors.append(f"Truy vấn {query_id}: ảnh lưu sai SHA-256")
            top_five = connection.execute(
                """
                SELECT rank,total_distance,contributions_json FROM retrieval_results
                WHERE query_id=? ORDER BY rank
            """,
                (query_id,),
            ).fetchall()
            if [item[0] for item in top_five] != [1, 2, 3, 4, 5]:
                errors.append(f"Truy vấn {query_id}: lịch sử không đủ Top 5")
            for rank, total, encoded in top_five:
                try:
                    values = json.loads(encoded)
                    valid = (
                        isinstance(values, dict)
                        and set(values) == set(GROUPS)
                        and np.isfinite(list(values.values())).all()
                        and abs(sum(values.values()) - total) <= 1e-6
                    )
                except (TypeError, ValueError):
                    valid = False
                if not valid:
                    errors.append(f"Truy vấn {query_id}, hạng {rank}: khoảng cách nhóm sai")
        return {
            "ok": not errors,
            "version_id": version_id,
            "checked_images": len(rows),
            "stored_masks": connection.execute("SELECT COUNT(*) FROM gallery_masks").fetchone()[0],
            "snapshot_rows": connection.execute(
                """
                    SELECT COUNT(*) FROM index_entries WHERE version_id=?
                """,
                (version_id,),
            ).fetchone()[0],
            "checked_queries": len(query_rows),
            "captured_query_vectors": captured_vectors,
            "legacy_missing_vectors": len(query_rows) - captured_vectors,
            "errors": errors[:20],
            "error_count": len(errors),
        }


def record_query(
    db_path: Path,
    result: dict,
    query_path: Path,
    weighting_mode: str,
    *,
    rmbg_size: int = 1024,
    head_side: str | None = None,
    axis_max_size: int | None = None,
    execution_ms: float | None = None,
) -> int:
    """Append one v3 run and five per-group explanations in one transaction."""
    if not query_path.is_file():
        raise ValueError(f"Không còn ảnh truy vấn để ghi lịch sử: {query_path}")
    from PIL import Image as PILImage

    from normalize_fish import mostly_white_background

    with PILImage.open(query_path) as image:
        mode = "white" if mostly_white_background(np.asarray(image.convert("RGB"))) else "rmbg"
    vectors = result.get("vectors")
    if vectors is None or len(vectors) != len(VECTOR_DIMS):
        raise ValueError("Thiếu tám nhóm vector truy vấn v3 để ghi lịch sử")
    parts = [np.asarray(group, dtype=np.float64) for group in vectors]
    if any(
        part.shape != (dimension,) or not np.isfinite(part).all()
        for part, dimension in zip(parts, VECTOR_DIMS)
    ):
        raise ValueError("Vector truy vấn v3 sai số chiều hoặc chứa NaN/Inf")
    vector_json = canonical_json([float(value) for part in parts for value in part])
    vector_sha = hashlib.sha256(vector_json.encode("utf-8")).hexdigest()
    archived_path, query_sha = archive_query(db_path, query_path)
    processed = result["preview"].parent / "preprocessed"
    context = {
        "rmbg_size": rmbg_size if mode == "rmbg" else None,
        "head_side": head_side,
        "axis_max_size": axis_max_size,
        "feature_mask_path": str(processed / "query_feature_mask.png"),
        "aligned_path": str(processed / "query_aligned.png"),
        "source_mask_path": str(processed / "query_source_mask.png") if mode == "rmbg" else None,
    }
    weights = {group: float(result["weights"][group]) for group in GROUPS}
    scales = {group: float(result["scales"][group]) for group in GROUPS}
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        version_id = active_version(connection)
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO retrieval_history
                (version_id,weighting_mode,query_filename,query_sha256,query_path,
                 query_vector_json,query_vector_sha256,preprocessing_mode,
                 preprocessing_json,weights_json,scales_json,execution_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            """,
                (
                    version_id,
                    weighting_mode,
                    query_path.name,
                    query_sha,
                    archived_path,
                    vector_json,
                    vector_sha,
                    mode,
                    canonical_json(context),
                    canonical_json(weights),
                    canonical_json(scales),
                    execution_ms,
                ),
            )
            query_id = cursor.lastrowid
            for rank, index in enumerate(result["order"][:5], 1):
                raw = {group: float(result["raw"][group][index]) for group in GROUPS}
                normalized = {group: float(result["normalized"][group][index]) for group in GROUPS}
                contributions = {group: weights[group] * normalized[group] for group in GROUPS}
                connection.execute(
                    """
                    INSERT INTO retrieval_results
                    (query_id,rank,image_id,raw_distances_json,normalized_distances_json,
                     contributions_json,total_distance,similarity_percent)
                    VALUES(?,?,?,?,?,?,?,?)
                """,
                    (
                        query_id,
                        rank,
                        result["images"][index][0],
                        canonical_json(raw),
                        canonical_json(normalized),
                        canonical_json(contributions),
                        float(result["total"][index]),
                        float(result["score"][index]),
                    ),
                )
        return query_id


def record_evaluation(
    db_path: Path, stats: dict, query_count: int, csv_path: Path, rule: str
) -> None:
    with closing(sqlite3.connect(db_path)) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        version_id = active_version(connection)
        with connection:
            for method, values in stats.items():
                means = [
                    float(np.mean(values[key]))
                    for key in ("top1", "hit5", "precision5", "recall5", "ap5", "rr5")
                ]
                connection.execute(
                    """
                    INSERT INTO evaluation_runs
                    (version_id,method,query_count,top1,hit_at_5,precision_at_5,
                     recall_at_5,map_at_5,mrr_at_5,csv_path,evaluation_rule)
                    VALUES(?,?,?,?,?,?,?,?,?,?,?)
                """,
                    (version_id, method, query_count, *means, str(csv_path), rule),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features_v3.sqlite"))
    parser.add_argument("--publish", action="store_true", help="Lưu 1.000 mask và công bố chỉ mục")
    parser.add_argument(
        "--audit", action="store_true", help="Kiểm toán chỉ đọc ảnh, mask, vector và khóa ngoại"
    )
    parser.add_argument(
        "--archive-history",
        action="store_true",
        help="Lưu ảnh truy vấn cũ cạnh DB và đổi sang đường dẫn tương đối",
    )
    args = parser.parse_args()
    if sum((args.publish, args.audit, args.archive_history)) > 1:
        parser.error("Chọn một trong --publish, --audit hoặc --archive-history")
    if args.publish:
        print(json.dumps(publish(args.db), ensure_ascii=False, indent=2))
    elif args.audit:
        report = audit(args.db)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["ok"]:
            raise SystemExit(1)
    elif args.archive_history:
        report = archive_history(args.db)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["missing_query_ids"]:
            raise SystemExit(1)
    else:
        with closing(sqlite3.connect(args.db)) as connection:
            print(connection.execute("SELECT * FROM v_index_overview WHERE active=1").fetchone())
