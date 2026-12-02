"""Back up v3, remove stored species labels, and preserve every feature and result."""

import argparse
import hashlib
import json
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from build_database import V3_CORE_SCHEMA
from document_database import COLUMNS, install, summary, validate_version

REMOVED_TABLES = ("feature_groups", "column_dictionary", "ranking_profiles")
PRESERVED_TABLES = (
    "configuration",
    "features",
    "gallery_masks",
    "index_versions",
    "index_entries",
    "evaluation_runs",
)
SPECIES_TRIGGERS = (
    "trg_images_species_insert",
    "trg_images_species_update",
    "trg_images_species_after_insert",
    "trg_images_species_after_update",
    "trg_species_protect_update",
    "trg_species_protect_delete",
)


def table_digest(connection: sqlite3.Connection, table: str) -> tuple[int, str]:
    digest = hashlib.sha256()
    count = 0
    for row in connection.execute(f'SELECT * FROM "{table}" ORDER BY rowid'):
        count += 1
        for value in row:
            encoded = value if isinstance(value, bytes) else repr(value).encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
    return count, digest.hexdigest()


def normalize_stage(stage: Path) -> dict:
    with closing(sqlite3.connect(stage)) as connection:
        validate_version(connection)
        old_tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "species_id" not in {row[1] for row in connection.execute("PRAGMA table_info(images)")}:
            raise ValueError("Bản sao không có cột phân loại để bỏ")
        before = {table: table_digest(connection, table) for table in PRESERVED_TABLES}
        image_columns = [row[1] for row in connection.execute("PRAGMA table_info(images)")]
        images = [
            dict(zip(image_columns, row))
            for row in connection.execute("SELECT * FROM images ORDER BY id")
        ]
        history_columns = [
            row[1] for row in connection.execute("PRAGMA table_info(retrieval_history)")
        ]
        history = [
            dict(zip(history_columns, row))
            for row in connection.execute("SELECT * FROM retrieval_history ORDER BY query_id")
        ]
        result_columns = [
            row[1] for row in connection.execute("PRAGMA table_info(retrieval_results)")
        ]
        results = [
            dict(zip(result_columns, row))
            for row in connection.execute("SELECT * FROM retrieval_results ORDER BY query_id,rank")
        ]
        connection.execute("PRAGMA foreign_keys=OFF")
        for view in (
            "v_retrieval_top5",
            "v_index_overview",
            "v_species_summary",
            "v_feature_quality",
            "v_fish_dataset",
        ):
            connection.execute(f'DROP VIEW IF EXISTS "{view}"')
        for trigger in SPECIES_TRIGGERS:
            connection.execute(f'DROP TRIGGER IF EXISTS "{trigger}"')
        connection.execute('DROP TABLE "retrieval_results"')
        connection.execute('DROP TABLE "retrieval_history"')
        for table in REMOVED_TABLES:
            if table in old_tables:
                connection.execute(f'DROP TABLE "{table}"')
        if "species" in old_tables:
            connection.execute('DROP TABLE "species"')
        image_ddl = V3_CORE_SCHEMA.split("CREATE TABLE IF NOT EXISTS images (", 1)[1]
        image_ddl = image_ddl.split("\n);", 1)[0]
        connection.execute("CREATE TABLE images_new (" + image_ddl + "\n)")
        new_image_keys = tuple(
            key for key in image_columns if key not in ("species_id", "species_name")
        )
        connection.executemany(
            f"INSERT INTO images_new({','.join(new_image_keys)}) "
            f"VALUES({','.join('?' for _ in new_image_keys)})",
            [tuple(row[key] for key in new_image_keys) for row in images],
        )
        connection.execute('DROP TABLE "images"')
        connection.execute("ALTER TABLE images_new RENAME TO images")
        connection.commit()
        install(connection)
        history_keys = (
            "query_id",
            "version_id",
            "weighting_mode",
            "query_filename",
            "query_sha256",
            "query_path",
            "query_vector_json",
            "query_vector_sha256",
            "preprocessing_mode",
            "preprocessing_json",
            "weights_json",
            "scales_json",
            "execution_ms",
            "created_at",
        )
        result_keys = tuple(result_columns)
        with connection:
            connection.executemany(
                f"INSERT INTO retrieval_history({','.join(history_keys)}) "
                f"VALUES({','.join('?' for _ in history_keys)})",
                [
                    tuple(
                        {
                            **row,
                            "weighting_mode": row.get("weighting_mode")
                            or row.get("profile_id")
                            or "custom",
                            "query_vector_json": row.get("query_vector_json"),
                            "query_vector_sha256": row.get("query_vector_sha256"),
                        }[key]
                        for key in history_keys
                    )
                    for row in history
                ],
            )
            connection.executemany(
                f"INSERT INTO retrieval_results({','.join(result_keys)}) "
                f"VALUES({','.join('?' for _ in result_keys)})",
                [tuple(row[key] for key in result_keys) for row in results],
            )
        if any(table_digest(connection, table) != before[table] for table in PRESERVED_TABLES):
            raise ValueError("Dữ liệu trong bảng giữ lại đã thay đổi")
        restored_images = [
            dict(zip(new_image_keys, row))
            for row in connection.execute(
                f"SELECT {','.join(new_image_keys)} FROM images ORDER BY id"
            )
        ]
        if restored_images != [{key: row[key] for key in new_image_keys} for row in images]:
            raise ValueError("Bản ghi ảnh thay đổi ngoài cột phân loại đã bỏ")
        if connection.execute("SELECT COUNT(*) FROM retrieval_history").fetchone()[0] != len(
            history
        ):
            raise ValueError("Thiếu lịch sử truy vấn sau chuyển đổi")
        if connection.execute("SELECT COUNT(*) FROM retrieval_results").fetchone()[0] != len(
            results
        ):
            raise ValueError("Thiếu kết quả Top 5 sau chuyển đổi")
        restored_results = [
            dict(zip(result_keys, row))
            for row in connection.execute("SELECT * FROM retrieval_results ORDER BY query_id,rank")
        ]
        if restored_results != results:
            raise ValueError("Nội dung Top 5 đã thay đổi sau chuyển đổi")
        restored_history = [
            dict(zip(history_keys, row))
            for row in connection.execute("SELECT * FROM retrieval_history ORDER BY query_id")
        ]
        for original, restored in zip(history, restored_history):
            if any(
                restored[key] != value for key, value in original.items() if key != "profile_id"
            ):
                raise ValueError("Nội dung lịch sử truy vấn đã thay đổi sau chuyển đổi")
        physical_tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if physical_tables != set(COLUMNS):
            raise ValueError("Số bảng sau chuyển đổi không đúng chín bảng")
        if connection.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("Khóa ngoại không hợp lệ sau chuyển đổi")
        if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError("SQLite integrity_check thất bại sau chuyển đổi")
        report = summary(connection)
        connection.execute("VACUUM")
        return report


def migrate(db_path: Path) -> dict:
    db_path = db_path.resolve()
    if not db_path.is_file():
        raise ValueError(f"Không thấy DB v3: {db_path}")
    with closing(sqlite3.connect(db_path)) as connection:
        validate_version(connection)
        image_columns = {row[1] for row in connection.execute("PRAGMA table_info(images)")}
        has_species = connection.execute("""
            SELECT 1 FROM sqlite_master WHERE type='table' AND name='species'
        """).fetchone()
        if "species_id" not in image_columns and not has_species:
            return {"status": "already_normalized", "database": str(db_path), **summary(connection)}
    backup_dir = Path(__file__).resolve().parent.parent / "outputs" / "database"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    backup = backup_dir / f"{db_path.stem}_before_normalize_{stamp}.sqlite"
    stage = backup_dir / f"{db_path.stem}_normalize_stage_{stamp}.sqlite"
    try:
        with (
            closing(sqlite3.connect(db_path)) as source,
            closing(sqlite3.connect(backup)) as destination,
        ):
            source.backup(destination)
        shutil.copy2(backup, stage)
        report = normalize_stage(stage)
        stage.replace(db_path)
    finally:
        if stage.is_file():
            stage.unlink()
    return {
        "status": "normalized",
        "database": str(db_path),
        "backup": str(backup),
        "backup_bytes": backup.stat().st_size,
        "database_bytes": db_path.stat().st_size,
        **report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features_v3.sqlite"))
    args = parser.parse_args()
    print(json.dumps(migrate(args.db), ensure_ascii=False, indent=2))
