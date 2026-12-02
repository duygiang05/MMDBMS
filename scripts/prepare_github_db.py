"""Back up and sanitize the v3 SQLite file before committing it to GitHub.

The gallery, published vectors, masks, and aggregate evaluations are retained.
Search history is local because its archived query images are Git-ignored.
"""

import argparse
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_GALLERY_SIZE = 1000
GALLERY_TABLES = ("images", "features", "gallery_masks")


def validate(connection: sqlite3.Connection) -> None:
    """Refuse to replace a database with the wrong version or incomplete gallery."""
    settings = dict(connection.execute("SELECT key,value FROM configuration"))
    if settings.get("feature_version") != "v3":
        raise ValueError("Chỉ chuẩn bị phát hành CSDL v3")
    for table in GALLERY_TABLES:
        count = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if count != EXPECTED_GALLERY_SIZE:
            raise ValueError(f"Bảng {table} có {count} hàng, cần {EXPECTED_GALLERY_SIZE}")
    active = connection.execute("""
        SELECT version_id,image_count,feature_count,mask_count,total_dimensions
        FROM index_versions WHERE active=1
    """).fetchall()
    if len(active) != 1 or active[0][1:] != (1000, 1000, 1000, 2001):
        raise ValueError("Cần đúng một chỉ mục v3 hoạt động với 1.000 ảnh và 2.001 chiều")
    entries = connection.execute(
        "SELECT COUNT(*) FROM index_entries WHERE version_id=?", (active[0][0],)
    ).fetchone()[0]
    if entries != EXPECTED_GALLERY_SIZE:
        raise ValueError(f"Chỉ mục v3 hoạt động có {entries} vector, cần 1.000")
    if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
        raise ValueError("CSDL không qua SQLite integrity_check")
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("CSDL có khóa ngoại không hợp lệ")


def backup(source: Path, target: Path) -> None:
    """Use SQLite's backup API so a live WAL database is copied consistently."""
    with closing(sqlite3.connect(source)) as original, closing(sqlite3.connect(target)) as copy:
        original.backup(copy)


def prepare(db_path: Path, backup_dir: Path) -> Path:
    db_path = db_path.resolve()
    if not db_path.is_file() or not (db_path.parent / "images").is_dir():
        raise ValueError("Cần DB v3 cạnh thư mục data/images")
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    private_backup = backup_dir / f"fish_features_v3_private_{stamp}_{uuid.uuid4().hex[:8]}.sqlite"
    temporary = db_path.with_name(f".{db_path.stem}.{uuid.uuid4().hex}.tmp.sqlite")

    with closing(sqlite3.connect(db_path)) as source:
        source.execute("PRAGMA foreign_keys=ON")
        validate(source)
    backup(db_path, private_backup)
    try:
        backup(db_path, temporary)
        with closing(sqlite3.connect(temporary)) as release:
            release.execute("PRAGMA foreign_keys=ON")
            with release:
                release.execute("DELETE FROM retrieval_history")
                release.execute("UPDATE configuration SET value='images' WHERE key='image_folder'")
            release.execute("VACUUM")
            validate(release)
            for table in ("retrieval_history", "retrieval_results"):
                if release.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
                    raise ValueError(f"Bản phát hành vẫn còn dữ liệu trong {table}")
        temporary.replace(db_path)
    finally:
        temporary.unlink(missing_ok=True)
    return private_backup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features_v3.sqlite"))
    parser.add_argument("--backup-dir", type=Path, default=Path("outputs/database"))
    args = parser.parse_args()
    backup_path = prepare(args.db, args.backup_dir)
    print(f"Release DB ready; private backup: {backup_path}")


if __name__ == "__main__":
    main()
