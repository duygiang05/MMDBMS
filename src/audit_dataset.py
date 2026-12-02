"""Kiểm tra bộ 1.000 ảnh cá trước khi trích rút đặc trưng.

Chạy: python src/audit_dataset.py "đường_dẫn_đến_thư_mục_ảnh"
Chỉ đọc ảnh; ghi bảng kiểm tra ra CSV ở thư mục hiện hành.
"""

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

EXPECTED_SIZE = (640, 320)
EXPECTED_COUNT = 1000
SPECIES_NAME = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)


def audit(folder: Path, csv_path: Path) -> int:
    if not folder.is_dir():
        print(f"Không tìm thấy thư mục ảnh: {folder}")
        return 2

    files = sorted(p for p in folder.iterdir() if p.is_file())
    images = [p for p in files if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}]
    non_images = [p.name for p in files if p not in images]
    rows = []
    seen_hashes = {}

    for path in images:
        problems = []
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.suffix.lower() != ".png":
            problems.append("không phải PNG")
        # Giữ tên gốc: tên species_<id>_<loài>_<số> chứa nhãn hữu ích.
        match = SPECIES_NAME.fullmatch(path.stem)
        species_id = match.group(1) if match else ""
        species_name = match.group(2) if match else ""
        source_number = match.group(3) if match else ""
        if digest in seen_hashes:
            problems.append(f"trùng byte với {seen_hashes[digest]}")
        else:
            seen_hashes[digest] = path.name

        size = ""
        mode = ""
        fmt = ""
        try:
            with Image.open(path) as im:
                fmt, size, mode = im.format, f"{im.width}x{im.height}", im.mode
                im.load()  # Giải mã toàn bộ để phát hiện file bị lỗi.
                if fmt != "PNG":
                    problems.append(f"định dạng thực tế: {fmt}")
                if im.size != EXPECTED_SIZE:
                    problems.append(f"kích thước: {size}")
                if mode != "RGB":
                    problems.append(f"chế độ màu: {mode}")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            problems.append(f"không đọc được ảnh: {type(exc).__name__}")

        rows.append(
            {
                "file": path.name,
                "size": size,
                "mode": mode,
                "format": fmt,
                "sha256": digest,
                "species_id": species_id,
                "species_name": species_name,
                "source_number": source_number,
                "status": "OK" if not problems else "REVIEW",
                "problems": "; ".join(problems),
            }
        )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "file",
                "size",
                "mode",
                "format",
                "sha256",
                "species_id",
                "species_name",
                "source_number",
                "status",
                "problems",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["status"] for row in rows)
    print(f"Thư mục: {folder.resolve()}")
    print(f"Số file ảnh: {len(images)} / tối thiểu {EXPECTED_COUNT}")
    print(f"Hợp lệ theo định dạng: {counts['OK']} | Cần xem lại: {counts['REVIEW']}")
    species_rows = [row for row in rows if row["species_id"]]
    print(f"Tên theo mẫu species_<id>_<tên_loài>_<số>: {len(species_rows)}")
    print(
        f"Số nhãn loài khác nhau đọc từ tên: {len({(r['species_id'], r['species_name']) for r in species_rows})}"
    )
    print(f"Tên khác mẫu này: {len(rows) - len(species_rows)} (không tính là lỗi ảnh)")
    print(
        f"File khác trong thư mục: {len(non_images)}; ví dụ: {', '.join(non_images[:10]) or 'không'}"
    )
    print(f"Chi tiết: {csv_path.resolve()}")
    print(
        "Lưu ý: chương trình chưa xác nhận mỗi ảnh chỉ có một cá, nền trắng và đầu hướng trái; cần xem mẫu bằng mắt."
    )
    return 0 if len(images) >= EXPECTED_COUNT and counts["REVIEW"] == 0 else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Thư mục chứa các ảnh cá")
    parser.add_argument(
        "--csv", type=Path, default=Path("outputs/audits/data_audit.csv"), help="File CSV kết quả"
    )
    args = parser.parse_args()
    raise SystemExit(audit(args.folder, args.csv))
