"""Tạo bảng 30 ảnh từ 30 loài khác nhau để kiểm tra bộ ảnh bằng mắt.

Chạy: python src/make_contact_sheet.py data/images --output contact_sheet.jpg
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
N_SAMPLES = 30
COLUMNS = 5
IMAGE_SIZE = (260, 130)
CELL_SIZE = (280, 168)


def equally_spaced(items, count):
    if len(items) <= count:
        return items
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def create_sheet(folder: Path, output: Path) -> None:
    if not folder.is_dir():
        raise SystemExit(f"Không tìm thấy thư mục ảnh: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        raise SystemExit("Thư mục không có ảnh PNG")

    groups = defaultdict(list)
    for path in paths:
        match = NAME_RE.fullmatch(path.stem)
        key = (int(match.group(1)), match.group(2)) if match else (0, path.stem)
        groups[key].append(path)

    keys = sorted(groups)
    selected = [groups[key][len(groups[key]) // 2] for key in equally_spaced(keys, N_SAMPLES)]
    rows = (len(selected) + COLUMNS - 1) // COLUMNS
    canvas = Image.new("RGB", (CELL_SIZE[0] * COLUMNS, CELL_SIZE[1] * rows), "#eeeeee")
    draw = ImageDraw.Draw(canvas)

    for index, path in enumerate(selected):
        x = (index % COLUMNS) * CELL_SIZE[0]
        y = (index // COLUMNS) * CELL_SIZE[1]
        with Image.open(path) as source:
            thumb = ImageOps.contain(source.convert("RGB"), IMAGE_SIZE)
        canvas.paste(thumb, (x + (CELL_SIZE[0] - thumb.width) // 2, y + 5))
        match = NAME_RE.fullmatch(path.stem)
        label = (match.group(2).replace("_", " ") if match else path.stem)[:32]
        draw.text((x + 8, y + 137), label, fill="#111111")
        draw.text((x + 8, y + 151), path.name[:38], fill="#555555")

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    print(
        f"Đã tạo {output.resolve()} với {len(selected)} ảnh thuộc {len(selected)} nhóm tên khác nhau."
    )
    print(
        "Xem bằng mắt: mỗi ô một cá, nền trắng, thân ngang, đầu hướng trái, kích thước cá tương đồng."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Thư mục ảnh PNG")
    parser.add_argument("--output", type=Path, default=Path("outputs/audits/contact_sheet.jpg"))
    args = parser.parse_args()
    create_sheet(args.folder, args.output)
