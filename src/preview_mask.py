"""Bước 2: xem mặt nạ tách cá trên vài loài trước khi xử lý 1.000 ảnh.

Chạy: python src/preview_mask.py data/images --species 3 22 105 320 368
"""

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage

WHITE_THRESHOLD = 245
NAME_RE = re.compile(r"^species_(\d+)_(.+)_(\d+)$", re.IGNORECASE)
THUMB_SIZE = (320, 160)
CELL_SIZE = (340, 195)


def segment_fish(image: Image.Image):
    """Trả mask bool, bbox nửa mở (x0,y0,x1,y1), tỷ lệ vùng bị loại.

    Pixel được xem là nền khi cả ba kênh RGB >= 245. Chỉ giữ thành phần
    liên thông lớn nhất, rồi lấp lỗ kín. Không co/mở để giữ vây mỏng.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    foreground = np.any(rgb < WHITE_THRESHOLD, axis=2)
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        raise ValueError("Không tìm thấy cá (không có pixel khác nền trắng)")
    areas = np.bincount(labels.ravel())
    areas[0] = 0  # Nhãn 0 là nền.
    largest = int(np.argmax(areas))
    kept = labels == largest
    rejected_fraction = float((foreground.sum() - kept.sum()) / max(foreground.sum(), 1))
    mask = ndimage.binary_fill_holes(kept)
    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return mask, bbox, rejected_fraction


def draw_preview(image: Image.Image, mask: np.ndarray, bbox):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    edge = mask & ~ndimage.binary_erosion(mask)
    rgb[edge] = [255, 0, 0]
    overlay = Image.fromarray(rgb)
    draw = ImageDraw.Draw(overlay)
    draw.rectangle((bbox[0], bbox[1], bbox[2] - 1, bbox[3] - 1), outline="blue", width=2)
    binary = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").convert("RGB")
    return [image.convert("RGB"), binary, overlay]


def make_preview(folder: Path, species_ids: list[int], output: Path):
    if not folder.is_dir():
        raise SystemExit(f"Không thấy thư mục: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    by_species = {}
    for path in paths:
        match = NAME_RE.fullmatch(path.stem)
        if match:
            by_species.setdefault(int(match.group(1)), []).append(path)

    selected = []
    for species_id in species_ids:
        group = by_species.get(species_id, [])
        if group:
            selected.append(group[len(group) // 2])
        else:
            print(f"Không có ảnh cho mã loài {species_id}; bỏ qua.")
    if not selected:
        raise SystemExit("Không tìm được ảnh theo các mã loài đã chọn")

    canvas = Image.new("RGB", (CELL_SIZE[0] * 3, CELL_SIZE[1] * len(selected)), "#eeeeee")
    label = ImageDraw.Draw(canvas)
    label.text((10, 5), "Goc", fill="black")
    label.text((CELL_SIZE[0] + 10, 5), "Mask: trang = ca", fill="black")
    label.text((CELL_SIZE[0] * 2 + 10, 5), "Vien do, box xanh", fill="black")

    for row, path in enumerate(selected):
        with Image.open(path) as source:
            image = source.convert("RGB")
        try:
            mask, bbox, rejected = segment_fish(image)
        except ValueError as exc:
            print(f"{path.name}: {exc}")
            continue
        panels = draw_preview(image, mask, bbox)
        y = row * CELL_SIZE[1] + 22
        for col, panel in enumerate(panels):
            thumb = ImageOps.contain(panel, THUMB_SIZE)
            x = col * CELL_SIZE[0] + (CELL_SIZE[0] - thumb.width) // 2
            canvas.paste(thumb, (x, y))
        area = int(mask.sum())
        fraction = area / (image.width * image.height)
        description = (
            f"{path.name[:62]} | A={area} ({fraction:.1%}), bbox={bbox}, bo qua={rejected:.1%}"
        )
        label.text((8, y + THUMB_SIZE[1] + 2), description[:125], fill="black")
        print(description)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)
    print(f"Da luu anh xem truoc: {output.resolve()}")
    print("Hay kiem tra vay, duoi, ca trang va nen trong cot mask/duong vien.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--species", type=int, nargs="+", default=[3, 22, 105, 320, 368])
    parser.add_argument("--output", type=Path, default=Path("outputs/audits/mask_preview.jpg"))
    args = parser.parse_args()
    make_preview(args.folder, args.species, args.output)
