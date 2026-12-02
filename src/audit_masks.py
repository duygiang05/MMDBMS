"""Kiểm tra mặt nạ trên toàn bộ ảnh bằng đúng hàm của preview_mask.py.

Chạy: python src/audit_masks.py data/images --csv mask_audit.csv
"""

import argparse
import csv
import statistics
from pathlib import Path

from PIL import Image

from preview_mask import segment_fish


def audit(folder: Path, output: Path) -> int:
    if not folder.is_dir():
        print(f"Không thấy thư mục: {folder}")
        return 2
    paths = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        print("Không tìm thấy ảnh PNG.")
        return 2

    rows = []
    for path in paths:
        row = {
            "file": path.name,
            "area": "",
            "area_pct": "",
            "bbox": "",
            "bbox_w": "",
            "bbox_h": "",
            "discarded_pct": "",
            "status": "OK",
            "reason": "",
        }
        reasons = []
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            mask, (x0, y0, x1, y1), discarded = segment_fish(image)
            area = int(mask.sum())
            area_pct = area / (image.width * image.height)
            bw, bh = x1 - x0, y1 - y0
            if area_pct < 0.05 or area_pct > 0.60:
                reasons.append("dien tich ca ngoai 5%-60% khung")
            if min(x0, y0, image.width - x1, image.height - y1) < 2:
                reasons.append("mask cham mep anh")
            if bw < 0.20 * image.width or bh < 0.15 * image.height:
                reasons.append("bounding box qua nho")
            if discarded > 0.02:
                reasons.append("bo qua tren 2% pixel khac nen")
            row.update(
                area=area,
                area_pct=f"{area_pct:.5f}",
                bbox=f"{x0},{y0},{x1},{y1}",
                bbox_w=bw,
                bbox_h=bh,
                discarded_pct=f"{discarded:.5f}",
            )
        except (OSError, ValueError) as exc:
            reasons.append(f"khong tach duoc ca: {type(exc).__name__}: {exc}")
        if reasons:
            row["status"] = "REVIEW"
            row["reason"] = "; ".join(reasons)
        rows.append(row)

    areas = [int(r["area"]) for r in rows if r["area"] != ""]
    if areas:
        median = statistics.median(areas)
        for row in rows:
            if row["area"] != "" and (
                int(row["area"]) < 0.5 * median or int(row["area"]) > 1.5 * median
            ):
                row["status"] = "REVIEW"
                row["reason"] += (
                    "; " if row["reason"] else ""
                ) + "dien tich lech hon 50% so voi trung vi"

    output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "file",
        "area",
        "area_pct",
        "bbox",
        "bbox_w",
        "bbox_h",
        "discarded_pct",
        "status",
        "reason",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    flagged = [r for r in rows if r["status"] == "REVIEW"]
    print(f"Da xu ly: {len(rows)} anh; mask can xem lai: {len(flagged)}")
    if areas:
        print(
            f"Dien tich mask: min={min(areas)}, trung vi={statistics.median(areas):.0f}, max={max(areas)} pixel"
        )
    for row in flagged[:10]:
        print(f"REVIEW: {row['file']} | {row['reason']}")
    if len(flagged) > 10:
        print(f"...con {len(flagged) - 10} anh can xem trong CSV")
    print(f"Chi tiet: {output.resolve()}")
    print("REVIEW la can kiem tra bang mat, khong ket luan anh sai.")
    return 0 if len(rows) >= 1000 and not flagged else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--csv", type=Path, default=Path("outputs/audits/mask_audit.csv"))
    args = parser.parse_args()
    raise SystemExit(audit(args.folder, args.csv))
