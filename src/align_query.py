"""Căn ảnh cá truy vấn vào khung 640x320 bằng CPU, giữ mask đi cùng ảnh.

Ảnh nền trắng:
  python src/align_query.py catre.jpg --head-side right --output query.png --output-mask query_mask.png
Ảnh nền tự nhiên đã tách bằng SAM 3 (tọa độ đầu trong ảnh gốc):
  python src/align_query.py photo.jpg --mask sam_mask.png --head 1200 410 \
      --output query.png --output-mask query_mask.png

PCA chỉ tìm được TRỤC thân, không tự xác định đầu/đuôi. Vì vậy --head hoặc
--head-side là bắt buộc. Với cá nghiêng >30 độ phải dùng --head X Y.
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from preview_mask import segment_fish

SIZE = (640, 320)
# CSDL hiện có: bbox rộng trung vị 475 px; 260 px là trần chiều cao để
# giữ đủ vây/râu mà không bóp méo một cá thể có tỷ lệ thân khác biệt.
FIT_BOX = (475, 260)


def read_image_and_mask(image_path: Path, mask_path: Path | None):
    with Image.open(image_path) as opened:
        rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    if mask_path is None:
        mask, _, rejected = segment_fish(Image.fromarray(rgb))
        border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
        if float(mask.mean()) > .80 or float(border.mean()) > .30 or rejected > .15:
            raise ValueError("Nền không đủ trắng; cần cung cấp --mask từ SAM 3 hoặc mask đã sửa.")
    else:
        with Image.open(mask_path) as opened:
            if opened.size != (rgb.shape[1], rgb.shape[0]):
                raise ValueError("Mask phải khớp kích thước ảnh sau khi áp dụng EXIF.")
            mask = np.asarray(opened.convert("L")) >= 128
        labeled, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        if not count:
            raise ValueError("Mask rỗng.")
        areas = np.bincount(labeled.ravel())
        areas[0] = 0
        kept = labeled == np.argmax(areas)
        if (mask.sum() - kept.sum()) / mask.sum() > .08:
            raise ValueError("Mask chứa nhiều mảnh rời đáng kể; cần xem lại trước khi căn.")
        mask = ndimage.binary_fill_holes(kept)
    if not .002 <= float(mask.mean()) <= .85:
        raise ValueError("Tỉ lệ mask bất thường; cần kiểm tra ảnh và mask.")
    return rgb, mask


def main_axis(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PCA vùng thân dày để râu/vây mảnh ít kéo lệch trục."""
    distances = ndimage.distance_transform_edt(mask)
    core = distances >= max(2., float(distances.max()) * .15)
    labels, count = ndimage.label(core)
    if not count:
        raise ValueError("Không tìm được thân cá đủ dày để tính trục.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    ys, xs = np.nonzero(labels == int(np.argmax(areas)))
    if len(xs) < 30:
        raise ValueError("Vùng thân quá nhỏ.")
    coords = np.column_stack([xs, ys]).astype(np.float64)
    center = coords.mean(axis=0)
    covariance = np.cov(coords, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    if values[1] < values[0] * 1.3:
        raise ValueError("Không xác định rõ trục dài của cá; cần ảnh nhìn ngang.")
    axis = vectors[:, 1]
    if axis[0] < 0:
        axis = -axis
    return center, axis


def normalize(rgb: np.ndarray, mask: np.ndarray, *, head: tuple[int, int] | None,
              head_side: str | None,
              dorsal: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    if rgb.shape[:2] != mask.shape or mask.ndim != 2:
        raise ValueError("Ảnh và mask phải có cùng chiều cao, chiều rộng.")
    if (head is None) == (head_side is None):
        raise ValueError("Cung cấp đúng một trong --head X Y hoặc --head-side left/right.")
    center, axis = main_axis(mask)
    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    if head_side is not None and abs(angle) > 30:
        raise ValueError("Cá nghiêng trên 30°: cần --head X Y để xác định đầu chính xác.")
    if head is not None:
        x, y = head
        if not (0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0]):
            raise ValueError("--head phải nằm trong ảnh nguồn.")
        vector = np.asarray([x, y], dtype=float) - center
        ys_axis, xs_axis = np.nonzero(mask)
        projection = (np.column_stack((xs_axis, ys_axis)) - center) @ axis
        if abs(float(vector @ axis)) < .10 * float(np.ptp(projection)):
            raise ValueError("Điểm đầu quá gần tâm; chọn điểm đầu cá sát phía trước.")
        flip = bool(vector @ axis > 0)
    else:
        flip = head_side == "right"
    if dorsal is not None and not (0 <= dorsal[0] < rgb.shape[1] and
                                   0 <= dorsal[1] < rgb.shape[0]):
        raise ValueError("--dorsal phải nằm trong ảnh nguồn.")

    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cut_mask = np.uint8(mask[y0:y1, x0:x1]) * 255
    cut_rgb = rgb[y0:y1, x0:x1].copy()
    cut_rgb[cut_mask == 0] = 255
    h, w = cut_mask.shape
    cosine, sine = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    out_w = int(math.ceil(w * cosine + h * sine)) + 4
    out_h = int(math.ceil(h * cosine + w * sine)) + 4
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rot[0, 2] += out_w / 2 - w / 2
    rot[1, 2] += out_h / 2 - h / 2
    turned_rgb = cv2.warpAffine(cut_rgb, rot, (out_w, out_h),
                                flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    turned_mask = cv2.warpAffine(cut_mask, rot, (out_w, out_h),
                                 flags=cv2.INTER_NEAREST, borderValue=0)
    ys, xs = np.nonzero(turned_mask)
    if dorsal is not None:
        dorsal_y = float(rot[1] @ np.array([dorsal[0] - x0, dorsal[1] - y0, 1.]))
        dorsal_below = dorsal_y > float(ys.mean())
    else:
        dorsal_below = False
    turned_rgb = turned_rgb[ys.min():ys.max()+1, xs.min():xs.max()+1]
    turned_mask = turned_mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
    if flip:
        turned_rgb = cv2.flip(turned_rgb, 1)
        turned_mask = cv2.flip(turned_mask, 1)
    if dorsal_below:
        turned_rgb = cv2.flip(turned_rgb, 0)
        turned_mask = cv2.flip(turned_mask, 0)
    height, width = turned_mask.shape
    scale = min(FIT_BOX[0] / width, FIT_BOX[1] / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    scaled_rgb = cv2.resize(turned_rgb, (new_w, new_h),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    scaled_mask = cv2.resize(turned_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    image_out = np.full((SIZE[1], SIZE[0], 3), 255, dtype=np.uint8)
    mask_out = np.zeros((SIZE[1], SIZE[0]), dtype=np.uint8)
    ox, oy = (SIZE[0] - new_w) // 2, (SIZE[1] - new_h) // 2
    image_out[oy:oy+new_h, ox:ox+new_w] = scaled_rgb
    mask_out[oy:oy+new_h, ox:ox+new_w] = scaled_mask
    image_out[mask_out == 0] = 255
    if float(np.mean(mask_out > 0)) < .02:
        raise ValueError("Cá sau chuẩn hóa chiếm dưới 2% ảnh; kiểm tra mask hoặc cá quá mảnh.")
    return image_out, mask_out, {"angle_degrees": round(angle, 2), "flipped": flip,
                                 "flipped_vertical": dorsal_below,
                                 "isotropic_scale": round(scale, 4), "bbox": [ox, oy, new_w, new_h]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--mask", type=Path, help="Mask cá (trắng) cùng kích thước ảnh nguồn")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--head", type=int, nargs=2, metavar=("X", "Y"))
    group.add_argument("--head-side", choices=("left", "right"))
    parser.add_argument("--dorsal", type=int, nargs=2, metavar=("X", "Y"),
                        help="Điểm trên vây lưng; sửa cá ngửa bụng sau khi căn trục")
    parser.add_argument("--output", type=Path, default=Path("examples/processed/query_aligned.png"))
    parser.add_argument("--output-mask", type=Path, default=Path("examples/processed/query_aligned_mask.png"))
    args = parser.parse_args()
    try:
        rgb, mask = read_image_and_mask(args.image, args.mask)
        image, aligned_mask, info = normalize(rgb, mask,
                                              head=tuple(args.head) if args.head else None,
                                              head_side=args.head_side,
                                              dorsal=tuple(args.dorsal) if args.dorsal else None)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for path in (args.output, args.output_mask):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(args.output)
    Image.fromarray(aligned_mask).save(args.output_mask)
    print(f"Đã lưu {args.output}, {args.output_mask}; {info}")
    print("Xem ảnh và mask trước khi tìm kiếm. search_fish.py hiện nhận ảnh đã căn và tự tạo lại mask.")


if __name__ == "__main__":
    main()
