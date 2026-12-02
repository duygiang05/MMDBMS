"""Normalize one fish photo to the 640x320 image+mask used by fish CBIR.

This is a single Python source file; it does not import other project files.
Required: pip install Pillow numpy scipy opencv-python
For fully automatic natural-background segmentation on CPU:
  pip install "rembg[cpu]"
The chosen ONNX model is downloaded on first use; the script itself remains
one Python file and can be used without rembg for white/light plain backgrounds.

White background, automatic head direction:
  python src/normalize_fish.py fish.jpg

Natural background, CPU only, manually provide a rectangle around the fish:
  python src/normalize_fish.py photo.jpg --method grabcut --box 30 30 1900 900 --head 1750 500

Dark fish against an evenly lit, light-colored background (CPU only):
  python src/normalize_fish.py photo.jpg --method dark --gray-threshold 125

Natural background: after installing rembg, simply run:
  python src/normalize_fish.py photo.jpg
Optional SAM 3 installed separately:
  python src/normalize_fish.py photo.jpg --method sam3 --head 1750 500

If an accurate binary mask already exists:
  python src/normalize_fish.py photo.jpg --mask-input fish_mask.png --head 1750 500

Outputs next to the input: <name>_aligned.png, <name>_aligned_mask.png,
<name>_source_overlay.png. If a previous result exists, the script uses a new
numbered name instead of overwriting a file open in another Windows program.
By default the wider body end is assumed to be the head, only when the
silhouette gives sufficient evidence. If this fails, pass --head-side or
--head. --head is a point near the head in the original, EXIF-corrected image.
The aligned image can be passed to search_fish.py; it creates a new mask from the white background.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

OUTPUT_SIZE = (640, 320)
FISH_LIMIT = (475, 260)
BACKGROUND_THRESHOLD = 245


def largest_filled(mask: np.ndarray, max_rejected: float | None = None) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        raise ValueError("Mask rong: khong tim thay ca.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    kept = labels == int(areas.argmax())
    rejected = 1 - float(kept.sum()) / max(1, int(mask.sum()))
    if max_rejected is not None and rejected > max_rejected:
        raise ValueError(f"Mask co {rejected:.1%} pixel roi; hay xem lai anh/mask.")
    filled = ndimage.binary_fill_holes(kept)
    fraction = float(filled.mean())
    if not 0.002 <= fraction <= 0.85:
        raise ValueError(f"Dien tich mask bat thuong ({fraction:.1%}); hay xem lai.")
    return filled


def white_background_mask(rgb: np.ndarray) -> np.ndarray:
    # Same RGB threshold and largest 8-connected component as the gallery.
    foreground = np.any(rgb < BACKGROUND_THRESHOLD, axis=2)
    mask = largest_filled(foreground, max_rejected=0.15)
    border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
    if float(border.mean()) > 0.30 or float(mask.mean()) > 0.80:
        raise ValueError("Nen khong du trang; can SAM 3, GrabCut hoac mask ngoai.")
    return mask


def mostly_white_background(rgb: np.ndarray) -> bool:
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    return float(np.mean(np.all(border >= BACKGROUND_THRESHOLD, axis=1))) >= 0.92


def light_uniform_background_threshold(rgb: np.ndarray) -> int | None:
    """Conservative CPU shortcut for a dark fish on an almost uniform light set."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    bg = float(np.median(border))
    h, w = gray.shape
    middle = gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]
    if 120 <= bg < 245 and float(border.std()) < 15 and bg - float(np.percentile(middle, 10)) > 45:
        return int(round(bg - 22))
    return None


def dark_background_mask(rgb: np.ndarray, threshold: int) -> np.ndarray:
    if not 0 < threshold < 255:
        raise ValueError("--gray-threshold can trong 1..254.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return largest_filled(gray < threshold)


def rembg_mask(rgb: np.ndarray, model_name: str, alpha_threshold: int) -> np.ndarray:
    """Foreground mask from the CPU ONNX background remover, loaded lazily."""
    if not 1 <= alpha_threshold <= 254:
        raise ValueError("--alpha-threshold can trong 1..254.")
    try:
        from rembg import new_session, remove
    except ImportError as exc:
        raise ValueError(
            'Anh nen phuc tap can mo hinh CPU: chay py -m pip install "rembg[cpu]" '
            "roi chay lai lenh. Lan dau can tai checkpoint qua Internet."
        ) from exc
    try:
        session = new_session(model_name)
        foreground = remove(Image.fromarray(rgb), session=session, only_mask=True)
    except Exception as exc:
        raise ValueError(
            f"Khong nap/chay duoc checkpoint rembg ({exc}). "
            "Kiem tra ket noi mang, bo nho va thu --method grabcut --box ..."
        ) from exc
    alpha = np.asarray(foreground.convert("L"), dtype=np.uint8)
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("rembg tra mask khong cung kich thuoc anh goc.")
    return largest_filled(alpha >= alpha_threshold, max_rejected=0.15)


def grabcut_mask(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("--box can theo mau x0 y0 x1 y1 va nam trong anh goc.")
    if x0 == 0 and y0 == 0 and x1 == width and y1 == height:
        raise ValueError("GrabCut can vien nen ben ngoai --box; thu hep box.")
    # Keep GrabCut responsive on large photos; the preview exposes lost fins
    # and barbels so the user can switch to a better external mask if needed.
    shrink = min(1.0, 1024.0 / max(width, height))
    work_w = max(2, round(width * shrink))
    work_h = max(2, round(height * shrink))
    work_rgb = cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA)
    work_box = (
        max(0, int(x0 * work_w / width)),
        max(0, int(y0 * work_h / height)),
        min(work_w, math.ceil(x1 * work_w / width)),
        min(work_h, math.ceil(y1 * work_h / height)),
    )
    bx0, by0, bx1, by1 = work_box
    gc_mask = np.zeros((work_h, work_w), dtype=np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            cv2.cvtColor(work_rgb, cv2.COLOR_RGB2BGR),
            gc_mask,
            (bx0, by0, bx1 - bx0, by1 - by0),
            bg_model,
            fg_model,
            4,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as exc:
        raise ValueError("GrabCut khong tach duoc ca; thu box khac hoac SAM 3.") from exc
    selected = np.isin(gc_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    return largest_filled(
        cv2.resize(selected, (width, height), interpolation=cv2.INTER_NEAREST) > 0
    )


def sam3_mask(
    rgb: np.ndarray, *, prompt: str, instance: int | None, box: tuple[int, int, int, int] | None
) -> np.ndarray:
    # Optional dependency. SAM 3 weights and installation are NOT contained
    # in this .py file; consult the official facebookresearch/sam3 project.
    try:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
    except ImportError as exc:
        raise ValueError(
            "Chua cai SAM 3; dung --method grabcut --box ... (CPU) hoac cai SAM 3/checkpoint rieng."
        ) from exc
    if not torch.cuda.is_available():
        raise ValueError("SAM 3 can GPU CUDA; tren CPU dung --method grabcut --box ...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=0.5)
    with torch.inference_mode():
        state = processor.set_image(Image.fromarray(rgb))
        result = processor.set_text_prompt(state=state, prompt=prompt)
        if box is not None:
            height, width = rgb.shape[:2]
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError("--box nam ngoai anh goc.")
            normalized = [
                (x0 + x1) / (2 * width),
                (y0 + y1) / (2 * height),
                (x1 - x0) / width,
                (y1 - y0) / height,
            ]
            result = processor.add_geometric_prompt(box=normalized, label=True, state=state)
    masks = result["masks"].detach().cpu().numpy()
    scores = result["scores"].detach().cpu().numpy().reshape(-1)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3 or masks.shape[0] != len(scores) or masks.shape[1:] != rgb.shape[:2]:
        raise ValueError("Dau ra mask SAM 3 khong khop kich thuoc anh.")
    candidates = []
    for idx, candidate in enumerate(masks):
        area_fraction = float(np.mean(candidate > 0))
        if 0.002 <= area_fraction <= 0.85:
            candidates.append((idx, float(scores[idx])))
    candidates.sort(key=lambda row: row[1], reverse=True)
    if not candidates:
        raise ValueError("SAM 3 khong tim thay ca; thu --prompt catfish hoac --box.")
    if instance is None and len(candidates) > 1 and candidates[0][1] - candidates[1][1] < 0.08:
        raise ValueError("Nhieu mask co diem gan nhau; chon --instance N (bat dau tu 1).")
    if instance is not None and not 1 <= instance <= len(candidates):
        raise ValueError(f"--instance phai trong 1..{len(candidates)}.")
    chosen = candidates[(instance or 1) - 1][0]
    return largest_filled(masks[chosen] > 0)


def load_external_mask(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as opened:
        if opened.size != image_size:
            raise ValueError("--mask-input phai cung kich thuoc voi anh da sua EXIF.")
        mask = np.asarray(opened.convert("L")) >= 128
    return largest_filled(mask, max_rejected=0.08)


def main_axis(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Thick body pixels keep fins and barbels from dominating PCA.
    distances = ndimage.distance_transform_edt(mask)
    core = distances >= max(2.0, float(distances.max()) * 0.15)
    labels, count = ndimage.label(core)
    if count == 0:
        raise ValueError("Khong du than ca de xac dinh truc chinh.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    ys, xs = np.nonzero(labels == int(areas.argmax()))
    if len(xs) < 30:
        raise ValueError("Vung than ca qua nho.")
    coords = np.column_stack((xs, ys)).astype(np.float64)
    center = coords.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(coords, rowvar=False))
    if values[1] < values[0] * 1.3:
        raise ValueError("Truc than khong ro; can anh chup ngang mot con ca.")
    axis = vectors[:, 1]
    if axis[0] < 0:
        axis = -axis
    return center, axis


def infer_head_end(mask: np.ndarray, center: np.ndarray, axis: np.ndarray) -> tuple[bool, float]:
    """Compare silhouette thickness near the two body ends along the PCA axis.

    This heuristic was checked on the existing left-facing fish gallery. It
    deliberately refuses symmetrical shapes instead of silently flipping them.
    The return value says whether the fish must be flipped horizontally after
    rotation so that the inferred head appears on the left.
    """
    ys, xs = np.nonzero(mask)
    projection = (np.column_stack((xs, ys)) - center) @ axis
    left, right = np.percentile(projection, (2, 98))
    counts = np.histogram(projection, bins=40, range=(left, right))[0]
    thin_end_a = float(np.mean(counts[5:12]))
    thin_end_b = float(np.mean(counts[28:35]))
    contrast = (thin_end_a - thin_end_b) / max(1.0, thin_end_a + thin_end_b)
    if abs(contrast) < 0.07:
        raise ValueError(
            "Khong du chac dau/duoi tu hinh dang ("
            + f"do tin cay={abs(contrast):.3f}); them --head X Y "
            "hoac --head-side left/right neu ca nam ngang."
        )
    # Axis has positive x; the side with the broader mid-body is usually head.
    return contrast < 0, float(abs(contrast))


def align(
    rgb: np.ndarray,
    mask: np.ndarray,
    *,
    head: tuple[int, int] | None,
    head_side: str | None,
    dorsal: tuple[int, int] | None,
    axis_max_size: int | None = None,
    antialias_mask: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if axis_max_size is not None and max(mask.shape) > axis_max_size:
        factor = axis_max_size / max(mask.shape)
        small = (
            cv2.resize(
                mask.astype(np.uint8), None, fx=factor, fy=factor, interpolation=cv2.INTER_NEAREST
            )
            > 0
        )
        center, axis = main_axis(small)
        center = center / factor
    else:
        center, axis = main_axis(mask)
    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
    if head_side and abs(angle) > 30:
        raise ValueError("Ca nghieng tren 30 do: can --head X Y tren anh goc.")
    height, width = mask.shape
    confidence = None
    if head is not None:
        x, y = head
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("--head phai nam trong anh goc.")
        ys, xs = np.nonzero(mask)
        projection = (np.column_stack((xs, ys)) - center) @ axis
        if abs(float((np.array(head) - center) @ axis)) < 0.10 * float(np.ptp(projection)):
            raise ValueError("Diem --head qua gan tam; chon diem gan mieng ca.")
        flip = bool((np.array(head) - center) @ axis > 0)
    elif head_side is not None:
        flip = head_side == "right"
    else:
        flip, confidence = infer_head_end(mask, center, axis)
    if dorsal is not None and not (0 <= dorsal[0] < width and 0 <= dorsal[1] < height):
        raise ValueError("--dorsal phai nam trong anh goc.")

    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    cut_rgb = rgb[y0:y1, x0:x1].copy()
    cut_mask = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    cut_rgb[cut_mask == 0] = 255
    h, w = cut_mask.shape
    cosine, sine = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    out_w = int(math.ceil(w * cosine + h * sine)) + 4
    out_h = int(math.ceil(h * cosine + w * sine)) + 4
    rotation = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    rotation[0, 2] += out_w / 2 - w / 2
    rotation[1, 2] += out_h / 2 - h / 2
    fish = cv2.warpAffine(
        cut_rgb, rotation, (out_w, out_h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255)
    )
    fish_mask = cv2.warpAffine(
        cut_mask,
        rotation,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR if antialias_mask else cv2.INTER_NEAREST,
        borderValue=0,
    )
    ys, xs = np.nonzero(fish_mask)
    dorsal_below = False
    if dorsal is not None:
        dorsal_y = float(rotation[1] @ np.array([dorsal[0] - x0, dorsal[1] - y0, 1.0]))
        dorsal_below = dorsal_y > float(ys.mean())
    fish = fish[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    fish_mask = fish_mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    if flip:
        fish, fish_mask = cv2.flip(fish, 1), cv2.flip(fish_mask, 1)
    if dorsal_below:
        fish, fish_mask = cv2.flip(fish, 0), cv2.flip(fish_mask, 0)
    h, w = fish_mask.shape
    scale = min(FISH_LIMIT[0] / w, FISH_LIMIT[1] / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    fish = cv2.resize(
        fish, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    )
    mask_resize = (
        (cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR) if antialias_mask else cv2.INTER_NEAREST
    )
    fish_mask = cv2.resize(fish_mask, (new_w, new_h), interpolation=mask_resize)
    canvas = np.full((OUTPUT_SIZE[1], OUTPUT_SIZE[0], 3), 255, dtype=np.uint8)
    canvas_mask = np.zeros((OUTPUT_SIZE[1], OUTPUT_SIZE[0]), dtype=np.uint8)
    ox, oy = (OUTPUT_SIZE[0] - new_w) // 2, (OUTPUT_SIZE[1] - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = fish
    canvas_mask[oy : oy + new_h, ox : ox + new_w] = fish_mask
    if antialias_mask:
        canvas_mask = (canvas_mask >= 128).astype(np.uint8) * 255
    canvas[canvas_mask == 0] = 255
    if float(np.mean(canvas_mask > 0)) < 0.02:
        raise ValueError("Ca chiem duoi 2% anh ket qua; can mask tot hon.")
    return (
        canvas,
        canvas_mask,
        {
            "angle": round(angle, 2),
            "flipped": flip,
            "head_mode": "auto" if confidence is not None else "manual",
            "head_confidence": round(confidence, 3) if confidence is not None else None,
            "upside_down_fixed": dorsal_below,
            "scale": round(scale, 4),
            "bbox": (ox, oy, new_w, new_h),
        },
    )


def output_paths(
    image: Path, output: Path | None, output_mask: Path | None, overlay: Path | None
) -> tuple[Path, Path, Path]:
    """Give each run its own three files when default names are in use."""
    if output is not None or output_mask is not None or overlay is not None:
        targets = (
            output or image.with_name(f"{image.stem}_aligned.png"),
            output_mask or image.with_name(f"{image.stem}_aligned_mask.png"),
            overlay or image.with_name(f"{image.stem}_source_overlay.png"),
        )
    else:
        suffix = 1
        while True:
            extra = "" if suffix == 1 else f"_{suffix}"
            targets = (
                image.with_name(f"{image.stem}_aligned{extra}.png"),
                image.with_name(f"{image.stem}_aligned_mask{extra}.png"),
                image.with_name(f"{image.stem}_source_overlay{extra}.png"),
            )
            if not any(p.exists() for p in targets):
                break
            suffix += 1
    if len({p.resolve() for p in (image, *targets)}) != 4:
        raise ValueError("Anh goc, anh ket qua, mask va overlay phai la bon file khac nhau.")
    return targets


def save_png(array: np.ndarray, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            raise ValueError(f"Duong dan ket qua la thu muc, khong phai file: {path}")
        Image.fromarray(array).save(path, format="PNG")
    except OSError as exc:
        raise ValueError(
            f"Khong ghi duoc file {path.resolve()}: {exc}. "
            "Dong chuong trinh dang mo anh, kiem tra quyen ghi, "
            "hoac chi dinh --output/--output-mask/--overlay khac."
        ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("image", type=Path, help="Anh ca dau vao")
    parser.add_argument(
        "--method", choices=("auto", "white", "dark", "grabcut", "rembg", "sam3"), default="auto"
    )
    parser.add_argument(
        "--rembg-model",
        choices=("isnet-general-use", "u2netp"),
        default="isnet-general-use",
        help="ONNX model for natural backgrounds",
    )
    parser.add_argument(
        "--alpha-threshold",
        type=int,
        default=128,
        help="Foreground alpha threshold for --method rembg (1..254)",
    )
    parser.add_argument(
        "--gray-threshold",
        type=int,
        default=125,
        help="Ngưỡng xám cho --method dark; cá phải tối hơn nền",
    )
    parser.add_argument("--mask-input", type=Path, help="Mask co san: trang=ca, den=nen")
    parser.add_argument(
        "--box",
        type=int,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Khung ca cho GrabCut hoac SAM 3, toa do anh goc",
    )
    parser.add_argument("--prompt", default="fish", help="Prompt SAM 3, vi du fish/catfish")
    parser.add_argument("--instance", type=int, help="Thu tu mask SAM 3, bat dau tu 1")
    head = parser.add_mutually_exclusive_group()
    head.add_argument(
        "--head",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="Diem gan mieng ca tren anh goc (can cho ca bi xoay)",
    )
    head.add_argument(
        "--head-side", choices=("left", "right"), help="Huong dau neu ca gan nhu nam ngang"
    )
    parser.add_argument(
        "--dorsal",
        type=int,
        nargs=2,
        metavar=("X", "Y"),
        help="Diem tren vay lung anh goc neu ca co the bi lat bung",
    )
    parser.add_argument("--output", type=Path, help="Ten anh ket qua; mac dinh theo ten anh goc")
    parser.add_argument(
        "--output-mask", type=Path, help="Ten mask ket qua; mac dinh theo ten anh goc"
    )
    parser.add_argument("--overlay", type=Path, help="Anh goc phu mau mask de kiem tra tach nen")
    args = parser.parse_args()
    try:
        with Image.open(args.image) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
        if args.mask_input:
            mask = load_external_mask(args.mask_input, (rgb.shape[1], rgb.shape[0]))
            method = "mask-input"
        else:
            method = args.method
            if method == "auto":
                if mostly_white_background(rgb):
                    method = "white"
                else:
                    guessed_threshold = light_uniform_background_threshold(rgb)
                    method = (
                        "dark"
                        if guessed_threshold is not None
                        else ("grabcut" if args.box else "rembg")
                    )
            if method == "white":
                mask = white_background_mask(rgb)
            elif method == "dark":
                threshold = guessed_threshold if args.method == "auto" else args.gray_threshold
                mask = dark_background_mask(rgb, threshold)
            elif method == "grabcut":
                if args.box is None:
                    raise ValueError("Nen tu nhien voi GrabCut can --box X0 Y0 X1 Y1.")
                mask = grabcut_mask(rgb, tuple(args.box))
            elif method == "rembg":
                mask = rembg_mask(rgb, args.rembg_model, args.alpha_threshold)
            else:
                mask = sam3_mask(
                    rgb,
                    prompt=args.prompt,
                    instance=args.instance,
                    box=tuple(args.box) if args.box else None,
                )

        aligned, aligned_mask, details = align(
            rgb,
            mask,
            head=tuple(args.head) if args.head else None,
            head_side=args.head_side,
            dorsal=tuple(args.dorsal) if args.dorsal else None,
        )
        image_out, mask_out, overlay_out = output_paths(
            args.image, args.output, args.output_mask, args.overlay
        )
        overlay = rgb.copy()
        overlay[mask] = np.uint8(0.55 * overlay[mask] + 0.45 * np.array([255, 30, 30]))
        save_png(aligned, image_out)
        save_png(aligned_mask, mask_out)
        save_png(overlay, overlay_out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Tach nen: {method}; can anh: {details}")
    print(f"Da luu: {image_out}, {mask_out}, {overlay_out}")
    print("Kiem tra overlay, vay/duoi/rau va huong dau truoc khi truy van.")


if __name__ == "__main__":
    main()
