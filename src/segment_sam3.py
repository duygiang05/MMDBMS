"""Tách cá khỏi nền tự nhiên bằng SAM 3 của Meta, lưu mask cùng cỡ ảnh gốc.

Cài đặt SAM 3 và quyền truy cập checkpoint theo README chính thức:
https://github.com/facebookresearch/sam3

Ví dụ (trên máy có CUDA):
  py segment_sam3.py anh_chup.jpg --prompt fish --mask ca_mask.png --overlay ca_overlay.png

Ảnh có nhiều cá: chạy một lần để xem các ứng viên, sau đó thêm --instance N.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def choose_instance(masks: np.ndarray, scores: np.ndarray,
                    instance: int | None = None) -> tuple[int, list[tuple[int, float, float]]]:
    """Chọn một trong các mask H×W; ưu tiên điểm mô hình, tránh mask cả ảnh."""
    if masks.ndim != 3 or len(masks) != len(scores):
        raise ValueError("Đầu ra SAM 3 không đúng số chiều hoặc số đối tượng.")
    candidates = []
    for idx, mask in enumerate(masks):
        area = float(np.mean(mask))
        if 0.002 <= area <= 0.85 and bool(mask.any()):
            candidates.append((idx, float(scores[idx]), area))
    if not candidates:
        raise ValueError("SAM 3 không tìm thấy mask cá hợp lệ; thử prompt 'fish' hoặc 'catfish'.")
    candidates.sort(key=lambda item: item[1], reverse=True)
    if instance is None:
        if len(candidates) > 1 and candidates[0][1] - candidates[1][1] < 0.08:
            listing = ", ".join(f"{rank}: {score:.3f}, {area:.1%}"
                                for rank, (_, score, area) in enumerate(candidates, 1))
            raise ValueError("Nhiều con cá có điểm gần nhau. Chọn --instance N; "
                             f"ứng viên (số: điểm, diện tích): {listing}")
        return candidates[0][0], candidates
    if instance < 1 or instance > len(candidates):
        raise ValueError(f"--instance cần nằm trong khoảng 1..{len(candidates)}")
    return candidates[instance - 1][0], candidates


def predict_mask(image: Image.Image, prompt: str = "fish", threshold: float = 0.5,
                 instance: int | None = None,
                 box: tuple[int, int, int, int] | None = None
                 ) -> tuple[np.ndarray, list[tuple[int, float, float]]]:
    """Chạy mô hình gốc; nạp thư viện và checkpoint khi thực sự cần dự đoán."""
    try:
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
    except ImportError as exc:
        raise RuntimeError(
            "Chưa cài SAM 3. Xem hướng dẫn CUDA, cài đặt và checkpoint "
            "ở https://github.com/facebookresearch/sam3"
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "SAM 3 chính thức yêu cầu GPU CUDA. Hãy chạy bước này trên máy/Colab "
            "có GPU, rồi đem file mask.png về máy đang chạy phần tìm kiếm."
        )
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=threshold)
    with torch.inference_mode():
        state = processor.set_image(image)
        output = processor.set_text_prompt(state=state, prompt=prompt)
        if box is not None:
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= image.width and 0 <= y0 < y1 <= image.height):
                raise ValueError("--box phải nằm trong ảnh, dạng x0 y0 x1 y1.")
            normalized = [(x0 + x1) / (2 * image.width),
                          (y0 + y1) / (2 * image.height),
                          (x1 - x0) / image.width,
                          (y1 - y0) / image.height]
            output = processor.add_geometric_prompt(box=normalized, label=True, state=state)
    masks = output["masks"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy().reshape(-1)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    masks = masks.astype(bool)
    if masks.shape[1:] != (image.height, image.width):
        raise ValueError("Kích thước mask SAM 3 không khớp ảnh nguồn.")
    selected, candidates = choose_instance(masks, scores, instance)
    return masks[selected], candidates


def save_mask_and_overlay(image: Image.Image, mask: np.ndarray,
                          mask_path: Path, overlay_path: Path) -> None:
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.uint8(mask) * 255, mode="L").save(mask_path)
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    rgb[mask] = np.uint8(0.55 * rgb[mask] + 0.45 * np.array([255, 30, 30]))
    Image.fromarray(rgb).save(overlay_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Ảnh tự nhiên có một hoặc nhiều cá")
    parser.add_argument("--prompt", default="fish", help="Cụm từ tiếng Anh, ví dụ fish hoặc catfish")
    parser.add_argument("--threshold", type=float, default=0.5, help="Ngưỡng điểm SAM 3 (0..1)")
    parser.add_argument("--instance", type=int, help="Chọn một ứng viên theo thứ tự điểm giảm dần (bắt đầu từ 1)")
    parser.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Khoanh con cá bằng tọa độ pixel gốc nếu prompt chữ chưa đủ chính xác")
    parser.add_argument("--mask", type=Path, default=Path("examples/processed/fish_mask.png"))
    parser.add_argument("--overlay", type=Path, default=Path("examples/processed/fish_overlay.png"))
    args = parser.parse_args()
    if not args.image.is_file() or not 0 < args.threshold < 1:
        parser.error("Cần ảnh tồn tại và --threshold trong khoảng (0,1)")
    with Image.open(args.image) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    try:
        mask, candidates = predict_mask(image, args.prompt, args.threshold,
                                        args.instance, args.box)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    save_mask_and_overlay(image, mask, args.mask, args.overlay)
    print("Ứng viên (số thứ tự, điểm SAM 3, tỉ lệ diện tích):")
    for rank, (_, score, area) in enumerate(candidates, 1):
        print(f"  {rank}: {score:.3f}; {area:.1%}")
    print(f"Đã lưu mask: {args.mask.resolve()} | xem trước: {args.overlay.resolve()}")


if __name__ == "__main__":
    main()
