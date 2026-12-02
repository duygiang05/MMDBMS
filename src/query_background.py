"""RMBG-2.0 for non-white query images only; model loads on first use."""

import importlib.util
import os
import threading

import numpy as np
from PIL import Image
from scipy import ndimage

MODEL_ID = "briaai/RMBG-2.0"
MODEL_REVISION = "6a88d6a65119856a743be87ec1e6bee6f08e1f93"
INPUT_SIZE = (1024, 1024)
ALPHA_THRESHOLD = 0.5
_runtime = None
_load_lock = threading.Lock()
_inference_lock = threading.Lock()


class BackgroundUnavailable(ValueError):
    """The optional model cannot be used in this environment."""


def _get_runtime():
    global _runtime
    if _runtime is not None:
        return _runtime
    with _load_lock:
        if _runtime is not None:
            return _runtime
        required = (
            "torch",
            "torchvision",
            "transformers",
            "timm",
            "kornia",
            "einops",
            "huggingface_hub",
        )
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise BackgroundUnavailable(
                "Thiếu thư viện RMBG-2.0: "
                + ", ".join(missing)
                + ". Cài bằng: python -m pip install -r requirements-rmbg.txt"
            )
        try:
            from huggingface_hub import get_token, try_to_load_from_cache

            cached = try_to_load_from_cache(MODEL_ID, "model.safetensors", revision=MODEL_REVISION)
            if not get_token() and not isinstance(cached, str):
                raise BackgroundUnavailable(
                    "Chưa có checkpoint RMBG-2.0 và chưa đăng nhập Hugging Face. "
                    "Hãy xin quyền truy cập tại https://huggingface.co/briaai/RMBG-2.0 "
                    "rồi chạy: hf auth login (không đưa token vào mã nguồn)."
                )
            import torch
            from torchvision import transforms
            from transformers import AutoModelForImageSegmentation

            torch.set_num_threads(4)
            requested_device = os.environ.get("FISH_RMBG_DEVICE", "auto").lower()
            if requested_device not in ("auto", "cpu", "cuda"):
                raise BackgroundUnavailable("FISH_RMBG_DEVICE phải là auto, cpu hoặc cuda.")
            if requested_device == "cuda" and not torch.cuda.is_available():
                raise BackgroundUnavailable(
                    "Không thấy PyTorch có CUDA. Cài bản CUDA của torch và torchvision "
                    "hoặc đặt FISH_RMBG_DEVICE=cpu."
                )
            use_cuda = torch.cuda.is_available() and requested_device != "cpu"
            model = AutoModelForImageSegmentation.from_pretrained(
                MODEL_ID,
                revision=MODEL_REVISION,
                code_revision=MODEL_REVISION,
                trust_remote_code=True,
            ).eval()
            model = model.to(
                device="cuda" if use_cuda else "cpu",
                dtype=torch.float16 if use_cuda else torch.float32,
            )
            transform = transforms.Compose(
                [
                    transforms.Resize(INPUT_SIZE),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            _runtime = (model, transform, torch, transforms)
            return _runtime
        except BackgroundUnavailable:
            raise
        except Exception as exc:
            if type(exc).__name__ == "OutOfMemoryError":
                raise BackgroundUnavailable(
                    "GPU hết bộ nhớ khi nạp RMBG-2.0. Đóng ứng dụng dùng GPU "
                    "hoặc đặt FISH_RMBG_DEVICE=cpu."
                ) from None
            raise BackgroundUnavailable(
                f"Không nạp được RMBG-2.0 ({type(exc).__name__}). "
                "Kiểm tra quyền truy cập model, đăng nhập bằng 'hf auth login', "
                "checkpoint và requirements-rmbg.txt. Không gửi token vào chat."
            ) from None


def predict_alpha(rgb: np.ndarray, input_size: int = INPUT_SIZE[0]) -> np.ndarray:
    """Return a float alpha matte at the original RGB image size."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Ảnh đầu vào RMBG-2.0 phải là RGB uint8 H×W×3.")
    if input_size not in (256, 384, 512, 768, 1024):
        raise ValueError("Kích thước suy luận RMBG phải là 256, 384, 512, 768 hoặc 1024.")
    model, transform, torch, transforms = _get_runtime()
    image = Image.fromarray(rgb, mode="RGB")
    try:
        if input_size != INPUT_SIZE[0]:
            transform = transforms.Compose(
                [
                    transforms.Resize((input_size, input_size)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        parameter = next(model.parameters())
        tensor = transform(image).unsqueeze(0).to(device=parameter.device, dtype=parameter.dtype)
        with _inference_lock, torch.inference_mode():
            prediction = model(tensor)[-1].sigmoid().float().cpu()
        alpha_image = transforms.ToPILImage()(prediction[0].squeeze())
        alpha_image = alpha_image.resize(image.size, Image.Resampling.BILINEAR)
        return np.asarray(alpha_image, dtype=np.float32) / 255.0
    except Exception as exc:
        raise BackgroundUnavailable(
            f"RMBG-2.0 không xử lý được ảnh ({type(exc).__name__}). "
            "Nếu GPU hết bộ nhớ, thử chế độ 768/512 hoặc đặt FISH_RMBG_DEVICE=cpu."
        ) from None


def alpha_to_mask(alpha: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """Threshold alpha, keep the largest 8-connected component, fill holes."""
    width, height = image_size
    alpha = np.asarray(alpha)
    if alpha.shape != (height, width):
        raise ValueError("Alpha RMBG-2.0 sai kích thước so với ảnh RGB gốc.")
    if not np.issubdtype(alpha.dtype, np.number) or not np.isfinite(alpha).all():
        raise ValueError("Alpha RMBG-2.0 có giá trị không hợp lệ.")
    if np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("Alpha RMBG-2.0 phải nằm trong khoảng 0..1.")
    foreground = alpha >= ALPHA_THRESHOLD
    if not foreground.any():
        raise ValueError("Mask RMBG-2.0 rỗng: không tìm thấy chủ thể rõ ràng.")
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        raise ValueError("Mask RMBG-2.0 rỗng: không tìm thấy chủ thể rõ ràng.")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    mask = ndimage.binary_fill_holes(labels == int(areas.argmax()))
    coverage = float(mask.mean())
    if not 0.002 <= coverage <= 0.85:
        raise ValueError(f"Mask RMBG-2.0 có diện tích bất thường ({coverage:.1%} ảnh).")
    return mask
