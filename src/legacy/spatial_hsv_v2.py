"""Spatial HSV v2: six masked 8x3x2 histograms in bbox row-major order."""

import cv2
import numpy as np
from PIL import Image

REGIONS = 6
BINS = (8, 3, 2)
DIMENSION = 48


def spatial_histograms_v2(image: Image.Image, mask: np.ndarray, bbox: tuple[int, int, int, int]):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if mask.shape != rgb.shape[:2] or mask.dtype != np.dtype(bool):
        raise ValueError("Spatial HSV v2 cần mask bool cùng kích thước ảnh")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
        raise ValueError("Bounding box Spatial HSV v2 không hợp lệ")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    width, height = x1 - x0, y1 - y0
    xs = (x0, x0 + width // 3, x0 + 2 * (width // 3), x1)
    ys = (y0, y0 + height // 2, y1)
    result = np.zeros((REGIONS, DIMENSION), dtype=np.float64)
    counts = []
    for row in range(2):
        for col in range(3):
            region = row * 3 + col
            local_mask = mask[ys[row] : ys[row + 1], xs[col] : xs[col + 1]]
            pixels = hsv[ys[row] : ys[row + 1], xs[col] : xs[col + 1]][local_mask]
            count = len(pixels)
            counts.append(count)
            if count:
                h = pixels[:, 0].astype(np.int32) * 8 // 180
                s = pixels[:, 1].astype(np.int32) * 3 // 256
                v = pixels[:, 2].astype(np.int32) * 2 // 256
                bins = (h * 3 + s) * 2 + v
                result[region] = np.bincount(bins, minlength=DIMENSION) / count
    if sum(counts) != int(mask[y0:y1, x0:x1].sum()):
        raise ValueError("Spatial HSV v2: tổng pixel vùng không khớp mask")
    return result, counts
