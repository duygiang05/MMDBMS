"""Masked circular uniform LBP shared by all feature versions.

The fixed P=8, R=1 mapping yields 58 uniform codes and one catch-all bin.
Keeping this implementation shared preserves the stored v1/v2/v3 vectors.
"""

import numpy as np
from scipy import ndimage

P, R = 8, 1


def _uniform_mapping() -> np.ndarray:
    """Label the 58 uniform codes by ascending original code; use 58 otherwise."""
    mapping = np.full(256, 58, dtype=np.uint8)
    label = 0
    for code in range(256):
        bits = np.array([(code >> p) & 1 for p in range(P)], dtype=np.uint8)
        transitions = int(np.count_nonzero(bits != np.roll(bits, 1)))
        if transitions <= 2:
            mapping[code] = label
            label += 1
    if label != 58:
        raise AssertionError("Phải có đúng 58 mã uniform với P=8")
    return mapping


UNIFORM_MAP = _uniform_mapping()


def circular_uniform_lbp(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute P=8,R=1 LBP at pixels whose complete 3x3 neighborhood is masked."""
    if gray.shape != mask.shape or gray.dtype != np.uint8:
        raise ValueError("Cần ảnh xám uint8 và mask có cùng kích thước")
    valid_centers = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    ys, xs = np.nonzero(valid_centers)
    if len(xs) == 0:
        raise ValueError("Không có pixel cá với lân cận hợp lệ")
    gray_float = gray.astype(np.float64)
    center = gray_float[ys, xs]
    codes = np.zeros(len(xs), dtype=np.uint8)
    for p in range(P):
        angle = 2 * np.pi * p / P
        sample_x = xs + R * np.cos(angle)
        sample_y = ys - R * np.sin(angle)
        neighbor = ndimage.map_coordinates(
            gray_float, [sample_y, sample_x], order=1, mode="nearest", prefilter=False
        )
        codes |= (neighbor + 1e-9 >= center).astype(np.uint8) << p
    histogram = np.bincount(UNIFORM_MAP[codes], minlength=59).astype(np.float64)
    histogram /= len(codes)
    return histogram, len(codes)
