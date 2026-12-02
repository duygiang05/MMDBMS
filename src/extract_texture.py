"""Regional masked GLCM (320 values) and shared LBP for the v3 search app.

V2 uses the same regional GLCM algorithm; its database signature is unchanged.
"""

import cv2
import numpy as np
from PIL import Image

from extract_lbp import circular_uniform_lbp

LEVELS = 32
DISTANCES = (1, 2)
OFFSETS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))
STATISTICS = ("ASM", "Contrast", "Homogeneity", "Correlation", "Entropy")
GLCM_DIMENSION = 8 * len(DISTANCES) * len(OFFSETS) * len(STATISTICS)
_I, _J = np.indices((LEVELS, LEVELS))
_DELTA2 = (_I - _J) ** 2
_LEVEL_VALUES = np.arange(LEVELS)
_ZERO_PAIR_STATS = np.zeros(5, dtype=np.float64)


def _statistics(counts: np.ndarray, count: int) -> np.ndarray:
    p = counts.reshape(LEVELS, LEVELS).astype(np.float64) / count
    pi, pj = p.sum(axis=1), p.sum(axis=0)
    mi, mj = np.dot(_LEVEL_VALUES, pi), np.dot(_LEVEL_VALUES, pj)
    vi = np.dot((_LEVEL_VALUES - mi) ** 2, pi)
    vj = np.dot((_LEVEL_VALUES - mj) ** 2, pj)
    corr = (
        1.0
        if vi < 1e-12 or vj < 1e-12
        else float(np.sum((_I - mi) * (_J - mj) * p) / np.sqrt(vi * vj))
    )
    nz = p[p > 0]
    return np.array(
        [
            np.sum(p * p),
            np.sum(_DELTA2 * p),
            np.sum(p / (1 + _DELTA2)),
            corr,
            -np.sum(nz * np.log2(nz)),
        ],
        dtype=np.float64,
    )


def regional_glcm(gray: np.ndarray, mask: np.ndarray, bbox: tuple[int, int, int, int]):
    if gray.dtype != np.uint8 or gray.shape != mask.shape or mask.dtype != np.dtype(bool):
        raise ValueError("GLCM v2 cần ảnh xám uint8 và mask bool cùng kích thước")
    x0, y0, x1, y1 = bbox
    if not (0 <= x0 < x1 <= gray.shape[1] and 0 <= y0 < y1 <= gray.shape[0]):
        raise ValueError("Bounding box GLCM v2 không hợp lệ")
    width, height = x1 - x0, y1 - y0
    xs = (x0, x0 + width // 4, x0 + 2 * (width // 4), x0 + 3 * (width // 4), x1)
    ys = (y0, y0 + height // 2, y1)
    vector, pair_counts = [], []
    values = gray // 8
    for row in range(2):
        for col in range(4):
            local = values[ys[row] : ys[row + 1], xs[col] : xs[col + 1]]
            local_mask = mask[ys[row] : ys[row + 1], xs[col] : xs[col + 1]]
            h, w = local.shape
            for distance in DISTANCES:
                for base_dr, base_dc in OFFSETS:
                    dr, dc = distance * base_dr, distance * base_dc
                    sy0, sy1 = max(0, -dr), min(h, h - dr)
                    sx0, sx1 = max(0, -dc), min(w, w - dc)
                    if sy1 <= sy0 or sx1 <= sx0:
                        pair_counts.append(0)
                        vector.extend(_ZERO_PAIR_STATS)
                        continue
                    valid = (
                        local_mask[sy0:sy1, sx0:sx1]
                        & local_mask[sy0 + dr : sy1 + dr, sx0 + dc : sx1 + dc]
                    )
                    source = local[sy0:sy1, sx0:sx1][valid]
                    target = local[sy0 + dr : sy1 + dr, sx0 + dc : sx1 + dc][valid]
                    count = len(source)
                    pair_counts.append(count)
                    if count:
                        counts = np.bincount(
                            source.astype(np.int32) * LEVELS + target, minlength=LEVELS**2
                        )
                        vector.extend(_statistics(counts, count))
                    else:
                        vector.extend(_ZERO_PAIR_STATS)
    features = np.asarray(vector, dtype=np.float64)
    if features.shape != (GLCM_DIMENSION,) or not np.isfinite(features).all():
        raise ValueError("GLCM v2 không đủ 320 chiều hoặc có NaN/Inf")
    return features, pair_counts, pair_counts.count(0)


def texture_features(image: Image.Image, mask: np.ndarray, bbox: tuple[int, int, int, int]):
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    glcm, pairs, fallbacks = regional_glcm(gray, mask, bbox)
    lbp, centers = circular_uniform_lbp(gray, mask)
    return glcm, lbp, pairs, centers, fallbacks
