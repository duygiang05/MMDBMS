"""Shared retrieval operations for the Streamlit and Tkinter interfaces."""

import time
from pathlib import Path

from search_fish import (
    WEIGHT_OPTIONS,
    detect_version,
    distances,
    eligible_candidates,
    extract_query,
    rank,
    read_index,
    save_details,
    save_preview,
)

LABELS = {
    "hsv": "HSV toàn cục",
    "moments": "Color Moment RGB",
    "spatial": "Spatial HSV 3x2",
    "geometry": "Hình học",
    "profile": "Contour Profile",
    "fourier": "Fourier Descriptor",
    "glcm": "GLCM",
    "lbp": "Uniform LBP",
}


def retrieve(
    query_path: Path,
    db_path: Path,
    weighting: str,
    output_dir: Path,
    index=None,
    weight_options=None,
    *,
    rmbg_size: int = 1024,
    head_side: str | None = None,
    save_overlay: bool = True,
    axis_max_size: int | None = None,
):
    """Run the query pipeline and return the ranking plus intermediate values."""
    if weight_options is None:
        weight_options = WEIGHT_OPTIONS
    if weighting not in weight_options:
        raise ValueError("Cấu hình trọng số không hợp lệ")
    if index is None:
        index = read_index(db_path)
    started = time.perf_counter()
    version = detect_version(db_path)
    images, database, folder = index
    vectors, processed = extract_query(
        query_path,
        output_dir / "preprocessed",
        rmbg_size=rmbg_size,
        head_side=head_side,
        save_overlay=save_overlay,
        axis_max_size=axis_max_size,
        version=version,
    )
    raw = distances(vectors, database)
    eligible = eligible_candidates(query_path, images, folder)
    if int(eligible.sum()) < 5:
        raise ValueError("CSDL không đủ năm ảnh khác ảnh truy vấn")
    weights = weight_options[weighting]
    normalized, scales, total, similarity = rank(raw, eligible, weights)
    output_dir.mkdir(parents=True, exist_ok=True)
    details = output_dir / "search_details.csv"
    preview = output_dir / "search_top5.jpg"
    order = save_details(
        details,
        images,
        raw,
        normalized,
        total,
        similarity,
        eligible,
        include_species=version != "v3",
    )
    save_preview(preview, processed, images, order, folder, similarity)
    result = {
        "images": images,
        "folder": folder,
        "processed": processed,
        "vectors": vectors,
        "order": order[:5],
        "eligible": eligible,
        "raw": raw,
        "normalized": normalized,
        "scales": scales,
        "weights": weights,
        "total": total,
        "score": similarity,
        "details": details,
        "preview": preview,
        "compared": int(eligible.sum()),
        "query_path": query_path,
        "db_path": db_path,
        "version": version,
        "rmbg_size": rmbg_size,
        "head_side": head_side,
        "axis_max_size": axis_max_size,
    }
    if version == "v3":
        from database_lifecycle import record_query

        result["history_id"] = record_query(
            db_path,
            result,
            query_path,
            weighting,
            rmbg_size=rmbg_size,
            head_side=head_side,
            axis_max_size=axis_max_size,
            execution_ms=(time.perf_counter() - started) * 1000,
        )
    return result
