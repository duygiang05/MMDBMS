"""V3 Streamlit search with ranked results and preprocessing details."""

import hashlib
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from normalize_fish import mostly_white_background
from query_background import _get_runtime, predict_alpha
from retrieval_service import LABELS, retrieve
from search_fish import GROUPS, WEIGHT_OPTIONS, read_index

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data/fish_features_v3.sqlite"
OUTPUT_ROOT = ROOT / "outputs/search/streamlit/v3"
MAX_UPLOAD = 12 * 1024 * 1024
EXTENSIONS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp"}
QUERY_PIPELINE_VERSION = 5
WEIGHTING = "all_equal"


@st.cache_resource(show_spinner=False)
def load_index(db_path: Path):
    return read_index(db_path, expected_version="v3")


@st.cache_resource(show_spinner=False)
def warmup_model():
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rmbg-preload")

    def prepare():
        runtime = _get_runtime()
        if str(next(runtime[0].parameters()).device).startswith("cuda"):
            predict_alpha(np.full((32, 32, 3), 128, dtype=np.uint8))
        return runtime

    return executor.submit(prepare)


def decode_upload(data: bytes):
    if len(data) > MAX_UPLOAD:
        raise ValueError("Ảnh quá 12 MB. Hãy chọn ảnh nhỏ hơn.")
    try:
        with Image.open(BytesIO(data)) as opened:
            if opened.format not in EXTENSIONS:
                raise ValueError("Chỉ hỗ trợ JPEG, PNG, WebP và BMP.")
            if opened.width * opened.height > 20_000_000:
                raise ValueError("Ảnh vượt quá 20 triệu điểm ảnh.")
            suffix = EXTENSIONS[opened.format]
            rgb = np.asarray(opened.convert("RGB"))
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError("Không đọc được file ảnh này.") from exc
    return suffix, rgb


def create_overlay(query_path: Path, mask_path: Path, output_path: Path):
    with Image.open(query_path) as source:
        rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB")).copy()
    with Image.open(mask_path) as opened:
        mask = np.asarray(opened.convert("L")) > 0
    overlay = rgb.copy()
    overlay[mask] = np.uint8(0.55 * overlay[mask] + 0.45 * np.array([255, 30, 30]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_path, format="PNG")


def show_results(result: dict):
    st.subheader("5 ảnh giống nhất")
    columns = st.columns(5)
    for position, index in enumerate(result["order"]):
        image_id, name, _, _ = result["images"][index]
        with columns[position]:
            st.image(str(result["folder"] / name), width="stretch")
            st.markdown(f"**#{position + 1} · {result['score'][index]:.2f}%**")
            st.caption(f"{name} · ID {image_id}")
    st.caption("Điểm % biểu thị độ gần theo trọng số, không phải xác suất cùng loài.")

    with st.expander("Xem mask và các bước xử lý", expanded=False):
        processed = result["preview"].parent / "preprocessed"
        overlay_path = processed / "query_overlay.png"
        source_mask_path = processed / "query_source_mask.png"
        if source_mask_path.is_file() and not overlay_path.is_file():
            if st.button("Tạo ảnh phủ mask", key=f"overlay_{result['preview']}"):
                with st.spinner("Đang tạo overlay…"):
                    create_overlay(result["query_path"], source_mask_path, overlay_path)
        previews = [
            ("query_alpha.png", "Alpha RMBG"),
            ("query_source_mask.png", "Mask trên ảnh gốc"),
            ("query_overlay.png", "Mask phủ trên ảnh gốc"),
            ("query_aligned.png", "Ảnh chuẩn 640 × 320"),
            ("query_mask.png", "Mask ảnh truy vấn"),
            ("query_feature_mask.png", "Mask đặc trưng"),
        ]
        available = [
            (processed / filename, title)
            for filename, title in previews
            if (processed / filename).is_file()
        ]
        for start in range(0, len(available), 3):
            for column, (path, title) in zip(st.columns(3), available[start : start + 3]):
                with column:
                    st.image(str(path), caption=title, width="stretch")

    with st.expander("Xem khoảng cách của 5 kết quả", expanded=False):
        for position, index in enumerate(result["order"]):
            image_id, name, _, _ = result["images"][index]
            with st.expander(f"#{position + 1} · {name} · ID {image_id}"):
                rows = [
                    {
                        "Đặc trưng": LABELS[group],
                        "Khoảng cách": round(float(result["raw"][group][index]), 6),
                        "Chuẩn hóa": round(float(result["normalized"][group][index]), 6),
                        "Trọng số": round(float(result["weights"][group]), 4),
                    }
                    for group in GROUPS
                ]
                st.dataframe(rows, hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Tìm kiếm ảnh cá", layout="wide")
    st.title("Tìm kiếm ảnh cá")
    if not DB_PATH.is_file():
        st.error("Không tìm thấy CSDL v3. Hãy xây hoặc chuyển CSDL trước khi tìm kiếm.")
        return

    uploaded = st.file_uploader("Ảnh cá", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if uploaded is None:
        return
    data = uploaded.getvalue()
    try:
        suffix, rgb = decode_upload(data)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.image(data, caption="Ảnh truy vấn", width=500)

    colored = not mostly_white_background(rgb)
    model_future = warmup_model() if colored else None
    key = (QUERY_PIPELINE_VERSION, WEIGHTING, hashlib.sha256(data).hexdigest())
    searched = st.button("Tìm kiếm", type="primary")
    if not searched:
        if st.session_state.get("query_key") == key:
            show_results(st.session_state["result"])
        return
    if st.session_state.get("query_key") == key:
        show_results(st.session_state["result"])
        return

    try:
        with st.spinner("Đang tìm kiếm…"):
            if model_future is not None:
                model, _, _, _ = model_future.result()
                device = str(next(model.parameters()).device)
            else:
                device = "cpu"
            size = 1024 if device.startswith("cuda") else 256
            index = load_index(DB_PATH)
            job_dir = OUTPUT_ROOT / uuid.uuid4().hex
            job_dir.mkdir(parents=True, exist_ok=False)
            query_path = job_dir / ("query" + suffix)
            query_path.write_bytes(data)
            with redirect_stdout(StringIO()):
                result = retrieve(
                    query_path,
                    DB_PATH,
                    WEIGHTING,
                    job_dir,
                    index,
                    WEIGHT_OPTIONS,
                    rmbg_size=size,
                    head_side=None,
                    save_overlay=False,
                    axis_max_size=1400,
                )
    except Exception as exc:
        st.error(f"Không thể tìm kiếm: {exc}")
        return
    st.session_state.update(query_key=key, result=result)
    show_results(result)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
