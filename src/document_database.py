"""Install the compact v3 schema and describe its columns for the demo."""

import argparse
import json
import sqlite3
from pathlib import Path

from backfill_texture import V2_SIGNATURE as V3_TEXTURE_SIGNATURE
from build_database import V3_SIGNATURE

GROUPS = (
    (
        1,
        "hsv",
        "HSV toàn ảnh",
        192,
        "features.hsv_hist",
        "Histogram HSV 12×4×4 trên pixel cá; chuẩn hóa L1.",
    ),
    (
        2,
        "moments",
        "Color Moments",
        9,
        "features.color_moments",
        "Trung bình, độ lệch chuẩn và căn bậc ba moment 3 của ba kênh RGB.",
    ),
    (
        3,
        "spatial",
        "Spatial HSV",
        1152,
        "features.spatial_hsv",
        "Sáu vùng 3×2 trên hộp bao; mỗi vùng có histogram HSV 12×4×4.",
    ),
    (
        4,
        "geometry",
        "Geometry",
        3,
        "features.aspect_ratio,features.solidity,features.extent",
        "Tỷ lệ khung, độ đặc so với bao lồi và mức lấp đầy hộp bao.",
    ),
    (
        5,
        "profile",
        "Contour Profile",
        256,
        "features.contour_profile",
        "256 mẫu bán kính đường bao, chia cho bán kính trung bình.",
    ),
    (
        6,
        "fourier",
        "Fourier Descriptor",
        10,
        "features.fourier_descriptor",
        "Độ lớn hệ số Fourier F2–F11, chuẩn theo |F1|.",
    ),
    (
        7,
        "glcm",
        "Regional GLCM",
        320,
        "features.glcm",
        "8 vùng × 2 khoảng cách × 4 hướng × 5 thống kê; 32 mức xám.",
    ),
    (
        8,
        "lbp",
        "Uniform LBP",
        59,
        "features.uniform_lbp",
        "Histogram Uniform LBP (P=8, R=1) chỉ trên tâm có lân cận thuộc mask.",
    ),
)

# Description is kept close to the schema. install() checks that every physical
# column is documented, so future schema changes cannot silently omit one.
COLUMNS = {
    "configuration": {
        "key": "Tên tham số cấu hình; khóa chính.",
        "value": "Giá trị tham số dạng TEXT/JSON; gồm feature_spec, texture_spec, feature_version, image_folder.",
    },
    "images": {
        "id": "Mã ảnh nội bộ; khóa chính, được features.image_id tham chiếu.",
        "filename": "Tên tệp PNG duy nhất trong thư mục ảnh kho; dùng để hiển thị và loại chính ảnh truy vấn.",
        "width": "Chiều rộng ảnh kho đã chuẩn hóa, đơn vị pixel (hiện là 640).",
        "height": "Chiều cao ảnh kho đã chuẩn hóa, đơn vị pixel (hiện là 320).",
        "mask_area": "Số pixel cá trong mask nhị phân sau làm sạch.",
        "bbox_x0": "Tọa độ x mép trái hộp bao cá; gốc tọa độ ở góc trên trái.",
        "bbox_y0": "Tọa độ y mép trên hộp bao cá.",
        "bbox_x1": "Tọa độ x mép phải hộp bao cá theo quy ước lát cắt Python (không gồm x1).",
        "bbox_y1": "Tọa độ y mép dưới hộp bao cá theo quy ước lát cắt Python (không gồm y1).",
    },
    "features": {
        "image_id": "Khóa chính đồng thời là khóa ngoại tới images.id; một bộ đặc trưng cho mỗi ảnh.",
        "hsv_hist": "JSON 192 số: histogram HSV toàn vùng cá, 12×4×4, tổng bằng 1.",
        "color_moments": "JSON 9 số: ba moment màu cho ba kênh RGB/255.",
        "spatial_hsv": "JSON 1152 số: sáu histogram HSV 192 chiều theo R1–R6, hàng trên trước.",
        "region_pixel_counts": "JSON 6 số nguyên: số pixel cá ở từng vùng Spatial HSV R1–R6.",
        "aspect_ratio": "Tỷ số chiều rộng/chiều cao của hộp bao cá.",
        "solidity": "Tỷ số diện tích mask trên diện tích bao lồi.",
        "extent": "Tỷ số diện tích mask trên diện tích hộp bao.",
        "hull_area": "Diện tích bao lồi; số đo phụ trợ cho solidity, không thuộc vector 2.001 chiều.",
        "contour_profile": "JSON 256 số: biên dạng bán kính đã chuẩn hóa.",
        "fourier_descriptor": "JSON 10 số: độ lớn F2–F11 chuẩn theo |F1|.",
        "f1_abs": "Độ lớn |F1| tham chiếu của Fourier; phụ trợ, không thuộc vector 2.001 chiều.",
        "glcm": "JSON 320 số: thống kê GLCM theo vùng, khoảng cách, hướng, rồi ASM/Contrast/Homogeneity/Correlation/Entropy.",
        "uniform_lbp": "JSON 59 số: histogram Uniform LBP, tổng bằng 1.",
        "glcm_pair_counts": "JSON 64 số: số cặp pixel hợp lệ cho 8 vùng × 2 khoảng cách × 4 hướng.",
        "lbp_valid_centers": "Số tâm pixel hợp lệ dùng để tính LBP.",
        "glcm_fallback_count": "Số tổ hợp GLCM thiếu cặp pixel, được ghi năm thống kê bằng 0; từ 0 đến 64.",
    },
    "gallery_masks": {
        "image_id": "Khóa chính và khóa ngoại tới images.id; một mask cho mỗi ảnh kho.",
        "mask_png": "Ảnh mask PNG 8-bit trong CSDL; trắng là cá, đen là nền.",
        "image_sha256": "SHA-256 của tệp ảnh đã dùng để tạo mask.",
        "mask_sha256": "SHA-256 của chính byte PNG mask đã lưu.",
        "mask_area": "Số pixel trắng; phải bằng images.mask_area.",
        "method": "Quy tắc phân đoạn ảnh kho, hiện là white_threshold_245_largest_fill.",
        "created_at": "Thời điểm ghi mask theo UTC.",
    },
    "index_versions": {
        "version_id": "Định danh bất biến của một bản công bố v3, ghép từ mã băm dữ liệu.",
        "created_at": "Thời điểm công bố UTC.",
        "base_signature_sha256": "Mã băm quy tắc trích sáu nhóm cơ bản.",
        "texture_signature_sha256": "Mã băm quy tắc GLCM/LBP.",
        "dataset_sha256": "Mã băm danh sách ảnh và vector dùng trong bản công bố.",
        "image_count": "Số ảnh trong bản công bố.",
        "feature_count": "Số bộ đặc trưng trong bản công bố.",
        "mask_count": "Số mask ảnh kho được kiểm chứng khi công bố.",
        "total_dimensions": "Tổng số chiều đặc trưng; v3 là 2.001.",
        "active": "1 nếu là bản công bố đang dùng để ghi lịch sử truy vấn.",
    },
    "index_entries": {
        "version_id": "Thành phần khóa chính ghép; khóa ngoại tới index_versions.",
        "image_id": "Thành phần khóa chính ghép; khóa ngoại tới images.",
        "filename": "Tên ảnh tại thời điểm công bố.",
        "image_sha256": "Mã băm byte ảnh tại thời điểm công bố.",
        "mask_sha256": "Mã băm mask ảnh kho tại thời điểm công bố.",
        "feature_sha256": "Mã băm byte JSON vector thô được lưu trong bản chụp.",
        "raw_vector": "JSON 2.001 số: bản chụp bất biến của tám nhóm đặc trưng thô.",
    },
    "retrieval_history": {
        "query_id": "Khóa chính tự tăng của lượt tìm kiếm.",
        "version_id": "Khóa ngoại tới bản công bố chỉ mục đã dùng.",
        "weighting_mode": "Tên cách chia trọng số; trọng số thực tế nằm trong weights_json.",
        "query_filename": "Tên tệp ảnh truy vấn, có thể do người dùng đặt.",
        "query_sha256": "SHA-256 byte ảnh truy vấn để nhận diện lại mà không nhúng ảnh vào DB.",
        "query_path": "Đường dẫn tương đối đến bản lưu ảnh trong data/query_history/.",
        "query_vector_json": "JSON 2.001 số theo thứ tự tám nhóm; NULL với lịch sử cũ chưa có vector.",
        "query_vector_sha256": "SHA-256 của query_vector_json; NULL nếu lịch sử cũ chưa có vector.",
        "preprocessing_mode": "white hoặc rmbg; nhánh tách nền thực tế.",
        "preprocessing_json": "Tham số RMBG, căn ảnh và đường dẫn mask/ảnh chuẩn tại thời điểm truy vấn.",
        "weights_json": "Bản sao tám trọng số đã dùng ở lượt này.",
        "scales_json": "Các phân vị P90 khoảng cách theo từng nhóm, được tính riêng cho lượt này.",
        "execution_ms": "Thời gian xử lý của lượt tìm kiếm, đơn vị mili giây; NULL nếu không đo.",
        "created_at": "Thời điểm ghi lượt tìm kiếm UTC.",
    },
    "retrieval_results": {
        "query_id": "Thành phần khóa chính ghép; khóa ngoại tới retrieval_history.",
        "rank": "Thứ hạng 1–5; thành phần khóa chính ghép.",
        "image_id": "Khóa ngoại tới ảnh kho được trả về.",
        "raw_distances_json": "Tám khoảng cách thô theo nhóm của ứng viên.",
        "normalized_distances_json": "Tám khoảng cách sau chia P90 của lượt truy vấn.",
        "contributions_json": "Từng tích trọng số × khoảng cách chuẩn hóa; tổng bằng total_distance.",
        "total_distance": "Tổng khoảng cách có trọng số; càng nhỏ càng gần.",
        "similarity_percent": "100×(1−total_distance), giới hạn 0–100; không phải xác suất đúng loài.",
    },
    "evaluation_runs": {
        "evaluation_id": "Khóa chính tự tăng của một cấu hình đánh giá.",
        "version_id": "Khóa ngoại tới bản công bố chỉ mục v3.",
        "method": "Tên cách chia trọng số được đánh giá.",
        "query_count": "Số truy vấn có ít nhất một ảnh khác cùng loài.",
        "top1": "Tỷ lệ hạng 1 cùng loài.",
        "hit_at_5": "Tỷ lệ truy vấn có ít nhất một ảnh cùng loài trong Top 5.",
        "precision_at_5": "Tỷ lệ ảnh cùng loài trong năm vị trí đầu.",
        "recall_at_5": "Trung bình recall của mỗi truy vấn ở Top 5.",
        "map_at_5": "Trung bình average precision đến hạng 5.",
        "mrr_at_5": "Trung bình nghịch đảo hạng ảnh cùng loài đầu tiên trong Top 5.",
        "csv_path": "Đường dẫn CSV chi tiết của lần đánh giá.",
        "evaluation_rule": "Quy tắc tập truy vấn và loại chính ảnh truy vấn.",
        "created_at": "Thời điểm ghi kết quả đánh giá UTC.",
    },
}

SCHEMA = (Path(__file__).with_name("schema_v3.sql")).read_text(encoding="utf-8")


def validate_version(connection: sqlite3.Connection) -> None:
    settings = dict(connection.execute("SELECT key,value FROM configuration"))
    if (
        settings.get("feature_version") != "v3"
        or settings.get("feature_spec") != V3_SIGNATURE
        or settings.get("texture_spec") != V3_TEXTURE_SIGNATURE
    ):
        raise ValueError("Chỉ bổ sung tài liệu cho DB v3 đã có đủ chữ ký đặc trưng và kết cấu")


def install(connection: sqlite3.Connection) -> None:
    """Install the normalized v3 layout without changing the core search rows."""
    validate_version(connection)
    if sum(group[3] for group in GROUPS) != 2001:
        raise ValueError("Danh mục nhóm đặc trưng v3 phải có tổng 2.001 chiều")
    if connection.execute("""
        SELECT 1 FROM sqlite_master WHERE type='table'
        AND name IN ('feature_groups','column_dictionary','ranking_profiles') LIMIT 1
    """).fetchone():
        raise ValueError("DB còn schema 13 bảng; chạy migrate_database_v3.py trước")
    image_columns = {row[1] for row in connection.execute("PRAGMA table_info(images)")}
    if {"species_id", "species_name"} & image_columns or connection.execute("""
            SELECT 1 FROM sqlite_master WHERE type='table' AND name='species'
    """).fetchone():
        raise ValueError("DB v3 còn dữ liệu phân loại; chạy migrate_database_v3.py trước")
    connection.executescript(SCHEMA)
    for table, descriptions in COLUMNS.items():
        columns = connection.execute(f"PRAGMA table_info({table})").fetchall()
        actual = {row[1] for row in columns}
        if actual != set(descriptions):
            raise ValueError(
                f"Tài liệu cột {table} không khớp schema: "
                f"thiếu {sorted(actual - set(descriptions))}, "
                f"thừa {sorted(set(descriptions) - actual)}"
            )


def column_dictionary(connection: sqlite3.Connection, table: str) -> list[dict]:
    """Describe physical columns directly from schema and source notes, no table copy."""
    if table not in COLUMNS:
        return []
    return [
        {
            "Cột": row[1],
            "Kiểu": row[2],
            "Bắt buộc": bool(row[3] or row[5]),
            "Giải thích": COLUMNS[table][row[1]],
        }
        for row in connection.execute(f"PRAGMA table_info({table})")
    ]


def summary(connection: sqlite3.Connection) -> dict:
    validate_version(connection)
    images, features, complete = connection.execute("""
        SELECT (SELECT COUNT(*) FROM images), (SELECT COUNT(*) FROM features),
               (SELECT COALESCE(SUM(complete_v3),0) FROM v_feature_quality)
    """).fetchone()
    return {
        "version": "v3",
        "images": images,
        "features": features,
        "complete_v3": complete,
        "gallery_masks": connection.execute("SELECT COUNT(*) FROM gallery_masks").fetchone()[0],
        "snapshots": connection.execute("SELECT COUNT(*) FROM index_entries").fetchone()[0],
        "query_history": connection.execute("SELECT COUNT(*) FROM retrieval_history").fetchone()[0],
        "query_vectors": connection.execute("""
                SELECT COUNT(*) FROM retrieval_history WHERE query_vector_json IS NOT NULL
            """).fetchone()[0],
        "evaluation_runs": connection.execute("SELECT COUNT(*) FROM evaluation_runs").fetchone()[0],
        "dimensions": sum(group[3] for group in GROUPS),
        "documented_columns": sum(map(len, COLUMNS.values())),
        "foreign_key_errors": len(connection.execute("PRAGMA foreign_key_check").fetchall()),
        "integrity": connection.execute("PRAGMA integrity_check").fetchone()[0],
    }


def main(db_path: Path, apply: bool) -> None:
    if not db_path.is_file():
        raise SystemExit(f"Không tìm thấy CSDL: {db_path}")
    with sqlite3.connect(db_path) as connection:
        connection.execute("PRAGMA foreign_keys=ON")
        if apply:
            install(connection)
        result = summary(connection)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features_v3.sqlite"))
    parser.add_argument("--apply", action="store_true", help="Tạo/cập nhật các bảng mô tả và view")
    args = parser.parse_args()
    main(args.db, args.apply)
