# Cơ sở dữ liệu tìm kiếm ảnh cá v3

V3 dùng **SQLite với 9 bảng vật lý, 4 view và 87 cột**. DB không có bảng hoặc cột phân loại loài. 1.000 ảnh, vector 2.001 chiều, trọng số và thuật toán xếp hạng giữ nguyên. Tên tệp gốc vẫn được giữ để hiển thị và loại chính ảnh truy vấn; mã loài trong tên tệp chỉ được đọc khi đánh giá ngoại tuyến.

## Quan hệ chính

```mermaid
erDiagram
    images ||--|| features : "1 ảnh có 1 bộ đặc trưng"
    images ||--o| gallery_masks : "mask PNG"
    index_versions ||--o{ index_entries : "bản chụp chỉ mục"
    images ||--o{ index_entries : "ảnh trong bản chụp"
    index_versions ||--o{ retrieval_history : "bản dùng để tìm"
    retrieval_history ||--|{ retrieval_results : "Top 5"
    images ||--o{ retrieval_results : "ảnh kết quả"
    index_versions ||--o{ evaluation_runs : "đánh giá"
```

`configuration` lưu chữ ký phiên bản và đường dẫn ảnh; không cần liên kết khóa ngoại. Các quan hệ còn lại dùng khóa ngoại vật lý SQLite, với `PRAGMA foreign_keys=ON` khi ghi.

## Chín bảng: nhiệm vụ và khóa

| Bảng | Khóa và dữ liệu chính | Vai trò |
|---|---|---|
| `configuration` | `key` → `value` | Chữ ký thuật toán v3, chặn đọc nhầm DB v1/v2. |
| `images` | `id` PK; `filename` UNIQUE, kích thước, diện tích mask, bounding box | Ảnh kho đã chuẩn hóa, không có cột phân loại. `bbox_x1/y1` là biên không bao gồm. |
| `features` | `image_id` PK/FK; tám nhóm vector và số đo phụ | Một hàng đặc trưng cho một ảnh kho. |
| `gallery_masks` | `image_id` PK/FK; `mask_png`, `image_sha256`, `mask_sha256`, `mask_area`, `method`, `created_at` | Mask kho có thể xem và kiểm chứng. |
| `index_versions` | `version_id` PK; mã băm chữ ký, `dataset_sha256`, số ảnh/vector/mask, `total_dimensions`, `active` | Một lần công bố chỉ mục; chỉ một bản active. |
| `index_entries` | `(version_id,image_id)` PK/FK; tên ảnh, mã băm ảnh/mask/vector, `raw_vector` | Bản chụp bất biến của vector 2.001 chiều. |
| `retrieval_history` | `query_id` PK; `version_id` FK; tên, mã băm và đường dẫn ảnh truy vấn; `query_vector_json`, `query_vector_sha256`; chế độ tiền xử lý, trọng số, P90, thời gian | Một lượt tìm kiếm có vector truy vấn thực tế. |
| `retrieval_results` | `(query_id,rank)` PK; `image_id` FK; khoảng cách thô, chuẩn hóa, đóng góp từng nhóm, tổng khoảng cách, độ gần % | Năm ảnh kết quả có thứ hạng và giải thích. |
| `evaluation_runs` | `evaluation_id` PK; `version_id` FK; phương pháp, số truy vấn, Top1, Hit@5, P@5, Recall@5, mAP@5, MRR@5, CSV và quy tắc | Kết quả đánh giá dùng trong báo cáo. |

Bốn bảng từ bản 13 bảng đã bỏ: `species` không phục vụ tìm kiếm tương tự; `feature_groups` lặp đặc tả trong mã; `column_dictionary` lặp schema; `ranking_profiles` lặp `weights_json` của từng lượt. Hai cột `images.species_id` và `images.species_name` cùng view `v_species_summary` cũng đã bỏ. Từ điển 87 cột được tạo từ `PRAGMA table_info` và chú thích trong `src/document_database.py`; `install()` báo lỗi nếu thêm cột mà quên mô tả.

`images` chỉ giữ thông tin ảnh; `features` và `gallery_masks` tham chiếu bằng khóa ngoại. `index_entries` chủ ý chụp lại vector của từng lần công bố để đối chiếu lịch sử, nên có trùng lặp có kiểm soát với `features`. Không nên gọi toàn bộ thiết kế là chuẩn hóa 3NF tuyệt đối.

## Tám nhóm đặc trưng

| Thứ tự | Nhóm | Chiều | Cột |
|---:|---|---:|---|
| 1 | HSV toàn ảnh | 192 | `hsv_hist` |
| 2 | Color Moments | 9 | `color_moments` |
| 3 | Spatial HSV 3×2 | 1.152 | `spatial_hsv` |
| 4 | Geometry | 3 | `aspect_ratio`, `solidity`, `extent` |
| 5 | Contour Profile | 256 | `contour_profile` |
| 6 | Fourier | 10 | `fourier_descriptor` |
| 7 | Regional GLCM | 320 | `glcm` |
| 8 | Uniform LBP | 59 | `uniform_lbp` |
| | **Tổng** | **2.001** | |

`region_pixel_counts`, `hull_area`, `f1_abs`, `glcm_pair_counts`, `lbp_valid_centers`, `glcm_fallback_count` là số đo phụ để kiểm tra, không cộng vào chiều vector.

## Bốn view để trình bày

| View | Nội dung |
|---|---|
| `v_fish_dataset` | Ảnh và đặc trưng, nối 1–1. |
| `v_feature_quality` | Số chiều tám nhóm, fallback GLCM, cờ `complete_v3`. |
| `v_index_overview` | Bản chỉ mục công bố và số bản chụp thực tế. |
| `v_retrieval_top5` | Ảnh truy vấn, Top 5, khoảng cách và đóng góp tám nhóm. |

## Vector truy vấn trong lịch sử

CLI, Streamlit và Tkinter v3 đều lưu chính vector 2.001 chiều đã dùng để tính khoảng cách vào `retrieval_history.query_vector_json`, theo thứ tự bảng tám nhóm trên. `query_vector_sha256` kiểm chứng nội dung. Có thể xem vector bằng DB Browser for SQLite hoặc câu SQL; kiểm toán xác nhận đủ chiều, các số hữu hạn và mã băm khớp.

Bản DB phát hành trên GitHub có bảng lịch sử trống để không kèm ảnh truy vấn riêng của máy tạo DB. Sau một lượt tìm kiếm, app sẽ ghi đủ vector và Top 5. Bản sao riêng trong `outputs/database/` vẫn giữ các lượt cũ; trong đó năm lượt trước khi bổ sung tính năng có hai cột vector `NULL` vì lúc ấy chưa lưu vector. Không tạo lại vector giả vì môi trường/model và tham số lúc đó có thể khác.

Ảnh truy vấn gốc lưu ở `data/query_history/`; DB giữ đường dẫn tương đối và mã băm. `preprocessing_json` lưu tham số tiền xử lý, `weights_json` là trọng số thực dùng, `scales_json` là P90 riêng của lượt tìm kiếm. `similarity_percent` là điểm gần theo công thức, không phải xác suất đúng loài.

Chương trình `evaluate_retrieval.py` suy ra nhãn **chỉ trong lúc đánh giá** từ quy ước tên tệp `species_<mã>_...` để tính Top1/Hit@5. Nhãn có thể xuất hiện trong CSV đánh giá, nhưng không được lưu vào bảng ảnh hoặc lịch sử truy vấn. Nếu đổi tên tệp hay dùng bộ ảnh khác quy ước này, phải cung cấp nhãn đánh giá bằng cách khác; tìm kiếm Top 5 vẫn không cần nhãn.

Lệnh xây DB v3 nhận cả tên PNG không có mã loài. Yêu cầu đặt tên theo loài chỉ còn áp dụng cho DB v1/v2 và cho phép tính chỉ số cùng loài khi đánh giá bộ ảnh hiện tại.

## So với PostgreSQL của nhóm hoa

Tài liệu nhóm hoa mô tả bảy bảng PostgreSQL và không có bảng/cột loài. V3 cũng không lưu phân loại trong lược đồ truy vấn. Ba bảng phục vụ riêng demo cá là `configuration` (khóa chữ ký thuật toán), `gallery_masks` (xem và kiểm chứng mask) và `evaluation_runs` (lưu số liệu báo cáo). PostgreSQL có kiểu mảng và phù hợp nhiều người dùng ghi đồng thời. SQLite ở đây mở trực tiếp trên Windows; vector JSON TEXT có kiểm tra chiều và được nạp vào NumPy khi so sánh 1.000 ảnh.

## Lệnh Windows PowerShell

```powershell
& .\outputs\.venv-gpu\Scripts\python.exe .\src\migrate_database_v3.py --db .\data\fish_features_v3.sqlite
& .\outputs\.venv-gpu\Scripts\python.exe .\scripts\prepare_github_db.py
& .\outputs\.venv-gpu\Scripts\python.exe .\src\database_lifecycle.py --db .\data\fish_features_v3.sqlite --audit
& .\outputs\.venv-gpu\Scripts\python.exe -m streamlit run .\src\streamlit_app.py
```

Chỉ cần `migrate_database_v3.py` nếu DB còn lược đồ cũ. Lệnh chuẩn bị GitHub sao lưu DB đầy đủ vào `outputs/database/`, xóa lịch sử truy vấn khỏi bản phát hành, giữ dữ liệu kho và các lần đánh giá; nên chạy lại ngay trước khi commit. DB v1/v2 không bị sửa.

Streamlit chỉ hiển thị luồng tìm kiếm v3. Để thuyết trình CSDL, mở `data/fish_features_v3.sqlite` bằng DB Browser for SQLite và dùng các câu lệnh bên dưới; phần giải thích từng cột nằm trong `src/document_database.py`.

SQL demo trong DB Browser for SQLite (chạy một truy vấn trong app trước khi xem hai câu lệnh lịch sử):

```sql
SELECT name,type FROM sqlite_master
WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY type,name;
SELECT COUNT(*) AS images FROM images;
SELECT COUNT(*) AS complete_vectors FROM v_feature_quality WHERE complete_v3=1;
SELECT * FROM v_index_overview WHERE active=1;
SELECT query_id,query_filename,weighting_mode,
       json_array_length(query_vector_json) AS query_vector_dim,
       substr(query_vector_sha256,1,16) AS vector_hash_start
FROM retrieval_history ORDER BY query_id DESC LIMIT 10;
SELECT query_id,rank,result_filename,total_distance
FROM v_retrieval_top5 ORDER BY query_id DESC,rank LIMIT 5;
SELECT method,query_count,top1,hit_at_5,map_at_5 FROM evaluation_runs;
```

Nếu mở bản sao riêng có lượt cũ, `NULL` ở `query_vector_dim` nghĩa là chưa từng lưu vector, không phải vector 0 chiều.
