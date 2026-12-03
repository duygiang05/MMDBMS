# Tìm kiếm ảnh cá tương đồng

Dự án tìm 5 ảnh cá gần nhất với ảnh truy vấn trong bộ 1.000 ảnh. Hệ thống dùng tám nhóm đặc trưng về màu, hình dạng và kết cấu đã lưu trong SQLite. Ảnh trùng nội dung với ảnh truy vấn được loại khỏi kết quả, kể cả khi đổi tên file. Điểm phần trăm thể hiện độ gần theo trọng số, không phải xác suất cùng loài.

## Cài đặt trên Windows

Cài Python 3.12, mở PowerShell tại thư mục dự án rồi chạy:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
```

Với ảnh nền không trắng, ứng dụng cần model [BRIA RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0). Hãy đăng nhập Hugging Face, xin/chấp nhận quyền truy cập trên trang model, rồi đăng nhập trên máy:

```powershell
& .\.venv\Scripts\hf.exe auth login
```

Không đưa token vào mã nguồn hoặc gửi qua chat. Lần đầu dùng ảnh nền màu, chương trình cần tải checkpoint; các lần sau dùng lại model trong tiến trình. Máy không có GPU vẫn chạy bằng CPU. Nếu muốn dùng NVIDIA CUDA, cài bản `torch` và `torchvision` phù hợp theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) và kiểm tra:

```powershell
& .\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

Ứng dụng tự dùng GPU khi PyTorch nhận được CUDA, còn không thì dùng CPU. Có thể buộc CPU bằng `$env:FISH_RMBG_DEVICE = 'cpu'` trước khi khởi động.

## Chạy ứng dụng

Giao diện chính là Streamlit:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& .\.venv\Scripts\python.exe -m streamlit run .\src\streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Mở `http://127.0.0.1:8501`, tải một ảnh rồi bấm **Tìm kiếm**. App chỉ dùng DB v3 và trọng số cố định `all_equal` (mỗi nhóm trong tám nhóm chiếm 12,5%); ảnh truy vấn hiện ngay, năm ảnh kết quả được xếp từ hạng 1 đến 5 ở bên dưới. Bên dưới kết quả có **Xem mask và các bước xử lý** và **Xem khoảng cách của 5 kết quả**. App không hiển thị CSDL hay các lựa chọn cấu hình truy vấn. Ảnh trung gian và kết quả cũng được lưu trong `outputs/search/streamlit/v3/`.

Ảnh nền không trắng tự dùng RMBG đầu vào 256 × 256 trên CPU hoặc 1024 × 1024 trên GPU. Thời gian thực tế tùy máy và ảnh; lần đầu còn có thời gian tải và nạp model. Ảnh nền trắng không nạp RMBG.

CLI v3 cho phép lưu CSV và ảnh ghép để đưa vào báo cáo:

```powershell
& .\.venv\Scripts\python.exe .\src\search_fish.py 'C:\duong-dan\anh-ca.jpg' --db .\data\fish_features_v3.sqlite --feature-version v3 --weighting all_equal
```

CLI lưu `outputs/search/search_details.csv`, `outputs/search/search_top5.jpg` và các ảnh trung gian trong `outputs/search/preprocessed/`. Không cần xây lại SQLite để tìm kiếm.

Với ảnh nền trắng, truy vấn và xây CSDL dùng chung `segment_fish()`: ngưỡng RGB 245, giữ thành phần liên thông 8 hướng lớn nhất rồi lấp lỗ. Mask được dùng trực tiếp để trích đặc trưng, không làm trơn Gaussian riêng ở nhánh truy vấn. Với cùng ảnh RGB 640 × 320, hai luồng cho cùng mask và tám vector; ảnh cần đổi kích thước hoặc nén lại có thể cho kết quả khác do pixel đầu vào thay đổi.

## Thử nghiệm đặc trưng v2 và v3

DB v1 `data/fish_features.sqlite` giữ nguyên làm mốc. V2 nằm trong `data/fish_features_v2.sqlite`; v3 nằm trong `data/fish_features_v3.sqlite`. Streamlit chỉ tìm kiếm bằng v3; các bản v1/v2 vẫn dùng được qua CLI để đánh giá đối chiếu. Mỗi bản có chữ ký cấu hình riêng và chương trình từ chối trộn DB với vector truy vấn khác phiên bản.

**Cấu trúc CSDL v3 để xem và trình bày:** [Sơ đồ quan hệ, từ điển 87 cột, 9 bảng, 4 view và SQL demo](docs/database_v3.md). V3 lưu 1.000 ảnh, đặc trưng, mask PNG, bản chụp vector 2.001 chiều, lịch sử Top 5, vector truy vấn mới và các lần đánh giá. DB v3 không có bảng hay cột phân loại loài; chương trình đánh giá chỉ đọc nhãn từ tên tệp khi tính chỉ số. Xem bảng, cột, mask và lịch sử truy vấn bằng DB Browser for SQLite hoặc các câu SQL trong tài liệu; app tìm kiếm không mở CSDL trực tiếp. Bản DB chuẩn bị cho GitHub có lịch sử truy vấn trống; sau lần tìm kiếm đầu tiên, app tự ghi truy vấn, vector và Top 5. Để chuyển một DB v3 cũ sang lược đồ này, chạy `& .\.venv\Scripts\python.exe .\src\migrate_database_v3.py --db .\data\fish_features_v3.sqlite`; script tự sao lưu trong `outputs/database/` và kiểm tra dữ liệu trước khi thay DB.

Ảnh PNG xây DB v3 không cần tên chứa loài; CSV tìm kiếm v3 cũng không có cột loài. Riêng đánh giá theo chỉ số cùng loài trên bộ ảnh hiện tại cần quy ước tên `species_<mã>_...` để suy ra nhãn ngoài DB.

Kiểm toán toàn bộ dữ liệu v3 trước khi trình bày bằng `& .\.venv\Scripts\python.exe .\src\database_lifecycle.py --db .\data\fish_features_v3.sqlite --audit`. Lệnh đối chiếu ảnh gốc, mask, vector bản chụp và khóa ngoại, chỉ đọc CSDL. Nếu có lịch sử cũ trỏ đến ảnh theo đường dẫn tuyệt đối, chạy một lần `& .\.venv\Scripts\python.exe .\src\database_lifecycle.py --db .\data\fish_features_v3.sqlite --archive-history`.

Trước khi đưa DB lên GitHub, chạy `& .\.venv\Scripts\python.exe .\scripts\prepare_github_db.py`. Script sao lưu bản đầy đủ vào `outputs/database/` (Git bỏ qua), xóa lịch sử truy vấn cá nhân khỏi DB phát hành, giữ đủ 1.000 ảnh/vector/mask và các lần đánh giá, rồi đổi đường dẫn ảnh thành `images` tương đối. Chạy lại sau khi demo tạo thêm lịch sử truy vấn và trước khi `git add`. Ảnh truy vấn ở `data/query_history/` cũng được Git bỏ qua.

| Nhóm | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| HSV toàn ảnh | 192 | 192 | 192 |
| Color Moments | 9 | 9 | 9 |
| Spatial HSV | 1.152 | 288 | 1.152 |
| Geometry | 3 | 3 | 3 |
| Contour Profile | 256 | 256 | 256 |
| Fourier | 10 | 10 | 10 |
| GLCM | 20 | 320 | 320 |
| Uniform LBP | 59 | 59 | 59 |
| **Tổng** | **1.701** | **1.137** | **2.001** |

Spatial v2 giữ lưới 3 × 2 trên bounding box, thứ tự R1–R6 theo hàng, mỗi vùng dùng histogram HSV 8 × 3 × 2 và chuẩn L1 nếu có pixel cá. Vùng không có pixel được ghi 48 số 0. GLCM v2 chia bounding box thành 4 × 2 vùng theo hàng; mỗi vùng duyệt khoảng cách 1 rồi 2 và bốn offset `(0,1), (-1,1), (-1,0), (-1,-1)`. Mỗi ma trận 32 × 32 chỉ đóng góp năm thống kê `ASM, Contrast, Homogeneity, Correlation, Entropy`. Chỉ đếm cặp khi cả hai pixel thuộc mask và cùng vùng. Tổ hợp không có cặp được ghi năm số 0; số cặp và số fallback được lưu trong `glcm_pair_counts`, `glcm_fallback_count`. V3 dùng chính GLCM này và giữ Spatial HSV 1.152 chiều cùng sáu nhóm còn lại đúng như v1.

Xây DB mới từ 1.000 ảnh gốc (không chạy các lệnh này với đường dẫn DB v1):

```powershell
& .\.venv\Scripts\python.exe .\src\build_database.py .\data\images --db .\data\fish_features_v2.sqlite --version v2
& .\.venv\Scripts\python.exe .\src\backfill_texture.py .\data\images --db .\data\fish_features_v2.sqlite --version v2
& .\.venv\Scripts\python.exe .\src\build_database.py .\data\images --db .\data\fish_features_v3.sqlite --version v3
& .\.venv\Scripts\python.exe .\src\backfill_texture.py .\data\images --db .\data\fish_features_v3.sqlite --version v3
```

Đánh giá công bằng với cùng cấu hình `family_equal` và cùng 1.000 ảnh truy vấn (mỗi lượt loại chính ảnh đó):

```powershell
& .\.venv\Scripts\python.exe .\src\evaluate_retrieval.py --db .\data\fish_features.sqlite --csv .\outputs\evaluation\v1.csv
& .\.venv\Scripts\python.exe .\src\evaluate_retrieval.py --db .\data\fish_features_v2.sqlite --csv .\outputs\evaluation\v2.csv
& .\.venv\Scripts\python.exe .\src\evaluate_retrieval.py --db .\data\fish_features_v3.sqlite --csv .\outputs\evaluation\v3.csv
```

Tìm thử bằng CLI để đối chiếu DB v2/v3:

```powershell
& .\.venv\Scripts\python.exe .\src\search_fish.py .\data\images\species_101_cheilinus_chlorourus_946.png --db .\data\fish_features_v2.sqlite --feature-version v2 --weighting family_equal --csv .\outputs\search\v2_details.csv --preview .\outputs\search\v2_top5.jpg
& .\.venv\Scripts\python.exe .\src\search_fish.py .\data\images\species_101_cheilinus_chlorourus_946.png --db .\data\fish_features_v3.sqlite --feature-version v3 --weighting all_equal --csv .\outputs\search\v3_details.csv --preview .\outputs\search\v3_top5.jpg
```

Giao diện Tkinter cũ nằm trong `src/legacy/tk_demo.py`; lệnh `python src/demo_gui.py --db data/fish_features_v3.sqlite` vẫn dùng được nếu cần đối chiếu giao diện trước đây. Tkinter còn có lựa chọn trọng số riêng, không phải giao diện chính.

Các chỉ số Top1, Hit@5, P@5, Recall@5, mAP@5 dùng nhãn loài để đối chiếu; đây không phải thước đo duy nhất cho mức giống nhau về hình dạng.

### Kết quả kiểm chứng trên bộ dữ liệu hiện có

Ba DB có cùng 1.000 ảnh, 323 loài; 939 ảnh thuộc loài có từ hai mẫu được đánh giá trên cùng tập tên file. Bảng dưới dùng cùng trọng số `family_equal`, loại chính ảnh truy vấn và tính chỉ số trung bình trên 939 lượt. Đây là kết quả đánh giá cũ, chưa phải số liệu của `all_equal` hiện dùng trong app:

| Cấu hình | Top1 | Hit@5 | P@5 | Recall@5 | mAP@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 0,234 | 0,453 | 0,117 | 0,211 | 0,147 |
| v2 | 0,257 | 0,464 | 0,125 | 0,220 | 0,160 |
| v3 | 0,263 | 0,473 | 0,127 | 0,225 | 0,163 |

Trên máy chạy thử, xây phần ảnh/màu/hình v2 mất 47,52 giây, nạp GLCM/LBP mất 38,06 giây (tổng 85,58 giây). SQLite v1: 21.495.808 byte (20,50 MiB); v2: 20.119.552 byte (19,19 MiB). Trong 64.000 tổ hợp GLCM của 1.000 ảnh, có 8 fallback trên một ảnh. Không có ảnh bị bỏ sót hoặc vector NaN/Inf. Hash SHA-256 DB v1 trước và sau quá trình xây v2 giống nhau.

Trên lượt xây v3, phần ảnh/màu/hình mất 62,55 giây, GLCM/LBP mất 63,17 giây (tổng 125,72 giây). File SQLite sau khi bổ sung mask, bản chụp vector và lịch sử demo: 57.368.576 byte (54,71 MiB); bản sao trước khi mở rộng: 27.160.576 byte (25,90 MiB). Bản DB v3 đã làm sạch để phát hành hiện là 56.832.000 byte (54,20 MiB). V3 cũng có 8 fallback trong 64.000 tổ hợp GLCM; không có ảnh lỗi. Kết quả v3 nhỉnh hơn v1/v2 trên bộ ảnh kho này, nhưng mức chênh nhỏ và đánh giá này không bao gồm ảnh nền tự nhiên mới.

Đánh giá này lấy vector ảnh kho đã lưu làm truy vấn, nên không đo riêng sai số từ tách nền và căn ảnh truy vấn mới. Ảnh nền tự nhiên vẫn phụ thuộc chất lượng RMBG và hướng căn; kiểm tra mask/ảnh chuẩn trước khi dùng kết quả. Số liệu trên chỉ phản ánh bộ ảnh và cấu hình thử nghiệm này.

## Luồng xử lý

1. Đọc ảnh truy vấn và kiểm tra nền. Ảnh nền trắng dùng nhánh tách nền sáng hiện có.
2. Ảnh nền không trắng dùng RMBG-2.0 để tạo alpha, chuyển thành mask nhị phân, giữ vùng liên thông chính và lấp lỗ. Model chỉ nạp một lần trong mỗi tiến trình.
3. Dùng ảnh RGB gốc và mask để xác định trục/đầu cá, xoay, căn giữa vào khung trắng 640 × 320.
4. Trích tám nhóm đặc trưng: HSV, Color Moments, Spatial HSV, Geometry, Contour Profile, Fourier, GLCM và LBP. So sánh với các vector trong SQLite, áp dụng trọng số và trả Top 5.

Ảnh nên có một con cá nhìn ngang. Nếu mask sai ở nền phức tạp hoặc nhiều đối tượng, dùng công cụ `normalize_fish.py` hay `align_query.py` để xử lý thủ công. GrabCut vẫn có trong công cụ chuẩn hóa thủ công. Quy trình tìm kiếm tự động không quay lại GrabCut khi model thiếu hoặc không truy cập được.

## Cấu trúc mã nguồn

| Vị trí | Vai trò |
| --- | --- |
| `src/streamlit_app.py` | Giao diện web chính, upload và hiển thị kết quả |
| `src/retrieval_service.py`, `src/search_fish.py` | Luồng truy vấn dùng chung và CLI; kiểm tra phiên bản DB, chuẩn hóa khoảng cách, xếp hạng |
| `src/query_background.py`, `src/normalize_fish.py`, `src/preview_mask.py` | RMBG, căn cá, mask ảnh kho và công cụ sửa thủ công |
| `src/extract_*.py` | Tám nhóm đặc trưng; `extract_texture.py` là GLCM vùng 320 chiều, `extract_lbp.py` là LBP dùng chung |
| `src/build_database.py`, `src/backfill_texture.py`, `src/evaluate_retrieval.py` | Xây DB và đánh giá; nhận v1/v2/v3 để tái lập thí nghiệm |
| `src/database_lifecycle.py`, `src/document_database.py`, `src/schema_v3*.sql`, `src/migrate_database_v3.py` | Lược đồ, lịch sử và kiểm toán DB v3 |
| `src/legacy/` | GLCM v1, Spatial HSV v2 và giao diện Tkinter cũ; `src/demo_gui.py` chỉ giữ lệnh chạy tương thích |
| `src/audit_*.py`, `src/make_contact_sheet.py` | Công cụ kiểm tra ảnh và xuất bảng ảnh |
| `src/align_query.py`, `src/demo_gui.py` | Lệnh tương thích cho hai công cụ cũ nằm trong `src/legacy/` |
| `data/images/`, `data/fish_features_v3.sqlite` | 1.000 ảnh gốc và DB cần để chạy app v3 |
| `data/fish_features.sqlite`, `data/optimized_weights.json` | Mốc v1 để đối chiếu; DB v2 giữ cục bộ, không cần cho app v3 |
| `tests/` | Kiểm tra pipeline, loại ảnh trùng và Streamlit |
| `outputs/` | Kết quả chạy cục bộ; Git bỏ qua |

Các công cụ tạo chỉ mục và đánh giá chỉ cần khi chuẩn bị bộ dữ liệu hoặc kiểm tra kết quả:

```powershell
& .\.venv\Scripts\python.exe .\src\audit_dataset.py .\data\images
& .\.venv\Scripts\python.exe .\src\audit_masks.py .\data\images
& .\.venv\Scripts\python.exe .\src\build_database.py .\data\images --db .\outputs\rebuilt_v1.sqlite --version v1
& .\.venv\Scripts\python.exe .\src\backfill_texture.py .\data\images --db .\outputs\rebuilt_v1.sqlite --version v1
& .\.venv\Scripts\python.exe .\src\evaluate_retrieval.py --db .\data\fish_features.sqlite
```

Khi chỉ tìm kiếm, dùng SQLite có sẵn; không cần chạy các lệnh tạo chỉ mục. Lệnh ví dụ xây lại v1 dùng một file riêng trong `outputs/`, giữ DB v1 gốc làm mốc.

Muốn kiểm tra mã sau khi sửa:

```powershell
& .\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe -B -m compileall -q src tests
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
& .\.venv\Scripts\python.exe -m ruff check src tests scripts
& .\.venv\Scripts\python.exe -m ruff format --check src tests scripts
```

Các test RMBG dùng alpha giả lập, không thay cho kiểm tra trực quan với checkpoint thật. Khi dùng ảnh nền tự nhiên, mở mask và ảnh 640 × 320 để kiểm tra vây, đuôi và râu trước khi diễn giải kết quả.
