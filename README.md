# Tìm kiếm ảnh cá tương đồng

Dự án tìm 5 ảnh cá gần nhất với một ảnh truy vấn theo màu sắc, hình dạng và kết cấu. Nhãn loài dùng để đánh giá kết quả, không tham gia xếp hạng. Điểm phần trăm là độ gần theo trọng số, không phải xác suất cùng loài.

## Cấu trúc

```text
src/                 Mã Python: tiền xử lý, trích đặc trưng, lập chỉ mục, tìm kiếm, đánh giá, GUI
data/images/         1.000 ảnh PNG gốc của bộ dữ liệu
data/fish_features.sqlite  Vector đặc trưng và thông tin ảnh
data/optimized_weights.json  Trọng số thử nghiệm 20/50/30
data/images.zip      Bản nén ảnh gốc
examples/            Ảnh thử nghiệm trên máy cá nhân (không tải lên GitHub)
outputs/             Kết quả chạy được tạo trên máy cá nhân
```

## Chạy từ thư mục gốc dự án

Yêu cầu Python 3.10+ và các thư viện trong `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONIOENCODING = 'utf-8'
python .\src\search_fish.py .\data\images\species_101_cheilinus_chlorourus_946.png --weights-json .\data\optimized_weights.json
python .\src\demo_gui.py --weights-json .\data\optimized_weights.json
```

Lệnh tìm kiếm ghi CSV và ảnh ghép vào `outputs/search/`. GUI ghi vào `outputs/search/gui/`. Muốn thử cấu hình mặc định `family_equal`, bỏ `--weights-json`.

## Tạo lại chỉ mục và đánh giá

```powershell
python .\src\audit_dataset.py .\data\images
python .\src\audit_masks.py .\data\images
python .\src\build_database.py .\data\images --db .\data\fish_features.sqlite
python .\src\backfill_texture.py .\data\images --db .\data\fish_features.sqlite
python .\src\evaluate_retrieval.py --db .\data\fish_features.sqlite
```

`build_database.py` và `backfill_texture.py` mặc định bỏ qua bản ghi đã có. Khi tìm kiếm, chương trình ưu tiên thư mục `data/images` nằm cạnh SQLite, nên bản clone có thể chạy ở vị trí khác. Nếu cần xây lại chỉ mục từ đầu trên máy mới, hãy dùng một file SQLite mới để tránh cấu hình đường dẫn cũ trong cơ sở dữ liệu hiện có.

Khi chọn ảnh nền tự nhiên, lệnh tìm kiếm và GUI tự thử tách đối tượng bằng GrabCut, căn thân nằm ngang và đặt lên nền trắng 640 × 320. Ảnh đã xử lý, mask và overlay được lưu trong thư mục `preprocessed/` cạnh kết quả tìm kiếm. Với nền sáng tương đối đều, chương trình dùng ngưỡng xám; với ảnh vốn có nền trắng, nó giữ cách xử lý cũ.

Tách nền tự động có thể sai nếu ảnh nhiều đối tượng, chủ thể chạm mép, nền phức tạp hoặc không rõ đầu và đuôi. Hãy xem ảnh trong `preprocessed/`; khi cần có thể dùng `src/normalize_fish.py` hoặc `src/align_query.py` với mask hoặc vị trí đầu chỉ định rồi tìm bằng ảnh đã căn. `search_fish.py` hiện tự tách lại mask từ ảnh đã chuẩn hóa; nó chưa nhận trực tiếp mask tạo sẵn. SAM 3 và rembg là các lựa chọn bổ sung, cần cài riêng và có thể cần checkpoint mô hình.

Mã nguồn và bộ ảnh gốc được đưa lên GitHub. File ZIP ảnh trùng dữ liệu, báo cáo, ảnh thử và kết quả chạy được giữ tại máy cá nhân.
