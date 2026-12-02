# Mã lưu để tái lập v1/v2

- `texture_v1.py`: GLCM toàn ảnh 20 chiều của v1. Uniform LBP đã tách ra
  `../extract_lbp.py` vì cả ba phiên bản dùng cùng một thuật toán.
- `spatial_hsv_v2.py`: Spatial HSV 288 chiều chỉ dùng trong v2.
- `tk_demo.py`: giao diện Tkinter trước Streamlit. Chạy qua
  `python src/demo_gui.py` để giữ đúng đường dẫn import.
- `align_query.py`: thuật toán căn ảnh thủ công trước luồng `normalize_fish.py`;
  chạy qua `python src/align_query.py` nếu cần tái lập.
- `segment_sam3.py`: công cụ SAM 3 thử nghiệm, phụ thuộc model cài riêng;
  không thuộc luồng RMBG của app chính.

Các mô đun này vẫn được gọi khi xây hoặc đánh giá DB v1/v2; không xóa hoặc đổi
thuật toán nếu còn cần tái lập kết quả cũ. Ứng dụng Streamlit chính dùng v3,
Spatial HSV 1.152 chiều và GLCM vùng 320 chiều trong `../extract_texture.py`.
