"""Giao diện demo tìm kiếm ảnh cá trên Windows (Tkinter + Pillow).

Đặt cạnh search_fish.py và các file extract_*.py; chạy:
    python src/demo_gui.py --db data/fish_features.sqlite

Ảnh nền tự nhiên được thử tách và căn tự động bằng GrabCut.
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
from PIL import Image

from search_fish import (GROUPS, WEIGHT_OPTIONS, distances, extract_query, load_weights, rank,
                         read_index, save_details, save_preview)


LABELS = {
    "hsv": "HSV toàn cục", "moments": "Color Moment RGB",
    "spatial": "Spatial HSV 3x2", "geometry": "Hình học",
    "profile": "Contour Profile", "fourier": "Fourier Descriptor",
    "glcm": "GLCM", "lbp": "Uniform LBP",
}


def retrieve(query_path: Path, db_path: Path, weighting: str, output_dir: Path,
             index=None, weight_options=None):
    """Trả kết quả cùng phép tính trung gian; dùng chung hàm với CLI."""
    if weight_options is None:
        weight_options = WEIGHT_OPTIONS
    if weighting not in weight_options:
        raise ValueError("Cấu hình trọng số không hợp lệ")
    if index is None:
        index = read_index(db_path)
    images, database, folder = index
    vectors, processed = extract_query(query_path, output_dir / "preprocessed")
    raw = distances(vectors, database)
    eligible = np.array([(folder / name).resolve() != query_path.resolve()
                         for _, name, _, _ in images], dtype=bool)
    if int(eligible.sum()) < 5:
        raise ValueError("CSDL không đủ năm ảnh khác ảnh truy vấn")
    weights = weight_options[weighting]
    normalized, scales, total, similarity = rank(raw, eligible, weights)
    output_dir.mkdir(parents=True, exist_ok=True)
    details = output_dir / "search_details.csv"
    preview = output_dir / "search_top5.jpg"
    order = save_details(details, images, raw, normalized, total, similarity, eligible)
    save_preview(preview, processed, images, order, folder, similarity)
    return {
        "images": images, "folder": folder, "processed": processed,
        "order": order[:5], "raw": raw, "normalized": normalized,
        "scales": scales, "weights": weights, "total": total, "score": similarity,
        "details": details, "preview": preview,
        "compared": int(eligible.sum()),
    }


def launch(db_path: Path, weights_json: Path | None = None):
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        from PIL import ImageTk
    except ImportError as exc:
        raise SystemExit("Python trên máy này chưa có Tkinter/Pillow ImageTk") from exc

    options = dict(WEIGHT_OPTIONS)
    if weights_json is not None:
        options["optimized"] = load_weights(weights_json)
    root = tk.Tk()
    root.title("Tìm kiếm ảnh cá tương đồng - Top 5")
    root.geometry("1210x790")
    root.minsize(1120, 720)
    query_path = tk.StringVar()
    status = tk.StringVar(value="Chọn ảnh truy vấn để bắt đầu.")
    weighting = tk.StringVar(value="optimized" if weights_json is not None else "family_equal")
    state = {"index": None, "result": None, "photos": []}

    container = ttk.Frame(root, padding=12)
    container.pack(fill="both", expand=True)
    ttk.Label(container, text="TÌM KIẾM ẢNH CÁ TƯƠNG ĐỒNG", font=("Arial", 17, "bold")).pack(anchor="w")
    ttk.Label(container, text="Chọn ảnh một con cá. Ảnh nền tự nhiên được thử tách và căn tự động. "
              "Hệ thống trả 5 ảnh gần nhất theo màu, hình dạng và kết cấu.").pack(anchor="w", pady=(2, 10))

    controls = ttk.Frame(container)
    controls.pack(fill="x")
    ttk.Label(controls, text="Ảnh truy vấn:").pack(side="left")
    ttk.Entry(controls, textvariable=query_path, width=65).pack(side="left", fill="x", expand=True, padx=5)

    def choose_image():
        selected = filedialog.askopenfilename(title="Chọn ảnh một con cá",
                    filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp"), ("Mọi file", "*.*")])
        if selected:
            query_path.set(selected)
            status.set(f"Đã chọn: {Path(selected).name}. Nhấn Tìm Top 5.")

    ttk.Button(controls, text="Chọn ảnh", command=choose_image).pack(side="left", padx=4)
    ttk.Combobox(controls, textvariable=weighting, values=list(options),
                 state="readonly", width=15).pack(side="left", padx=4)

    query_frame = ttk.LabelFrame(container, text="Ảnh truy vấn", padding=6)
    query_frame.pack(fill="x", pady=(12, 4))
    query_img = ttk.Label(query_frame, text="Chưa chọn ảnh", width=32)
    query_img.pack(side="left", padx=8)
    query_info = ttk.Label(query_frame, text="CSDL: " + str(db_path), wraplength=850,
                           justify="left")
    query_info.pack(side="left", anchor="center", padx=12)

    results_frame = ttk.LabelFrame(container, text="Năm ảnh giống nhất", padding=5)
    results_frame.pack(fill="x", pady=(8, 6))
    cards = []
    for position in range(5):
        card = ttk.Frame(results_frame, padding=4, width=225)
        card.pack(side="left", expand=True, fill="both")
        img = ttk.Label(card, text=f"#{position + 1}: chờ truy vấn")
        img.pack()
        title = ttk.Label(card, text="", wraplength=205, justify="center")
        title.pack(pady=(5, 2))
        details_button = ttk.Button(card, text="Xem khoảng cách", state="disabled")
        details_button.pack(pady=3)
        cards.append((img, title, details_button))

    details_frame = ttk.LabelFrame(container, text="Kết quả trung gian của ảnh đang chọn", padding=5)
    details_frame.pack(fill="both", expand=True, pady=(8, 5))
    selected_info = ttk.Label(details_frame, text="Chọn một kết quả để xem tám khoảng cách.")
    selected_info.pack(anchor="w", pady=(0, 5))
    columns = ("group", "raw", "p90", "normalized", "weight", "contribution")
    tree = ttk.Treeview(details_frame, columns=columns, show="headings", height=8)
    for name, heading, width in zip(columns,
            ("Đặc trưng", "Khoảng cách gốc", "P90", "Chuẩn hóa", "Trọng số", "Đóng góp"),
            (220, 165, 110, 140, 110, 120)):
        tree.heading(name, text=heading)
        tree.column(name, width=width, anchor="center")
    tree.pack(fill="both", expand=True)

    ttk.Label(container, textvariable=status, wraplength=1160).pack(anchor="w", pady=5)
    ttk.Label(container, text="Điểm % là độ gần theo cấu hình thử nghiệm, không phải xác suất cùng loài.",
              foreground="#5b5b5b").pack(anchor="w")

    def display_details(position):
        result = state["result"]
        if result is None:
            return
        idx = result["order"][position]
        image_id, name, sid, species_name = result["images"][idx]
        selected_info.config(text=f"#{position + 1} | ID {image_id} | species_{sid} "
                             f"({species_name}) | D={result['total'][idx]:.4f} | "
                             f"độ gần={result['score'][idx]:.2f}%")
        for item in tree.get_children():
            tree.delete(item)
        for group in GROUPS:
            raw = result["raw"][group][idx]
            norm = result["normalized"][group][idx]
            weight = result["weights"][group]
            tree.insert("", "end", values=(LABELS[group], f"{raw:.6f}",
                        f"{result['scales'][group]:.6f}", f"{norm:.6f}",
                        f"{weight:.4f}", f"{norm * weight:.6f}"))

    def make_thumbnail(image: Image.Image, size=(215, 120)):
        photo = ImageTk.PhotoImage(ImageOps.contain(image, size))
        state["photos"].append(photo)
        return photo

    # Import here to keep the backend callable without Tk.
    from PIL import ImageOps

    def do_search():
        path = Path(query_path.get().strip())
        if not path.is_file():
            messagebox.showerror("Chưa có ảnh", "Chọn một file ảnh cá hợp lệ trước khi tìm.")
            return
        search_button.config(state="disabled")
        status.set("Đang trích đặc trưng và đối chiếu với CSDL...")
        root.update_idletasks()
        try:
            if state["index"] is None:
                state["index"] = read_index(db_path)
            result = retrieve(path, db_path, weighting.get(),
                              Path(__file__).resolve().parent.parent / "outputs/search/gui",
                              state["index"], options)
            state["result"] = result
            state["photos"].clear()
            query_photo = make_thumbnail(result["processed"], (240, 120))
            query_img.config(image=query_photo, text="")
            query_info.config(text=f"{path.name}\nĐã so sánh {result['compared']} ảnh. "
                              f"Cấu hình: {weighting.get()}. Ảnh nằm trong CSDL sẽ tự loại chính nó.")
            for pos, idx in enumerate(result["order"]):
                image_id, name, sid, _ = result["images"][idx]
                with Image.open(result["folder"] / name) as source:
                    candidate = source.convert("RGB")
                photo = make_thumbnail(candidate)
                img_label, title_label, button = cards[pos]
                img_label.config(image=photo, text="")
                title_label.config(text=f"#{pos + 1}  species_{sid}  {result['score'][idx]:.2f}%\n"
                                  f"ID {image_id}: {name[:30]}")
                button.config(state="normal", command=lambda p=pos: display_details(p))
            display_details(0)
            status.set(f"Xong. CSV: {result['details']} | Ảnh ghép: {result['preview']}")
        except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
            messagebox.showerror("Không thể tìm kiếm", str(exc))
            status.set(f"Lỗi: {exc}")
        finally:
            search_button.config(state="normal")

    search_button = ttk.Button(controls, text="Tìm Top 5", command=do_search)
    search_button.pack(side="left", padx=4)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(__file__).resolve().parent.parent / "data/fish_features.sqlite")
    parser.add_argument("--weights-json", type=Path,
                        help="Đọc trọng số đã điều chỉnh và thêm chế độ optimized")
    args = parser.parse_args()
    launch(args.db, args.weights_json)
