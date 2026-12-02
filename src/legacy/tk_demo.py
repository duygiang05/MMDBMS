"""Historical Tkinter interface kept for the older demo workflow.

Đặt cạnh search_fish.py và các file extract_*.py; chạy:
    python src/demo_gui.py --db data/fish_features.sqlite

Ảnh nền tự nhiên được tách bằng RMBG-2.0 và căn tự động.
"""

import argparse
import queue
import threading
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from normalize_fish import mostly_white_background
from retrieval_service import LABELS, retrieve
from search_fish import GROUPS, WEIGHT_OPTIONS, load_weights, read_index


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
    state = {
        "index": None,
        "result": None,
        "photos": {},
        "preview_paths": {},
        "source_path": None,
        "background_removed": False,
    }
    worker_results = queue.Queue()

    container = ttk.Frame(root, padding=12)
    container.pack(fill="both", expand=True)
    ttk.Label(container, text="TÌM KIẾM ẢNH CÁ TƯƠNG ĐỒNG", font=("Arial", 17, "bold")).pack(
        anchor="w"
    )
    ttk.Label(
        container,
        text="Chọn ảnh một con cá. Ảnh nền tự nhiên được tách bằng RMBG-2.0 và căn tự động. "
        "Hệ thống trả 5 ảnh gần nhất theo màu, hình dạng và kết cấu.",
    ).pack(anchor="w", pady=(2, 10))

    controls = ttk.Frame(container)
    controls.pack(fill="x")
    ttk.Label(controls, text="Ảnh truy vấn:").pack(side="left")
    path_entry = ttk.Entry(controls, textvariable=query_path, width=65)
    path_entry.pack(side="left", fill="x", expand=True, padx=5)

    def choose_image():
        selected = filedialog.askopenfilename(
            title="Chọn ảnh một con cá",
            filetypes=[("Ảnh", "*.png *.jpg *.jpeg *.bmp"), ("Mọi file", "*.*")],
        )
        if selected:
            query_path.set(selected)
            try:
                show_source(Path(selected))
            except (OSError, ValueError) as exc:
                messagebox.showerror("Không mở được ảnh", str(exc))

    choose_button = ttk.Button(controls, text="Chọn ảnh", command=choose_image)
    choose_button.pack(side="left", padx=4)
    weight_choice = ttk.Combobox(
        controls, textvariable=weighting, values=list(options), state="readonly", width=15
    )
    weight_choice.pack(side="left", padx=4)

    query_frame = ttk.LabelFrame(
        container, text="Ảnh truy vấn và các bước xử lý (bấm ảnh để xem lớn)", padding=6
    )
    query_frame.pack(fill="x", pady=(12, 4))
    preview_titles = {
        "original": "Ảnh gốc",
        "alpha": "Alpha RMBG",
        "source_mask": "Mask RMBG trên ảnh gốc",
        "overlay": "Overlay trên ảnh gốc",
        "aligned": "Ảnh chuẩn 640×320",
        "feature_mask": "Mask trích đặc trưng",
    }
    preview_labels = {}
    for key, title in preview_titles.items():
        panel = ttk.Frame(query_frame)
        panel.pack(side="left", fill="x", expand=True, padx=3)
        ttk.Label(panel, text=title, anchor="center", wraplength=180).pack(fill="x")
        label = ttk.Label(panel, text="Chưa có ảnh", anchor="center", width=20)
        label.pack(fill="x", pady=3)
        label.bind("<Button-1>", lambda _event, name=key: open_preview(name))
        preview_labels[key] = label
    query_info = ttk.Label(container, text="CSDL: " + str(db_path), wraplength=1160, justify="left")
    query_info.pack(anchor="w")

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

    details_frame = ttk.LabelFrame(
        container, text="Kết quả trung gian của ảnh đang chọn", padding=5
    )
    details_frame.pack(fill="both", expand=True, pady=(8, 5))
    selected_info = ttk.Label(details_frame, text="Chọn một kết quả để xem tám khoảng cách.")
    selected_info.pack(anchor="w", pady=(0, 5))
    columns = ("group", "raw", "p90", "normalized", "weight", "contribution")
    tree = ttk.Treeview(details_frame, columns=columns, show="headings", height=8)
    for name, heading, width in zip(
        columns,
        ("Đặc trưng", "Khoảng cách gốc", "P90", "Chuẩn hóa", "Trọng số", "Đóng góp"),
        (220, 165, 110, 140, 110, 120),
    ):
        tree.heading(name, text=heading)
        tree.column(name, width=width, anchor="center")
    tree.pack(fill="both", expand=True)

    ttk.Label(container, textvariable=status, wraplength=1160).pack(anchor="w", pady=5)
    progress = ttk.Progressbar(container, mode="indeterminate")
    progress.pack(fill="x", pady=(0, 4))
    ttk.Label(
        container,
        text="Điểm % là độ gần theo cấu hình thử nghiệm, không phải xác suất cùng loài.",
        foreground="#5b5b5b",
    ).pack(anchor="w")

    def display_details(position):
        result = state["result"]
        if result is None:
            return
        idx = result["order"][position]
        image_id, name, _, _ = result["images"][idx]
        selected_info.config(
            text=f"#{position + 1} | ID {image_id} | {name} "
            f"| D={result['total'][idx]:.4f} | "
            f"độ gần={result['score'][idx]:.2f}%"
        )
        for item in tree.get_children():
            tree.delete(item)
        for group in GROUPS:
            raw = result["raw"][group][idx]
            norm = result["normalized"][group][idx]
            weight = result["weights"][group]
            tree.insert(
                "",
                "end",
                values=(
                    LABELS[group],
                    f"{raw:.6f}",
                    f"{result['scales'][group]:.6f}",
                    f"{norm:.6f}",
                    f"{weight:.4f}",
                    f"{norm * weight:.6f}",
                ),
            )

    def set_preview(key: str, path: Path | None = None, message="Chờ truy vấn"):
        state["photos"].pop(key, None)
        state["preview_paths"].pop(key, None)
        label = preview_labels[key]
        if path is None:
            label.config(image="", text=message)
            return
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        photo = ImageTk.PhotoImage(ImageOps.contain(image, (175, 115)))
        state["photos"][key] = photo
        state["preview_paths"][key] = path
        label.config(image=photo, text="")

    def open_preview(key: str):
        path = state["preview_paths"].get(key)
        if path is None:
            return
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        size = (max(100, root.winfo_screenwidth() - 100), max(100, root.winfo_screenheight() - 160))
        photo = ImageTk.PhotoImage(ImageOps.contain(image, size))
        window = tk.Toplevel(root)
        window.title(preview_titles[key])
        window.photo = photo
        ttk.Label(window, image=photo).pack(padx=10, pady=10)
        ttk.Label(window, text=f"{preview_titles[key]} · {image.width} × {image.height} px").pack(
            pady=(0, 10)
        )

    def reset_results():
        state["result"] = None
        for pos, (img_label, title_label, button) in enumerate(cards):
            state["photos"].pop(f"candidate_{pos}", None)
            img_label.config(image="", text=f"#{pos + 1}: chờ truy vấn")
            title_label.config(text="")
            button.config(state="disabled")
        selected_info.config(text="Chọn một kết quả để xem tám khoảng cách.")
        for item in tree.get_children():
            tree.delete(item)

    def show_source(path: Path):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        state["background_removed"] = not mostly_white_background(np.asarray(image))
        state["source_path"] = path
        reset_results()
        set_preview("original", path)
        for key in ("alpha", "source_mask", "overlay"):
            set_preview(key, message="Chờ truy vấn" if state["background_removed"] else "Nền trắng")
        for key in ("aligned", "feature_mask"):
            set_preview(key)
        query_info.config(text=f"{path.name} · {image.width} × {image.height} px · CSDL: {db_path}")
        status.set(f"Đã chọn {path.name}. Nhấn Tìm Top 5 để xử lý ảnh.")

    def show_result(path: Path, result, selected_weighting: str):
        state["result"] = result
        processed_dir = result["preview"].parent / "preprocessed"
        if state["background_removed"]:
            set_preview("alpha", processed_dir / "query_alpha.png")
            set_preview("source_mask", processed_dir / "query_source_mask.png")
            set_preview("overlay", processed_dir / "query_overlay.png")
        set_preview("aligned", processed_dir / "query_aligned.png")
        set_preview("feature_mask", processed_dir / "query_feature_mask.png")
        query_info.config(
            text=f"{path.name} · Đã so sánh {result['compared']} ảnh · "
            f"Cấu hình: {selected_weighting}. Bấm ảnh ở trên để xem lớn."
        )
        for pos, idx in enumerate(result["order"]):
            image_id, name, sid, _ = result["images"][idx]
            with Image.open(result["folder"] / name) as source:
                candidate = source.convert("RGB")
            photo = ImageTk.PhotoImage(ImageOps.contain(candidate, (215, 120)))
            state["photos"][f"candidate_{pos}"] = photo
            img_label, title_label, button = cards[pos]
            img_label.config(image=photo, text="")
            title_label.config(
                text=f"#{pos + 1}  species_{sid}  {result['score'][idx]:.2f}%\n"
                f"ID {image_id}: {name[:30]}"
            )
            button.config(state="normal", command=lambda p=pos: display_details(p))
        display_details(0)
        status.set(f"Xong. CSV: {result['details']} | Ảnh ghép: {result['preview']}")

    def do_search():
        path = Path(query_path.get().strip())
        if not path.is_file():
            messagebox.showerror("Chưa có ảnh", "Chọn một file ảnh cá hợp lệ trước khi tìm.")
            return
        try:
            if state["source_path"] != path:
                show_source(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Không mở được ảnh", str(exc))
            return
        search_button.config(state="disabled")
        choose_button.config(state="disabled")
        path_entry.config(state="disabled")
        weight_choice.config(state="disabled")
        progress.start(12)
        status.set(
            "Đang tách nền RMBG-2.0 trên CPU và tìm Top 5…"
            if state["background_removed"]
            else "Đang trích đặc trưng và tìm Top 5…"
        )
        cached_index = state["index"]
        selected_weighting = weighting.get()

        def worker():
            try:
                index = cached_index if cached_index is not None else read_index(db_path)
                with redirect_stdout(StringIO()):
                    result = retrieve(
                        path,
                        db_path,
                        selected_weighting,
                        Path(__file__).resolve().parent.parent / "outputs/search/gui",
                        index,
                        options,
                    )
                worker_results.put((index, result, None))
            except Exception as exc:
                worker_results.put((None, None, exc))

        def check_worker():
            try:
                index, result, error = worker_results.get_nowait()
            except queue.Empty:
                root.after(100, check_worker)
                return
            progress.stop()
            search_button.config(state="normal")
            choose_button.config(state="normal")
            path_entry.config(state="normal")
            weight_choice.config(state="readonly")
            try:
                if error is not None:
                    raise error
                state["index"] = index
                show_result(path, result, selected_weighting)
            except Exception as exc:
                messagebox.showerror("Không thể tìm kiếm", str(exc))
                status.set(f"Lỗi: {exc}")

        threading.Thread(target=worker, daemon=True).start()
        root.after(100, check_worker)

    search_button = ttk.Button(controls, text="Tìm Top 5", command=do_search)
    search_button.pack(side="left", padx=4)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", type=Path, default=Path(__file__).resolve().parents[2] / "data/fish_features.sqlite"
    )
    parser.add_argument(
        "--weights-json", type=Path, help="Đọc trọng số đã điều chỉnh và thêm chế độ optimized"
    )
    args = parser.parse_args()
    launch(args.db, args.weights_json)


if __name__ == "__main__":
    main()
