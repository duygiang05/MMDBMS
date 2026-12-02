"""Đánh giá Top 5 bằng truy vấn từng ảnh đã lưu, loại chính ảnh đó.

Xem ảnh ID=1: python src/evaluate_retrieval.py --db data/fish_features.sqlite --inspect-id 1
Đánh giá đủ:  python src/evaluate_retrieval.py --db data/fish_features_v2.sqlite --csv outputs/evaluation/v2.csv
V3:          python src/evaluate_retrieval.py --db data/fish_features_v3.sqlite --csv outputs/evaluation/v3.csv

Nhãn cùng loài là tiêu chí đánh giá định lượng, không phải định nghĩa duy nhất
cho sự giống nhau về ngoại hình giữa hai loài khác nhau.
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from build_database import NAME_RE
from search_fish import GROUPS, detect_version, distances, rank, read_index, robust_spread

METHODS = {
    "all_equal": {group: 1 / 8 for group in GROUPS},
    "color_only": {group: 1 / 3 for group in ("hsv", "moments", "spatial")},
    "shape_only": {group: 1 / 3 for group in ("geometry", "profile", "fourier")},
    "texture_only": {group: 1 / 2 for group in ("glcm", "lbp")},
    "family_equal": {
        **{group: 1 / 9 for group in ("hsv", "moments", "spatial")},
        **{group: 1 / 9 for group in ("geometry", "profile", "fourier")},
        **{group: 1 / 6 for group in ("glcm", "lbp")},
    },
}


def evaluate_one(index: int, images, matrices, spreads=None):
    labels = np.array([item[2] for item in images], dtype=np.int32)
    relevant = labels == labels[index]
    relevant[index] = False
    n_relevant = int(relevant.sum())
    if n_relevant == 0:
        return None
    eligible = np.ones(len(images), dtype=bool)
    eligible[index] = False
    query = tuple(matrix[index] for matrix in matrices)
    raw = distances(query, matrices, spreads=spreads)
    normalized, _, _, _ = rank(raw, eligible)
    names = np.array([item[1] for item in images])
    result = {}
    for method, weights in METHODS.items():
        score = sum(weight * normalized[group] for group, weight in weights.items())
        order = [i for i in np.lexsort((names, score)) if eligible[i]]
        top5 = order[:5]
        hits = [int(relevant[i]) for i in top5]
        hit_ranks = [place for place, hit in enumerate(hits, 1) if hit]
        ap_at_5 = sum(sum(hits[:place]) / place for place in hit_ranks) / min(5, n_relevant)
        same_ranks = [place for place, i in enumerate(order, 1) if relevant[i]]
        result[method] = {
            "top1": hits[0],
            "hit5": int(any(hits)),
            "precision5": sum(hits) / 5,
            "recall5": sum(hits) / n_relevant,
            "ap5": ap_at_5,
            "rr5": (1 / hit_ranks[0]) if hit_ranks else 0.0,
            "same_ranks": same_ranks,
            "top5_ids": [images[i][0] for i in top5],
        }
    return n_relevant, result


def main(db_path: Path, inspect_id: int | None, csv_path: Path, max_queries: int | None):
    images, matrices, _ = read_index(db_path)
    if detect_version(db_path) == "v3":
        # Labels are assessment metadata encoded in filenames, never stored in v3.
        labeled = []
        for image_id, filename, _, _ in images:
            match = NAME_RE.fullmatch(filename)
            if match is None:
                raise ValueError(f"Không thể suy ra nhãn đánh giá từ tên ảnh: {filename}")
            labeled.append(
                (image_id, filename, int(match.group(1)), match.group(2).replace("_", " "))
            )
        images = labeled
    spreads = {"geometry": robust_spread(matrices[3]), "glcm": robust_spread(matrices[6])}
    labels = Counter(item[2] for item in images)
    evaluable = [i for i, item in enumerate(images) if labels[item[2]] > 1]
    singleton = len(images) - len(evaluable)
    print(
        f"CSDL: {len(images)} ảnh, {len(labels)} loài; {len(evaluable)} ảnh có ảnh cùng loài "
        f"để đối chiếu, {singleton} ảnh thuộc loài chỉ có một mẫu"
    )
    if inspect_id is not None:
        indices = [i for i, item in enumerate(images) if item[0] == inspect_id]
        if not indices:
            raise ValueError(f"Không có ảnh ID={inspect_id}")
        indices = indices[:1]
    elif max_queries is not None:
        if max_queries <= 0:
            raise ValueError("--max-queries phải dương")
        # Chọn theo tên file để hai DB có ID/thứ tự chèn khác nhau vẫn dùng cùng ảnh.
        ordered = sorted(evaluable, key=lambda i: images[i][1])
        positions = sorted(
            np.random.default_rng(42)
            .choice(len(ordered), size=min(max_queries, len(ordered)), replace=False)
            .tolist()
        )
        indices = [ordered[position] for position in positions]
    else:
        indices = evaluable

    records = []
    stats = defaultdict(lambda: defaultdict(list))
    for n, index in enumerate(indices, 1):
        analyzed = evaluate_one(index, images, matrices, spreads)
        if analyzed is None:
            print(f"ID={images[index][0]} không có ảnh cùng loài; không tính chỉ số cùng loài")
            continue
        n_relevant, results = analyzed
        image_id, filename, species_id, _ = images[index]
        for method, result in results.items():
            for key in ("top1", "hit5", "precision5", "recall5", "ap5", "rr5"):
                stats[method][key].append(result[key])
            records.append(
                [
                    image_id,
                    filename,
                    species_id,
                    n_relevant,
                    method,
                    result["top1"],
                    result["hit5"],
                    result["precision5"],
                    result["recall5"],
                    result["ap5"],
                    result["rr5"],
                    ";".join(map(str, result["same_ranks"])),
                    ";".join(map(str, result["top5_ids"])),
                ]
            )
        if inspect_id is not None:
            print(
                f"Truy vấn ID={image_id}: {filename}; có {n_relevant} ảnh cùng loài (đã loại chính nó)"
            )
            for method, result in results.items():
                print(
                    f"  {method:13s} | Top5 ID={result['top5_ids']} "
                    f"| vị trí ảnh cùng loài={result['same_ranks'][:10]}"
                )
        elif n % 100 == 0 or n == len(indices):
            print(f"Đã đánh giá {n}/{len(indices)} truy vấn")

    if not records:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "query_id",
                "file",
                "species_id",
                "relevant_count",
                "method",
                "top1_same_species",
                "hit_at_5",
                "precision_at_5",
                "recall_at_5",
                "ap_at_5",
                "rr_at_5",
                "same_species_ranks",
                "top5_ids",
            ]
        )
        writer.writerows(records)
    print("Chỉ số trên các truy vấn có ít nhất một ảnh cùng loài (tự loại ảnh truy vấn):")
    print("Cấu hình         Top1    Hit@5   P@5    Recall@5  mAP@5   MRR@5")
    for method in METHODS:
        values = stats[method]
        print(
            f"{method:16s} "
            + "  ".join(
                f"{np.mean(values[key]):.3f}"
                for key in ("top1", "hit5", "precision5", "recall5", "ap5", "rr5")
            )
        )
    if detect_version(db_path) == "v3":
        from database_lifecycle import record_evaluation

        rule = (
            f"inspect_id={inspect_id}"
            if inspect_id is not None
            else f"sample_seed=42,max_queries={max_queries}"
            if max_queries is not None
            else "all_eligible_queries"
        )
        record_evaluation(
            db_path,
            stats,
            len(indices),
            csv_path,
            rule + ";exclude_self;species_with_at_least_two_images",
        )
    print(f"Chi tiết: {csv_path.resolve()}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/fish_features.sqlite"))
    parser.add_argument("--inspect-id", type=int, help="Chỉ xem một ảnh (ID ở bảng images)")
    parser.add_argument("--max-queries", type=int, help="Lấy mẫu ngẫu nhiên cố định để thử nhanh")
    parser.add_argument(
        "--csv", type=Path, default=Path("outputs/evaluation/evaluation_details.csv")
    )
    args = parser.parse_args()
    main(args.db, args.inspect_id, args.csv, args.max_queries)
