"""CSV mặc định có tên, kinh độ, vĩ độ. Đổi --features khi gặp dữ liệu khác."""

import argparse
from pathlib import Path

from data_tools import read_csv, select
from kmeans.algorithms.evaluate import elbow
from kmeans.algorithms.kmeans import kmeans
from kmeans.algorithms.kmedians import kmedians

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", nargs="?", default=Path(__file__).with_suffix(".csv"))
    p.add_argument("--features", nargs="+", type=int, default=[1, 2])
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--metric", choices=["euclid", "manhattan"], default="euclid")
    args = p.parse_args()
    rows = read_csv(args.file, header=True)
    X, _ = select(rows, args.features)
    algorithm = kmeans if args.metric == "euclid" else kmedians
    labels, centers, history = algorithm(X, args.k)
    print("Tâm:", centers, "| chi phí mỗi vòng:", history)
    for row, label in zip(rows, labels):
        print(row[0], label)
    max_k = min(6, len(set(map(tuple, X))))
    print("Khảo sát k:", elbow(X, range(1, max_k + 1), algorithm=algorithm))
