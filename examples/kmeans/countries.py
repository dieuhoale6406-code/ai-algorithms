import argparse
from pathlib import Path

from examples.data_tools import read_csv, select
from kmeans import kmeans

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default=Path(__file__).resolve().parents[2] / "data/countries.csv")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--features", nargs="+", type=int, default=[1, 2])
    args = parser.parse_args()
    X, names = select(read_csv(args.path, header=True), args.features, label=0)
    if not 1 <= args.k <= len(X):
        parser.error("k must be between 1 and the number of points")
    centers = X[:args.k]  # Bài mẫu chọn k điểm đầu làm tâm ban đầu.
    labels, centers, costs = kmeans(X, args.k, centers)
    print("Centers:", centers)
    print("Clusters:", list(zip(names, labels)))
    print("Cost per iteration:", costs)
