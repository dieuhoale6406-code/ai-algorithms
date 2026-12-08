import argparse
from pathlib import Path

from examples.data_tools import read_csv, select
from kmeans import elbow, kmeans, kmedians

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default=Path(__file__).resolve().parents[2] / "data/countries.csv")
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--metric", choices=["euclid", "manhattan"], default="euclid")
    parser.add_argument("--features", nargs="+", type=int, default=[1, 2])
    args = parser.parse_args()
    X, names = select(read_csv(args.path, header=True), args.features, label=0)
    method = kmedians if args.metric == "manhattan" else kmeans
    labels, centers, costs = method(X, args.k)
    print("Centers:", centers)
    print("Clusters:", list(zip(names, labels)))
    print("Elbow:", elbow(X, range(1, min(5, len(set(map(tuple, X))))+1), algorithm=method))
