"""CSV không header: nhãn train ở cuối. TXT dùng X=[...], Y=[...]."""

import argparse
import csv
from pathlib import Path

from data_tools import fit_scaler, numeric_rows, read_csv, read_xy, transform
from neural_network.algorithms.logistic import one_vs_rest, predict_ovr
from neural_network.algorithms.mlp import fit, predict


def read(path, labeled, header=False):
    if Path(path).suffix.lower() == ".txt":
        return read_xy(path)
    rows = read_csv(path, header)
    if labeled:
        return numeric_rows([r[:-1] for r in rows]), [r[-1] for r in rows]
    return numeric_rows(rows), None


def run(train, test, model="mlp", output=None, header=False):
    X, y = read(train, True, header)
    new, truth = read(test, False, header)
    if y is None:
        raise ValueError("Train cần nhãn")
    scaler = fit_scaler(X)
    X, new = transform(X, scaler), transform(new, scaler)
    if model == "mlp":
        net = fit(X, y)
        fitted, guesses = predict(net, X), predict(net, new)
    else:
        models = one_vs_rest(X, y)
        fitted = [predict_ovr(row, models) for row in X]
        guesses = [predict_ovr(row, models) for row in new]

    def accuracy(actual, predicted):
        return sum(a == b for a, b in zip(actual, predicted, strict=True)) / len(actual)

    print("Accuracy train:", accuracy(y, fitted))
    if truth is not None:
        print("Accuracy test:", accuracy(truth, guesses))
    print("Nhãn dự đoán:", guesses)
    if output:
        with open(output, "w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows((label,) for label in guesses)
    return guesses


if __name__ == "__main__":
    folder = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", nargs="?", default=folder / "train.csv")
    parser.add_argument("test", nargs="?", default=folder / "test.csv")
    parser.add_argument("--model", choices=["mlp", "ovr"], default="mlp")
    parser.add_argument("--output")
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    run(args.train, args.test, args.model, args.output, args.header)
