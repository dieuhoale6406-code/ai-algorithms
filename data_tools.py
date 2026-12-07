"""Đọc dữ liệu đã chọn cột. Tính thống kê chuẩn hóa chỉ từ tập train."""

import ast
import csv
from math import isfinite
from random import Random
from statistics import fmean, pstdev


def numeric_rows(rows):
    result = [list(map(float, row)) for row in rows]
    if not result or not result[0]:
        raise ValueError("Cần ít nhất một mẫu và một đặc trưng")
    width = len(result[0])
    for row in result:
        if len(row) != width or not all(map(isfinite, row)):
            raise ValueError("Các mẫu phải cùng số chiều và hữu hạn")
    return result


def read_csv(path, header=False):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if header:
        rows = rows[1:]
    return rows


def select(rows, features, label=None):
    X = numeric_rows([[row[i] for i in features] for row in rows])
    y = None if label is None else [row[label] for row in rows]
    return X, y


def read_xy(path):
    """Định dạng đề 2026: X=[...], Y=[...] trên một hoặc nhiều dòng."""
    with open(path, encoding="utf-8-sig") as stream:
        statements = ast.parse(stream.read()).body
    fields = {}
    for line in statements:
        if not isinstance(line, ast.Assign) or len(line.targets) != 1:
            raise ValueError("Cần phép gán X hoặc Y")
        target = line.targets[0]
        if not isinstance(target, ast.Name) or target.id not in ("X", "Y"):
            raise ValueError("Chỉ chấp nhận X và Y")
        fields[target.id] = ast.literal_eval(line.value)
    X = numeric_rows(fields["X"])
    y = fields.get("Y")
    if y is not None and len(y) != len(X):
        raise ValueError("X và Y khác số mẫu")
    return X, y


def fit_scaler(X):
    columns = list(zip(*numeric_rows(X)))
    return [fmean(col) for col in columns], [pstdev(col) or 1.0 for col in columns]


def transform(X, scaler):
    means, scales = scaler
    return [
        [(x - m) / s for x, m, s in zip(row, means, scales, strict=True)]
        for row in numeric_rows(X)
    ]


def split(X, y, fraction=0.2, seed=0):
    if len(X) != len(y) or len(y) < 2 or not 0 < fraction < 1:
        raise ValueError("Cần X, y cùng độ dài >= 2 và 0 < fraction < 1")
    indices = list(range(len(y)))
    Random(seed).shuffle(indices)
    cut = max(1, min(len(y) - 1, round(len(y) * fraction)))
    return [
        ([X[i] for i in part], [y[i] for i in part])
        for part in (indices[cut:], indices[:cut])
    ]
