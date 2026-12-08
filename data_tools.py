"""Đọc dữ liệu đã chọn cột. Tính thống kê chuẩn hóa chỉ từ tập train."""

import ast
import csv
from random import Random

import numpy as np


def numeric_matrix(rows):
    """Đưa các mẫu về ma trận float có dạng (số mẫu, số đặc trưng).

    Mỗi dòng phải có cùng số phần tử và ít nhất một cột.
    Chấp nhận mảng NumPy, bảng số và bộ sinh các dòng.
    Kiểm tra NaN và vô cực trước khi đưa dữ liệu vào thuật toán.
    Trả ma trận hai chiều; các hàm học chỉ đọc ma trận đầu vào.
    """
    if not isinstance(rows, np.ndarray):
        rows = [list(row) for row in rows]
    X = np.asarray(rows, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all():
        raise ValueError("Cần bảng số hai chiều, khác rỗng và hữu hạn")
    return X


def numeric_rows(rows):
    """Chuyển bảng đặc trưng sang các hàng số thực.

    Mỗi hàng tương ứng với một mẫu, mỗi cột là một đặc trưng.
    Lấy số cột của mẫu đầu làm kích thước cho cả bảng.
    Báo lỗi nếu bảng rỗng, hàng lệch chiều hoặc có NaN hay vô cực.
    Trả về danh sách mới để các thuật toán có thể lặp lại nhiều lần.
    """
    return numeric_matrix(rows).tolist()


def read_csv(path, header=False):
    """Đọc một tệp CSV thành danh sách các dòng.

    Dùng UTF-8 có hỗ trợ dấu BOM thường gặp ở tệp xuất từ Excel.
    Bỏ qua dòng rỗng khi duyệt bằng csv.reader.
    Nếu header=True, bỏ dòng đầu tiên còn lại.
    Giữ nguyên các ô ở dạng chuỗi để người gọi chọn cột số và nhãn.
    """
    with open(path, encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.reader(stream) if row]
    if header:
        rows = rows[1:]
    return rows


def select(rows, features, label=None):
    """Tách các cột đặc trưng và cột nhãn từ bảng đầu vào.

    features chứa các chỉ số cột theo đúng thứ tự muốn huấn luyện.
    Mỗi dòng của X chỉ giữ các cột đã chọn và được chuyển sang float.
    Nếu truyền label, lấy nguyên giá trị ở cột đó làm nhãn.
    Trả về (X, y), trong đó y bằng None khi chỉ cần đặc trưng.
    """
    X = numeric_rows([[row[i] for i in features] for row in rows])
    y = None if label is None else [row[label] for row in rows]
    return X, y


def read_xy(path):
    """Đọc định dạng TXT của đề với hai phép gán X và Y.

    Phân tích cú pháp để nhận cả danh sách viết trên nhiều dòng.
    Đọc giá trị literal của từng phép gán và chuyển X sang bảng số.
    Nếu có Y, kiểm tra số nhãn có bằng số mẫu hay không.
    Trả về (X, Y), hoặc (X, None) cho tệp chỉ có dữ liệu dự đoán.
    """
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
    """Tính các tham số chuẩn hóa từ tập huấn luyện.

    Gom các giá trị của cùng một đặc trưng theo cột.
    Tính trung bình và độ lệch chuẩn tổng thể của từng cột.
    Với cột hằng, dùng mẫu số 1 để tránh chia cho 0.
    Trả hai danh sách (means, scales) để dùng lại cho tập kiểm thử.
    """
    X = numeric_matrix(X)
    scales = X.std(axis=0)
    return X.mean(axis=0).tolist(), np.where(scales == 0, 1.0, scales).tolist()


def transform(X, scaler):
    """Chuẩn hóa bảng X bằng bộ tham số đã tính trên train.

    Mỗi mẫu phải có đủ cột tương ứng với means và scales.
    Ở cột j, lấy giá trị trừ trung bình rồi chia cho độ lệch chuẩn.
    Dùng cùng thứ tự đặc trưng như lúc gọi fit_scaler.
    Trả về bảng số mới có cùng số hàng và cột với X.
    """
    X = numeric_matrix(X)
    means, scales = map(np.asarray, scaler)
    if means.shape != (X.shape[1],) or scales.shape != means.shape:
        raise ValueError("Số cột phải khớp với bộ chuẩn hóa")
    return ((X - means) / scales).tolist()


def split(X, y, fraction=0.2, seed=0):
    """Chia ngẫu nhiên các cặp mẫu và nhãn thành train và test.

    fraction là tỉ lệ dành cho test, nằm giữa 0 và 1.
    Xáo chỉ số theo seed để giữ mỗi mẫu đi cùng đúng nhãn.
    Giữ ít nhất một mẫu ở mỗi phần khi dữ liệu có từ hai mẫu.
    Trả hai cặp theo thứ tự (X_train, y_train), (X_test, y_test).
    """
    if len(X) != len(y) or len(y) < 2 or not 0 < fraction < 1:
        raise ValueError("Cần X, y cùng độ dài >= 2 và 0 < fraction < 1")
    indices = list(range(len(y)))
    Random(seed).shuffle(indices)
    cut = max(1, min(len(y) - 1, round(len(y) * fraction)))
    return [
        ([X[i] for i in part], [y[i] for i in part])
        for part in (indices[cut:], indices[:cut])
    ]
