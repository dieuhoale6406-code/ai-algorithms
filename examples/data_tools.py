import ast
import csv
from collections import Counter
from math import isfinite

import numpy as np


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


def inspect(rows):
    """Khảo sát từng cột trước khi chọn đặc trưng và nhãn.

    Kiểm tra mọi dòng có cùng số cột rồi duyệt theo chiều dọc.
    Đếm riêng chuỗi, số hữu hạn và số không hữu hạn.
    Đếm ô trống và số giá trị khác nhau sau khi bỏ khoảng trắng.
    Trả một bộ (thống kê kiểu, số ô trống, số giá trị riêng) cho mỗi cột.
    """
    if not rows:
        return []
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Số cột thay đổi giữa các dòng. Kiểm tra dấu phân cách")
    report = []
    for col in zip(*rows):
        values = [str(v).strip() for v in col if str(v).strip()]
        kinds: Counter[str] = Counter()
        for v in values:
            try:
                kind = "số" if isfinite(float(v)) else "số không hữu hạn"
            except ValueError:
                kind = "chữ"
            kinds[kind] += 1
        report.append((dict(kinds), len(col) - len(values), len(set(values))))
    return report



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
