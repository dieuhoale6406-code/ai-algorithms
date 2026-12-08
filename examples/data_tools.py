import ast
import csv
from collections import Counter
from math import isfinite

from neural_network import numeric_rows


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
