"""python -m inspect_data file.csv [--header]"""

import argparse
from collections import Counter
from math import isfinite

from data_tools import read_csv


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    rows = read_csv(args.file, args.header)
    print("Số mẫu:", len(rows), "| Mẫu đầu:", rows[:2])
    for j, (types, missing, distinct) in enumerate(inspect(rows)):
        print(j, types, "ô trống:", missing, "giá trị khác nhau:", distinct)
