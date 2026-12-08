import argparse
from pathlib import Path

import numpy as np

from examples.data_tools import fit_scaler, numeric_rows, read_csv, read_xy, transform
from neural_network import NeuralNetwork


def read(path, labeled, header=False):
    """Đọc TXT theo định dạng X/Y hoặc CSV.
    TXT dùng read_xy để lấy bảng đặc trưng và nhãn.
    CSV train có nhãn ở cột cuối.
    CSV test chỉ chứa đặc trưng theo đúng thứ tự train.
    Trả (X, y), y=None nếu CSV test không có nhãn.
    """
    if Path(path).suffix.lower() == ".txt":
        return read_xy(path)
    rows = read_csv(path, header)
    if labeled:
        return numeric_rows([r[:-1] for r in rows]), [r[-1] for r in rows]
    return numeric_rows(rows), None

def run(train, test, header=False):
    """Huấn luyện từ hai file train và test.
    Chuẩn hóa bằng thống kê tính trên train.
    Dùng mạng nhiều lớp sigmoid và đầu ra softmax.
    In accuracy khi có nhãn thật ở dữ liệu tương ứng.
    Trả các nhãn dự đoán theo thứ tự mẫu test.
    """
    X, y = read(train, True, header)
    new, truth = read(test, False, header)
    scaler = fit_scaler(X)
    X, new = transform(X, scaler), transform(new, scaler)
    classes = list(dict.fromkeys(y))
    Y = np.eye(len(classes))[[classes.index(label) for label in y]]
    net = NeuralNetwork([len(X[0]),8,len(classes)], lr=.5).fit(X, Y, epochs=1500)
    fitted = [classes[i] for i in net.predict(X)]
    guesses = [classes[i] for i in net.predict(new)]
    print("Train accuracy:", sum(a==b for a,b in zip(y,fitted))/len(y))
    if truth is not None:
        print("Test accuracy:", sum(a==b for a,b in zip(truth,guesses))/len(truth))
    print("Predicted:", guesses)
    return guesses

if __name__ == "__main__":
    data = Path(__file__).resolve().parents[2] / "data"
    parser = argparse.ArgumentParser()
    parser.add_argument("train", nargs="?", default=data / "train.csv")
    parser.add_argument("test", nargs="?", default=data / "test.csv")
    parser.add_argument("--header", action="store_true")
    args = parser.parse_args()
    run(args.train, args.test, args.header)
