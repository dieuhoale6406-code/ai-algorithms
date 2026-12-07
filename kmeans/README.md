# K-Means và K-Medians

**Học theo thứ tự**: tính khoảng cách từ một điểm đến từng tâm → gán nhãn → tính lại tâm → lặp. Với dữ liệu [0, 0, 9] và k=1, K-Means cho tâm 3, K-Medians cho tâm 0.

| Bài toán | Mở mã |
|---|---|
| Bình phương Euclid và trung bình cộng | [K-Means](algorithms/kmeans.py) |
| Manhattan và trung vị từng chiều | [K-Medians](algorithms/kmedians.py) |
| Chọn k, đánh giá cụm khi có nhãn thật | [Elbow và purity](algorithms/evaluate.py) |
| Kiểm tra kết quả bằng tay | [Liệt kê hai cụm trên bốn điểm](examples/points.py) |
| Đọc CSV, chọn cột số, in cụm của từng dòng | [Ví dụ Countries](examples/countries.py) |

Chạy từ thư mục gốc:

```shell
python -m kmeans.examples.points
python -m kmeans.examples.countries --metric manhattan --k 2
python -m unittest discover -s kmeans/tests -v
```

Muốn tính như đề cho tâm ban đầu, truyền `initial=[[...], [...]]` và `trace=True`. Muốn khảo sát k, đọc từng cặp (k, chi phí tốt nhất) do hàm elbow trả về.
