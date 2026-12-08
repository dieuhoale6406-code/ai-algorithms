# Viết thuật toán trên giấy

Học trước ba đoạn dưới đây. Mỗi đoạn bắt đầu từ dữ liệu đề đã cho. Các dòng trong khung là phần cần viết lại, phần chữ bên ngoài giúp nhớ ý nghĩa.

## 1. Tìm kiếm đường đi — BFS

Đề cho đỉnh đầu `s`, đích `t` và danh sách kề `ke`. Nhớ ba bước **lấy đầu hàng → kiểm tra đích → thêm hàng xóm mới**. Mẫu ngắn này mang theo đường đi của mỗi đỉnh.

```python
from collections import deque
q = deque([(s, [s])])
seen = {s}
while q:
    u, path = q.popleft()
    if u == t:
        break
    for v in ke[u]:
        if v not in seen:
            seen.add(v)
            q.append((v, path + [v]))
else:
    path = []
```

Kết quả nằm trong `path`. Khi có đường, số cạnh bằng `len(path) - 1`. Nếu đề hỏi thứ tự duyệt, tạo `order = []` trước vòng lặp rồi viết `order.append(u)` ngay sau `popleft()`. BFS cho đường ít cạnh nhất. Việc mang theo cả đường giúp dễ viết tay nhưng tốn bộ nhớ trên đồ thị lớn.

| Nếu đề đổi thuật toán | Phần cần nhớ |
|---|---|
| DFS đệ quy | Đánh dấu đỉnh hiện tại, rồi gọi DFS cho lần lượt từng hàng xóm chưa thăm theo thứ tự đề cho. |
| UCS hoặc A* | Gọi `g[u]` là chi phí từ đầu tới `u`. Qua cạnh có trọng số `w`, thử `mới = g[u] + w`. Nếu rẻ hơn thì cập nhật chi phí và cha của `v`. UCS ưu tiên `g[v]` nhỏ nhất, A* ưu tiên `g[v] + h[v]` nhỏ nhất. |

## 2. Phân cụm — K-Means

Đề cho bảng điểm `X` và tâm ban đầu `C`, cả hai là mảng NumPy số thực, mỗi điểm hoặc tâm nằm trên một hàng. Nhớ **gán điểm → lấy trung bình → lặp**. Mẫu này chạy đúng `T` vòng.

```python
import numpy as np
for _ in range(T):
    d = [((X - c) ** 2).sum(axis=1) for c in C]
    labels = np.argmin(d, axis=0)
    for j in range(len(C)):
        group = X[labels == j]
        if len(group):
            C[j] = group.mean(axis=0)
```

Trong `d[j]` có khoảng cách **bình phương** từ từng điểm tới tâm `j`. Mỗi cột của `d` ứng với một điểm nên lấy `argmin` theo trục 0. Cụm rỗng giữ tâm cũ. Nếu đề yêu cầu nhãn theo **tâm cuối**, tính lại hai dòng `d`, `labels` sau vòng lặp. Nếu đề yêu cầu dừng khi tâm ổn định, lưu `old = C.copy()` trước khi cập nhật rồi dừng khi `np.array_equal(C, old)`.

Nếu đề cấm NumPy, viết hai phép tính theo từng tọa độ. Bình phương khoảng cách là `sum((a-b)**2 for a, b in zip(x, c))`. Tọa độ thứ `i` của tâm mới là `sum(x[i] for x in group) / len(group)`. Với K-Medians, dùng tổng trị tuyệt đối và trung vị từng cột.

## 3. Mạng nơ-ron — một bước học như trên bảng

Đề cho một mẫu `x`, nhãn `y`, trọng số `w`, bias `b` và tốc độ học `lr`. Với một đầu vào, sigmoid và loss `E = (o-y)²`, chỉ cần nhớ **tính đầu ra → tính delta → sửa trọng số**.

```python
from math import exp
o = 1 / (1 + exp(-(w*x + b)))
delta = 2 * (o - y) * o * (1 - o)
w -= lr * delta * x
b -= lr * delta
```

`delta = ∂E/∂z` với `z = w*x + b`. Thừa số `2*(o-y)` đến từ đạo hàm của loss, còn `o*(1-o)` đến từ đạo hàm sigmoid. Vì `∂z/∂w = x` và `∂z/∂b = 1`, hai gradient lần lượt là `delta*x` và `delta`.

| Đề thay gì? | Sửa chỗ nào? |
|---|---|
| Loss là `½(o-y)²` | Bỏ hệ số 2 trong delta. |
| Sigmoid + binary cross-entropy | Dùng `delta = o - y`. |
| Nhiều đặc trưng | Tính `z = sum(wi*xi for wi, xi in zip(w, x)) + b`. Mỗi trọng số cập nhật bằng `w[i] -= lr * delta * x[i]`. |
| Có thêm một lớp ẩn sigmoid | Với một neuron đầu ra, `delta_an[j] = delta * w_ra[j] * a[j] * (1-a[j])`, với `a[j]` là đầu ra neuron ẩn. Tính tất cả delta bằng trọng số cũ trước khi cập nhật. |

**Tự dò dấu trên giấy.** Thay `x=2, y=1, w=b=0, lr=0.1`. Phải ra `o=0.5`, `delta=-0.25`, `w_mới=0.05`, `b_mới=0.025`.
