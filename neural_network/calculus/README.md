# Đạo hàm và bước cập nhật trên bảng

## Ba dòng cho neuron sigmoid

1. Tính tổng có trọng số $z=\sum_j w_jx_j+b$, rồi tính $o=1/(1+e^{-z})$.
2. Với loss **một mẫu** $E=(o-y)^2$, áp dụng quy tắc dây chuyền. Từ ngoài vào trong lần lượt là $2(o-y)$, $o(1-o)$ và $x_j$. Đặt $\delta=2(o-y)o(1-o)$, ta được $\partial E/\partial w_j=\delta x_j$ và $\partial E/\partial b=\delta$.
3. Tính mọi gradient từ bộ trọng số cũ. Cập nhật $w_j\leftarrow w_j-\alpha\delta x_j$ và $b\leftarrow b-\alpha\delta$.

Với $x=2$, $y=1$, $w=b=0$, ta có $o=0.5$, $\delta=-0.25$. Gradient trọng số bằng -0.5. Bước học 0.1 đưa $w$ lên 0.05, $b$ lên 0.025. Tăng đầu ra ở mẫu có nhãn 1 làm giảm loss. Chạy `python -m neural_network.calculus.examples.board` để tính lại.

## Khi đề thay hàm loss

| Mô hình và loss một mẫu | Đạo hàm theo logit z |
|---|---|
| Đầu ra tuyến tính $o=z$, bình phương sai số | $2(o-y)$ |
| Sigmoid, bình phương sai số | $2(o-y)o(1-o)$ |
| Sigmoid, nửa bình phương sai số | $(o-y)o(1-o)$ |
| Sigmoid, binary cross-entropy | $o-y$ |
| Softmax, cross-entropy nhiều lớp | $p_j-\mathbf{1}[j=y]$ cho từng lớp j |

Đổi từ tổng sang trung bình trên N mẫu thì chia tổng các gradient cho N. Với perceptron ngưỡng cứng, dùng quy tắc sửa theo lỗi phân loại. Đạo hàm của hàm bước bằng 0 ngoài ngưỡng và không xác định tại ngưỡng.

## Hàm mũ thường gặp

Đặt $u=e^{2x}-4e^{-x}$. Khi đó $f=u^2$, $u'=2e^{2x}+4e^{-x}$, do đó $f'=2uu'$. Dấu cộng ở $u'$ đến từ hai dấu âm. Do $f\ge0$ và $u=0$ tại $x=\ln(4)/3$, ta biết chính xác giá trị nhỏ nhất bằng 0. Đây là mốc kiểm tra chương trình Gradient Descent.

| Biểu thức | Đạo hàm theo x |
|---|---|
| $u^n$ | $nu^{n-1}u'$ |
| $e^u$, $\ln u$ | $e^u u'$, $u'/u$ (log thực yêu cầu $u>0$) |
| $uv$, $u/v$ | $u'v+uv'$, $(u'v-uv')/v^2$ |
| $\tanh u$ | $(1-\tanh^2u)u'$ |

**Muốn công thức**: chạy `python -m neural_network.calculus.symbolic "(exp(2*x)-4*exp(-x))^2" x`. Với nhiều biến, thêm tên các biến phía sau, chẳng hạn `w b`. Gõ dấu nhân rõ ràng, dùng `exp(...)` cho hàm mũ. Có thể dùng sin, cos, tan, tanh, sqrt, log và pi.

**Muốn kiểm tra tại một điểm**: dùng sai phân trung tâm $(f(x+h)-f(x-h))/(2h)$. Với nhiều biến, dịch một tọa độ mỗi lần. Kiểm tra ở vài điểm trơn, chọn h khoảng 1e-5 với dữ liệu cỡ đơn vị. Chọn h quá nhỏ gây sai số làm tròn. Phép kiểm tra số tại vài điểm không chứng minh hai biểu thức bằng nhau trên toàn miền.

**Muốn cực tiểu**: lặp $x\leftarrow x-\alpha f'(x)$. Trong nhiều chiều, thay $f'$ bằng gradient. Nếu loss tăng hoặc tràn số, thử giảm tốc độ học. Gradient nhỏ cho thấy một điểm gần dừng. Tính lồi hoặc so sánh giá trị hàm giúp kết luận đó có phải giá trị nhỏ nhất hay không.
