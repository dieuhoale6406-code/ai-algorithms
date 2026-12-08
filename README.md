# ai-algorithms

**Ôn để code trên giấy.** [Tra từng thuật toán theo ba nhóm](VIET_TAY.md) rồi mở ngay hàm tương ứng trong mã nguồn.

Bộ mã Python để học thuật toán Trí tuệ nhân tạo và điều chỉnh lời giải khi đổi đề. Dùng Python 3.10 trở lên và chạy các ví dụ từ thư mục gốc. Để học K-Means, mạng nơ-ron và chuẩn hóa dữ liệu, cài NumPy bằng lệnh sau.

```shell
python -m pip install -r requirements.txt
```

Ở K-Means, mỗi hàng của dữ liệu `X` là một điểm. Trong bảng khoảng cách `costs`, mỗi hàng là một tâm, mỗi cột là một điểm. Ở mạng nhiều lớp, phép nhân `X @ W.T + b` tính đầu vào của cả lớp cho một hoặc nhiều mẫu. Các thuật toán tìm kiếm dùng hàng đợi, ngăn xếp và bảng tra của Python. Nếu đề yêu cầu tự cài đặt bằng thư viện chuẩn, có thể học theo [bản Python trước khi dùng NumPy](https://github.com/dieuhoale6406-code/ai-algorithms/tree/4469992).

## Tài liệu lý thuyết gốc

Bộ mã dùng *Bài giảng môn Trí tuệ nhân tạo* của thầy **Phạm Minh Tuấn**, Khoa Công nghệ thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng, làm nguồn chính cho thuật ngữ và cách giải thích. Trang 5–8 của bản xem trước có mục lục. [Bài giảng trên Thư Viện Số](https://thuvienso.net/document/view/bai-giang-mon-tri-tue-nhan-tao-pham-minh-tuan-726284) · [Bản đọc online để đối chiếu nội dung chương](https://www.scribd.com/document/498758380/)

| Nhóm mã | Phần lý thuyết dùng khi học |
|---|---|
| Tìm kiếm | Chương 3 trình bày không gian trạng thái, BFS và DFS. Slide *Tìm kiếm không có thông tin* còn liệt kê **tìm kiếm sâu dần** (IDDFS). Hàm `depth_limited` trong repo thực hiện một lượt tìm kiếm có giới hạn độ sâu của IDDFS. Chương 4 dùng để đối chiếu UCS, Best-first, A*, Minimax và Alpha–Beta. |
| Mạng nơ-ron | Chương 9 đề cập đến rơi dốc, bình phương tối thiểu, Perceptron, ADALINE, hồi quy logistic và mạng nhiều lớp. Khi giải bài tính gradient, ghi rõ hàm mất mát của đề trước khi viết công thức cập nhật trọng số. |
| K-Means | Mục lục chín chương không có mục riêng cho K-Means. Phần này trong repo bám theo slide lớp *Bài 16 – K-means Clustering* và dùng các đề cũ để đối chiếu yêu cầu về khoảng cách và tâm cụm. |

## Chọn một trong ba nhóm

| Chủ đề | Trong thư mục |
|---|---|
| [1. Thuật toán tìm kiếm](search/README.md) | BFS, DFS, UCS, Greedy, A*, leo đồi, Minimax, Alpha–Beta và các bài toán trạng thái |
| [2. K-Means](kmeans/README.md) | K-Means, K-Medians, chọn k, đánh giá cụm và ví dụ CSV |
| [3. Mạng nơ-ron](neural_network/README.md) | Perceptron, logistic, MLP, lan truyền ngược, đạo hàm và Gradient Descent |

Trong mỗi thư mục, mở `algorithms/` để học cách cài đặt, `examples/` để chạy bài mẫu và `tests/` để đối chiếu. Phần toán dùng cho huấn luyện ở [neural_network/calculus](neural_network/calculus/README.md). Hai tệp `data_tools.py` và `inspect_data.py` ở gốc được dùng chung khi xử lý dữ liệu.

## Bắt đầu từ ảnh bảng

```shell
python -m neural_network.calculus.examples.board
```

Với `x=2, y=1, w=b=0`, chương trình in đầu ra 0.5, loss 0.25, gradient theo thứ tự `[w, b]` bằng `[-0.5, -0.25]`. Sau một bước học với tốc độ 0.1, trọng số là 0.05 và bias là 0.025. Chương trình cũng đo gradient bằng sai phân để bạn tự kiểm tra dấu.

Muốn máy trả về **công thức** khi thay biểu thức, cài SymPy một lần rồi chạy:

```shell
python -m pip install sympy
python -m neural_network.calculus.symbolic "(exp(2*x)-4*exp(-x))**2" x
python -m neural_network.calculus.symbolic "(1/(1+exp(-(w*x+b)))-y)**2" w b
python -m neural_network.calculus.examples.board --symbolic
```

Lệnh cuối so sánh hai đạo hàm SymPy với dạng rút gọn viết trên bảng. Kết quả kỳ vọng là 0 cho mỗi hiệu. [Cách viết lời giải tay trong ba dòng](neural_network/calculus/README.md)

## Chọn chương trình

| Mình muốn làm gì? | Chạy từ thư mục này | Kết quả cần đọc |
|---|---|---|
| Tìm đường trên đồ thị | `python -m search.examples.graph` | Đường đi, thứ tự duyệt và chi phí. Ví dụ Greedy tốn 6, A* tốn 4 |
| Tìm đường trong mê cung hoặc đi qua tất cả mục tiêu | `python -m search.examples.maze` | Đích đơn, nhiều cửa ra hoặc tập mục tiêu còn lại |
| Xử lý file lâu đài | `python -m search.examples.maze --castle search/examples/castle.csv A_out.csv --base 1` | Dòng đầu ghi 3 ô, tiếp theo là (3,3), (3,4), (3,5) |
| Múc đúng 4 lít với gáo 9 và 7 lít | `python -m search.examples.water_jugs 4 9 7` | 7 thao tác |
| A* trên ma trận xoay hoặc bảng trượt | `python -m search.examples.matrix_rotation` hoặc `python -m search.examples.sliding_puzzle` | Điểm và bước xoay, hoặc số lần trượt ô |
| So sánh Minimax và Alpha–Beta | `python -m search.examples.game_tree` | X chọn ô số 2 để thắng (đánh số từ 0) |
| Tính cụm bằng tay | `python -m kmeans.examples.points` | Nhãn, tâm và chi phí từng vòng. Dùng liệt kê để đối chiếu ví dụ nhỏ |
| Phân cụm file CSV | `python -m kmeans.examples.countries --k 2 --metric manhattan` | Tâm, cụm của từng dòng và bảng chi phí theo k |
| Đọc cấu trúc dữ liệu mới | `python -m inspect_data kmeans/examples/countries.csv --header` | Số mẫu, ví dụ dòng dữ liệu, kiểu và ô trống từng cột |
| Phân loại CSV/TXT | `python -m neural_network.examples.train_test` | Dữ liệu ví dụ cho nhãn thap, cao, trai |
| So sánh neuron đơn và mạng nhiều lớp | `python -m neural_network.examples.xor` | AND với neuron đơn, XOR với MLP |
| Tính tay một lượt lan truyền ngược | `python -m neural_network.examples.one_step` | Kích hoạt, loss, gradient từng lớp và loss sau cập nhật |
| Tính đạo hàm và tìm cực tiểu | `python -m neural_network.calculus.examples.exam` | Kiểm tra nghiệm một biến và ví dụ hai biến |

## Dùng dữ liệu của bạn

```shell
python -m neural_network.examples.train_test input.csv output_2.csv --model ovr --output predictions.csv
python -m neural_network.examples.train_test Training.txt Testing.txt --model mlp
python -m kmeans.examples.countries Countries.csv --features 1 2 --k 3
python -m unittest discover -v
```

CSV phân loại mặc định có cột nhãn cuối ở tập train. Tập dự đoán CSV chỉ chứa đặc trưng theo đúng thứ tự train. Thêm `--header` nếu cả hai file có dòng tiêu đề. TXT nhận `X=[...]` và `Y=[...]` với số cột và số lớp lấy từ dữ liệu. File CSV phân cụm có tiêu đề, cột đầu dùng làm tên hiển thị, chỉ số cột bắt đầu từ 0. Đặt đường dẫn trong dấu ngoặc kép khi có khoảng trắng.

## Đọc và sửa

- [Nhận dạng đề mới và chọn độ đo](NHAN_DANG_BAI.md)
- [Đạo hàm, gradient, loss và bước cập nhật](neural_network/calculus/README.md)
- [Tra cứu theo các dạng đề đã khảo sát](DANG_DE.md)

Tài liệu học phần, đề thi và bài làm cá nhân được dùng để xác định dạng bài. Ví dụ và dữ liệu kèm repo được viết riêng. Hai ý tham khảo từ Colab là liệt kê cách phân hai cụm trên vài điểm và huấn luyện các neuron theo kiểu một-chọi-phần-còn-lại. [Notebook tham khảo](https://colab.research.google.com/drive/1H-T_oehMOFTiY4sXAfooJCzPy9Eppqh8?usp=sharing) · [Bài giảng của thầy Phạm Minh Tuấn](https://www.scribd.com/document/498758380/) · [Hướng dẫn đạo hàm SymPy](https://docs.sympy.org/latest/tutorials/intro-tutorial/calculus.html)
