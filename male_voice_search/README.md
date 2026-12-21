# Hệ cơ sở dữ liệu lưu trữ và tìm kiếm giọng nói nam

## Chuẩn bị trên máy trình bày

Đặt thư mục `male_voice_search` và `1000_MALE` cạnh nhau. Ví dụ đường dẫn tới một bản thu là `1000_MALE/VIVOSSPK12/Male0001.wav`. MySQL lưu đường dẫn, thông tin tệp và vector. Web đọc WAV từ đường dẫn đó khi bạn bấm nghe.

Trên máy mới, mở CMD tại thư mục `male_voice_search`. Tạo môi trường và cài thư viện một lần.

```bat
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Khởi tạo MySQL một lần

1. Bật MySQL 8.0. Tài khoản dùng để khởi tạo cần quyền tạo schema demo, tạo bảng và ghi dữ liệu trong schema đó.
2. Tạo tệp tên `.env` bên cạnh `app.py`. Điền tài khoản MySQL trên máy của bạn. Dùng tên schema riêng bên dưới để mở được cả tệp SQL minh họa.
3. Chạy `setup_mysql.bat` và chờ dòng **Đã ghi 1085 tệp vào mysql.** Lệnh này gọi `scripts/build_db.py --backend mysql`, đọc WAV, trích đặc trưng, tính tham số chuẩn hóa rồi ghi vào MySQL. Mỗi lần mở web hằng ngày chỉ cần chạy `run_app.bat`.

```ini
DB_BACKEND=mysql
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=ten_tai_khoan
MYSQL_PASSWORD=mat_khau_tren_may_ban
MYSQL_DB=male_voice_search
PORT=8013
```

## Demo trên web và MySQL Workbench

1. Chạy `run_app.bat`, mở [web demo](http://127.0.0.1:8013/). Sang **Quản trị CSDL**, nhìn nhãn **Tổng số tệp · MySQL**. Với kho gốc, số tệp là **1.085**, số người nói là **15**. Tên hệ đang phục vụ cũng có tại [trạng thái CSDL](http://127.0.0.1:8013/api/db/stats). Nếu nhãn hiển thị SQLite, web đang dùng bản dự phòng. Kiểm tra dịch vụ và cấu hình trước khi đối chiếu trên Workbench.
2. Sang **Tìm kiếm Top 5**, chọn **Chọn nhanh file mẫu trong CSDL**, chọn `Male0001.wav`, đánh dấu **Loại bỏ chính file đang chọn khỏi Top 5** rồi bấm tìm. Nghe tệp đầu vào và từng tệp kết quả. Bảng bên dưới có 15 chiều đặc trưng để trình bày câu 4b. Khi tải một WAV mới, web trích lại vector từ âm thanh.
3. Trong Workbench, mở kết nối cùng host và port với web. Chọn **File → Open SQL Script**, mở `demo_mysql.sql`, nhấn **Ctrl + Shift + Enter**. Ba bảng kết quả lần lượt cho thấy quy mô kho, vector của Male0001 và Top 5 tính lại bằng SQL. Trên web, phép tính khoảng cách chạy bằng NumPy sau khi đọc vector từ MySQL.
4. Khi xóa bản ghi ở tab quản trị, bản ghi âm cùng đặc trưng bị xóa trong CSDL đang dùng. Khi xóa bản ghi cuối của một người, người đó cũng được bỏ khỏi danh sách. Tệp WAV vẫn ở thư mục dữ liệu. Để trình bày quy mô kho đã nộp, dùng truy vấn chỉ đọc trong `demo_mysql.sql`.

## Cách đọc điểm

Mỗi WAV có 15 số gồm 13 MFCC trung bình, F0 trung vị từ đỉnh tự tương quan ACF và trọng tâm phổ trung bình. Hệ thống dùng cùng 15 cặp trung bình và độ lệch chuẩn của kho để chuẩn hóa từng chiều. Web xếp theo khoảng cách Euclid từ nhỏ đến lớn. Điểm hiển thị bằng `100 / (1 + d/15)`. Điểm biểu thị độ gần của hai vector. Cosine chỉ còn trong chương trình đánh giá ngoại tuyến `scripts/evaluate.py`.

Bản SQLite đi kèm cho phép chạy thử bằng cách đặt `DB_BACKEND=sqlite`. Hai hệ lưu trữ độc lập. Khi demo MySQL, tất cả thao tác xem và xóa trên web dùng MySQL miễn là nhãn trong tab CSDL hiển thị MySQL. Gói chia sẻ không chứa mật khẩu, môi trường Python hoặc kho WAV.

