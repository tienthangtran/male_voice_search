# TÀI LIỆU ÔN VẤN ĐÁP — HỆ CSDL LƯU TRỮ & TÌM KIẾM GIỌNG NÓI ĐÀN ÔNG

Phần vấn đáp dùng kết quả tìm kiếm bằng khoảng cách Euclid trên vector đặc trưng đã chuẩn hóa.

---

## CÂU 1: ĐẶC TRƯNG BIỂU DIỄN NHƯ THẾ NÀO? (`core/feature_extractor.py`)

Mỗi file `.wav` được chuẩn hóa về **Mono, 16.000 Hz** và biểu diễn thành **1 Vector 15 chiều**:
`vector = [c1, c2, ..., c13, F0_median, Spectral_Centroid_mean]`

### Quy trình 4 bước:
1. **Chia khung & Lọc khoảng lặng (VAD — `detect_speech_frames`):**
   - Chia tín hiệu thành các khung dài **32 ms (`512` mẫu)**, trượt mỗi **10 ms (`160` mẫu)**. MFCC và Spectral Centroid dùng cửa sổ Hamming để giảm rò rỉ phổ.
   - Loại bỏ các khung im lặng / ngắt nghỉ dựa trên năng lượng RMS (`top_db = 28 dB`, `min_rms = 0.003`) $\rightarrow$ thu được **$T_s$ khung thực sự phát tiếng nói**.
2. **MFCC (`c1` → `c13`, 13 chiều):**
   - Tính phổ công suất từ FFT, dùng 40 bộ lọc Mel theo công thức HTK, chuyển công suất Mel sang dB rồi biến đổi DCT-II.
   - **Bỏ `c0`** (vì `c0` chỉ phản ánh độ to nhỏ tổng thể), giữ `c1` đến `c13`, tính **trung bình trên $T_s$ khung tiếng nói**.
   - *Ý nghĩa:* Mô tả **đường bao phổ / âm sắc** riêng của từng người nói (`c1..c3` là hình dáng tổng thể, `c4..c13` là chi tiết tinh tế).
3. **Pitch – $F_0$ (1 chiều — `estimate_f0_voiced`):**
   - Tính **ACF chuẩn hóa** và giữ khung tiếng nói có đỉnh tương quan đạt ngưỡng **0,40**. Lấy độ trễ đỉnh $\tau_{\max}[t]$ trong dải tìm kiếm **65–260 Hz**, tính $F_0[t]=f_s/\tau_{\max}[t]$, bỏ giá trị sát biên 2 Hz rồi lấy **trung vị** trên $T_v$ khung hợp lệ.
   - *Ý nghĩa:* Đo **cao độ (độ trầm / bổng)** của giọng nói, ít bị nhiễu bởi vài khung lỗi cực đoan nhờ dùng trung vị (`median`).
4. **Spectral Centroid (1 chiều):**
   - Tính trọng tâm phổ từ STFT: $\text{Centroid}[t] = \frac{\sum f(k)|X_t(k)|}{\sum |X_t(k)|}$, sau đó lấy **trung bình trên $T_s$ khung tiếng nói**.
   - *Ý nghĩa:* Đo **độ sáng / tối** của chất giọng (năng lượng tập trung ở tần số cao hay thấp).

### Điểm chốt cực kỳ quan trọng khi thầy hỏi: **Tại sao phải chuẩn hóa Z-score?**
- Vì 3 loại đặc trưng khác hẳn đơn vị/thang đo: `c1..c13` cỡ vài chục, `F0` cỡ `120–185 Hz`, còn `Spectral Centroid` lên tới `900–1.500 Hz`.
- Z-score cân bằng thang đo. Với Euclidean trên PA2, Top-1 đạt **81,11%** trên vector gốc và **98,25%** sau chuẩn hóa.
- Công thức Z-score: $z_i = \frac{x_i - \mu_i}{\sigma_i}$ (trong đó $\mu_i, \sigma_i$ tính trên toàn bộ 1.085 file).

---

## CÂU 2: DATABASE XÂY DỰNG NHƯ THẾ NÀO? (`core/database.py` + `scripts/build_db.py`)

Khi trình bày trên máy này, web đọc trực tiếp MySQL, schema `male_voice_search`. Tab CSDL hiển thị tên hệ đang phục vụ. Bốn bảng chính dưới đây và bảng `system_meta` lưu cấu hình tạo thành năm bảng.

1. **`speakers` (15 dòng — quản lý người nói):**
   - `speaker_id` (Khóa chính, VD: `VIVOSSPK12`), `file_count`, `avg_f0`, `avg_centroid`, `voice_group` (`Giọng trầm`, `Giọng tầm trung`, `Giọng cao`).
2. **`audio_files` (1.085 dòng — quản lý metadata file âm thanh):**
   - `audio_id` (PK tự tăng), `speaker_id` (FK nối sang `speakers`), `file_name` (`Male0001.wav`), `file_path`, `duration_sec`, `sample_rate` (`16000`), `channels` (`1`), `bit_depth` (`16`), `file_size_bytes`, `total_frames`, `speech_frames_ts` ($T_s$), `voiced_frames_tv` ($T_v$).
3. **`audio_features` (1.085 dòng — lưu vector đặc trưng 15 chiều):**
   - `audio_id` (PK đồng thời là FK nối 1-1 với `audio_files`, `ON DELETE CASCADE`).
   - 15 cột tường minh (`mfcc_1` ... `mfcc_13`, `f0_median`, `spectral_centroid_mean`) lưu **giá trị gốc** để thống kê, lọc, minh họa.
   - `vector_raw` (JSON 15 số gốc) và `vector_norm` (JSON 15 số **đã chuẩn hóa Z-score** để truy vấn nhanh).
4. **`scaler_params` (15 dòng — lưu tham số chuẩn hóa đồng bộ):**
   - `dim_index` (`0..14`), `feature_name`, `mean_val` ($\mu_i$), `std_val` ($\sigma_i$).
   - *Tác dụng:* Đảm bảo khi có file mới bên ngoài đưa vào truy vấn (hoặc thêm mới vào DB), file đó được chuẩn hóa bằng **đúng cùng $\mu, \sigma$** với 1.085 file trong DB.

---

## CÂU 3: TRUY VẤN TRÊN DB DIỄN RA NHƯ THẾ NÀO? (`core/search_engine.py`)

Khi người dùng đưa vào 1 file âm thanh mới (của người đã có hoặc chưa có trong DB), hệ thống thực hiện **5 bước trực tuyến**:

1. **Chuẩn hóa đầu vào & Trích đặc trưng:** Đưa file về Mono 16.000 Hz, trích xuất vector 15 chiều gốc `q_raw`.
2. **Nạp tham số chuẩn hóa:** Đọc 15 cặp $(\mu_i, \sigma_i)$ từ bảng `scaler_params` trong CSDL đang kết nối, biến đổi thành `q_norm[i] = (q_raw[i] - mu[i]) / std[i]`.
3. **Tải vector từ DB:** Truy vấn `JOIN` 3 bảng `audio_files`, `audio_features`, `speakers` để lấy toàn bộ 1.085 vector chuẩn hóa `vector_norm`.
4. **Tính khoảng cách / độ tương đồng:**
   - **Euclidean trên Z-score (độ đo duy nhất trên web):**
     $$d(\mathbf{q}, \mathbf{v}) = \sqrt{\sum_{i=1}^{15} (q_{\text{norm}, i} - v_{\text{norm}, i})^2}$$
     Quy đổi về phần trăm tương đồng giảm dần theo khoảng cách: $\text{Similarity (\%)} = \frac{1}{1 + d / 15} \times 100\%$.
   - Cosine chỉ xuất hiện trong thí nghiệm so sánh ngoại tuyến. Điểm phần trăm trên web là điểm quy đổi từ khoảng cách.
5. **Xếp hạng & Trả về Top 5:** Sắp xếp theo độ tương đồng giảm dần (`d` tăng dần), lấy **5 kết quả đầu tiên** kèm thông tin người nói, độ tương đồng, đường dẫn phát audio và bảng số liệu trung gian (Câu 4b).

---

## SỐ LIỆU THỰC NGHIỆM ĐỂ NHỚ KHI BẢO VỆ (`scripts/evaluate.py`)
* **Quy mô DB:** 15 người nói (`VIVOSSPK12` → `VIVOSSPK37`), **1.085 file**, tổng **195,14 MB**, thời lượng TB **5,892s**.
* **Đánh giá Leave-One-Out trên toàn bộ 1.085 file:**
  * Không chuẩn hóa + Euclidean: Top-1 = **81,11%** | Top-5 Hit = **92,35%** | Precision@5 = **65,27%**
  * Không chuẩn hóa + Cosine: Top-1 = **93,46%** | Top-5 Hit = **98,53%** | Precision@5 = **87,67%**
  * **Z-score + Euclidean:** Top-1 = **98,25%** | Top-5 Hit = **99,82%** | Precision@5 = **96,68%** | MRR@5 = **0,9892**
  * Z-score + Cosine: Top-1 = **97,33%** | Top-5 Hit = **99,54%** | Precision@5 = **95,52%** | MRR@5 = **0,9819**
* **Người nói chưa có trong kho:** Mỗi lượt LOSO ẩn toàn bộ tệp của một người và tính Z-score từ 14 người còn lại. Kết quả đo mức gần nhau về F0 và Centroid trong các bản ghi được trả về.
