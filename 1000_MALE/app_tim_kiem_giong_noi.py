"""
HỆ THỐNG TÌM KIẾM GIỌNG NÓI ĐÀN ÔNG TƯƠNG ĐỒNG - DEMO CÂU 4 & 5
Sử dụng CSDL SQLite (voice_multimedia.db) và Vector đặc trưng 15 chiều chuẩn hóa Z-Score.
Chạy ứng dụng Web nội bộ: Hỗ trợ Tải file lên -> Tìm kiếm Top 5 -> Nghe trực tiếp trên trình duyệt.
"""

import os
import sys
import io
import json
import sqlite3
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import numpy as np
import soundfile as sf
import librosa

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'voice_multimedia.db')
PORT = 8000

# ==============================================================================
# 1. LOAD TOÀN BỘ CSDL VÀ CHUẨN HÓA Z-SCORE MATRIX
# ==============================================================================
print("Đang nạp dữ liệu từ SQLite (voice_multimedia.db)...")
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute('''
SELECT af.file_id, af.filename, af.filepath, s.speaker_code, s.voice_type, af.duration_sec,
       f.c1, f.c2, f.c3, f.c4, f.c5, f.c6, f.c7, f.c8, f.c9, f.c10, f.c11, f.c12, f.c13,
       f.f0_median, f.sc_mean
FROM audio_files af
JOIN speakers s ON af.speaker_id = s.speaker_id
JOIN features f ON af.file_id = f.file_id
ORDER BY af.file_id
''')
DB_ROWS = cursor.fetchall()
conn.close()

FILE_IDS = [r[0] for r in DB_ROWS]
FILENAMES = [r[1] for r in DB_ROWS]
FILEPATHS = [r[2] for r in DB_ROWS]
SPEAKERS = [r[3] for r in DB_ROWS]
VOICE_TYPES = [r[4] for r in DB_ROWS]
DURATIONS = [r[5] for r in DB_ROWS]

# Ma trận đặc trưng 1.085 x 15
FEATURE_MATRIX = np.array([r[6:] for r in DB_ROWS], dtype=np.float32)

# Chuẩn hóa Z-Score cho toàn bộ ma trận dữ liệu
SCALER_MEAN = np.mean(FEATURE_MATRIX, axis=0)
SCALER_STD = np.std(FEATURE_MATRIX, axis=0) + 1e-8
NORM_FEATURE_MATRIX = (FEATURE_MATRIX - SCALER_MEAN) / SCALER_STD

# Chuẩn hóa độ dài vector (L2 norm) để tính Cosine Similarity siêu nhanh
MATRIX_NORMS = np.linalg.norm(NORM_FEATURE_MATRIX, axis=1, keepdims=True)
NORM_UNIT_MATRIX = NORM_FEATURE_MATRIX / (MATRIX_NORMS + 1e-8)

print(f"-> Đã nạp thành công {len(FILENAMES)} tệp âm thanh (Ma trận 15 chiều).")

# ==============================================================================
# 2. THUẬT TOÁN TRÍCH XUẤT ĐẶC TRƯNG TỆP MỚI
# ==============================================================================
def extract_pitch_acf(signal, sr):
    """Tính F0 median bằng ACF trên khung hữu thanh (chuẩn Chapter 2)"""
    frame_len = int(sr * 0.035)
    hop_len = int(sr * 0.015)
    min_lag = int(sr / 300)
    max_lag = int(sr / 65)
    
    f0_list = []
    rms_all = np.sqrt(np.mean(signal**2)) + 1e-8
    energy_thresh = 0.05 * rms_all
    
    for i in range(0, len(signal) - frame_len, hop_len):
        frame = signal[i:i+frame_len]
        rms = np.sqrt(np.mean(frame**2))
        if rms < energy_thresh or rms < 0.005:
            continue
        
        frame = frame - np.mean(frame)
        n_fft = 2 ** int(np.ceil(np.log2(2 * frame_len)))
        r = np.fft.rfft(frame, n=n_fft)
        acf = np.fft.irfft(r * np.conj(r))
        
        if acf[0] <= 1e-7:
            continue
        
        norm_acf = acf[:max_lag + 1] / acf[0]
        search_region = norm_acf[min_lag:max_lag + 1]
        best_idx = np.argmax(search_region)
        best_val = search_region[best_idx]
        lag = min_lag + best_idx
        
        if best_val > 0.45:
            if 0 < lag < len(norm_acf) - 1:
                alpha, beta, gamma = norm_acf[lag - 1], norm_acf[lag], norm_acf[lag + 1]
                denom = 2 * (2 * beta - alpha - gamma)
                if abs(denom) > 1e-6:
                    lag += (alpha - gamma) / denom
            f0 = sr / lag
            if 65 <= f0 <= 300:
                f0_list.append(f0)
                
    return float(np.median(f0_list)) if len(f0_list) >= 5 else 145.0

def extract_features_from_audio(signal, sr):
    """Trích xuất trọn vẹn vector 15 chiều cho file âm thanh đầu vào"""
    # 1. VAD - Lọc khoảng lặng
    intervals = librosa.effects.split(signal, top_db=25)
    speech = np.concatenate([signal[s:e] for s, e in intervals]) if len(intervals) > 0 else signal
    
    # 2. 13 hệ số MFCC (c1 -> c13)
    mfcc_mat = librosa.feature.mfcc(y=speech, sr=sr, n_mfcc=14, n_fft=512, hop_length=256)[1:]
    mfcc_13 = np.mean(mfcc_mat, axis=1)
    
    # 3. Spectral Centroid
    sc_mat = librosa.feature.spectral_centroid(y=speech, sr=sr, n_fft=512, hop_length=256)
    sc_mean = float(np.mean(sc_mat))
    
    # 4. Pitch F0 Median
    f0_med = extract_pitch_acf(signal, sr)
    
    raw_vector = np.concatenate([mfcc_13, [f0_med], [sc_mean]])
    return raw_vector, f0_med, sc_mean

def search_top5_voices(raw_vector):
    """Tính độ tương đồng Cosine chuẩn hóa Z-score và tìm Top 5 kết quả cao nhất"""
    norm_vec = (raw_vector - SCALER_MEAN) / SCALER_STD
    unit_vec = norm_vec / (np.linalg.norm(norm_vec) + 1e-8)
    
    # Cosine Similarity trong khoảng [-1.0, 1.0]
    similarities = np.dot(NORM_UNIT_MATRIX, unit_vec)
    
    # Lấy Top 5 vị trí cao nhất
    top5_indices = np.argsort(similarities)[::-1][:5]
    
    results = []
    for rank, idx in enumerate(top5_indices, 1):
        # Quy đổi cosine similarity [-1, 1] sang thang điểm phần trăm trực quan [0%, 100%]
        sim_score = float(similarities[idx])
        sim_pct = max(0.0, min(100.0, ((sim_score + 1.0) / 2.0) * 100.0))
        # Nếu gần như trùng khít (file có trong CSDL)
        if sim_score > 0.9999:
            sim_pct = 100.0
            
        results.append({
            'rank': rank,
            'file_id': FILE_IDS[idx],
            'filename': FILENAMES[idx],
            'filepath': FILEPATHS[idx],
            'speaker_code': SPEAKERS[idx],
            'voice_type': VOICE_TYPES[idx],
            'duration_sec': DURATIONS[idx],
            'cosine_raw': round(sim_score, 4),
            'similarity_pct': round(sim_pct, 2),
            'f0_median': round(float(FEATURE_MATRIX[idx, 13]), 1),
            'sc_mean': round(float(FEATURE_MATRIX[idx, 14]), 1)
        })
    return results

# ==============================================================================
# 3. GIAO DIỆN WEB HTML/CSS/JS HIỆN ĐẠI (TÍCH HỢP PLAYER NGHE NHẠC)
# ==============================================================================
HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Hệ Thống Tìm Kiếm Giọng Nói Đàn Ông Tương Đồng - Nhóm 12</title>
    <style>
        :root {
            --primary: #003366;
            --accent: #d9232d;
            --bg: #f4f7fa;
            --card: #ffffff;
            --border: #e2e8f0;
            --text: #1e293b;
        }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg);
            color: var(--text);
            margin: 0;
            padding: 20px;
        }
        .container {
            max-width: 1050px;
            margin: 0 auto;
        }
        header {
            background: linear-gradient(135deg, var(--primary), #004c99);
            color: white;
            padding: 25px 30px;
            border-radius: 12px;
            box-shadow: 0 4px 15px rgba(0,51,102,0.15);
            margin-bottom: 25px;
        }
        header h1 {
            margin: 0 0 8px 0;
            font-size: 24px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        header p {
            margin: 0;
            opacity: 0.9;
            font-size: 14.5px;
        }
        .main-card {
            background: var(--card);
            border-radius: 12px;
            padding: 25px 30px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.04);
            border: 1px solid var(--border);
            margin-bottom: 25px;
        }
        .tabs {
            display: flex;
            gap: 12px;
            margin-bottom: 20px;
            border-bottom: 2px solid var(--border);
            padding-bottom: 12px;
        }
        .tab-btn {
            background: none;
            border: none;
            font-size: 15px;
            font-weight: 600;
            color: #64748b;
            cursor: pointer;
            padding: 8px 16px;
            border-radius: 6px;
            transition: all 0.2s;
        }
        .tab-btn.active {
            color: var(--primary);
            background: #e6f0fa;
        }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        
        .upload-box {
            border: 2px dashed #94a3b8;
            border-radius: 10px;
            padding: 30px;
            text-align: center;
            background: #fafcff;
            cursor: pointer;
            transition: border-color 0.2s;
        }
        .upload-box:hover {
            border-color: var(--primary);
        }
        .upload-box input {
            display: none;
        }
        .select-box {
            width: 100%;
            padding: 12px 16px;
            border-radius: 8px;
            border: 1px solid #cbd5e1;
            font-size: 15px;
            margin-bottom: 15px;
        }
        .btn-submit {
            background: var(--primary);
            color: white;
            border: none;
            padding: 13px 28px;
            font-size: 15.5px;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            transition: background 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }
        .btn-submit:hover {
            background: #002244;
        }
        .btn-submit:disabled {
            background: #94a3b8;
            cursor: not-allowed;
        }
        .query-preview {
            background: #f8fafc;
            border-left: 4px solid var(--primary);
            padding: 15px 20px;
            border-radius: 0 8px 8px 0;
            margin-top: 20px;
            display: none;
        }
        .results-section {
            margin-top: 30px;
            display: none;
        }
        .result-card {
            background: white;
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 18px 22px;
            margin-bottom: 15px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
            transition: transform 0.15s, border-color 0.15s;
        }
        .result-card:hover {
            transform: translateY(-2px);
            border-color: var(--primary);
        }
        .result-card.top1 {
            border: 2px solid #22c55e;
            background: #fafffc;
        }
        .rank-badge {
            font-size: 20px;
            font-weight: 800;
            color: #64748b;
            min-width: 45px;
        }
        .top1 .rank-badge { color: #16a34a; }
        .info-col {
            flex: 1;
            padding: 0 20px;
        }
        .info-col h4 {
            margin: 0 0 5px 0;
            font-size: 16px;
            color: var(--primary);
        }
        .tag {
            display: inline-block;
            font-size: 12px;
            font-weight: 600;
            padding: 2px 8px;
            border-radius: 4px;
            background: #e2e8f0;
            margin-right: 6px;
        }
        .tag-voice { background: #e0f2fe; color: #0284c7; }
        .tag-spk { background: #fef3c7; color: #b45309; }
        .metric {
            font-size: 13px;
            color: #64748b;
            margin-top: 6px;
        }
        .sim-col {
            text-align: right;
            min-width: 130px;
            padding-right: 20px;
        }
        .sim-val {
            font-size: 22px;
            font-weight: 800;
            color: var(--primary);
        }
        .top1 .sim-val { color: #16a34a; }
        .player-col {
            min-width: 250px;
        }
        audio {
            height: 38px;
            width: 100%;
        }
        .loading {
            text-align: center;
            padding: 30px;
            display: none;
        }
        .spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid var(--primary);
            border-radius: 50%;
            width: 36px;
            height: 36px;
            animation: spin 1s linear infinite;
            margin: 0 auto 12px auto;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Hệ CSDL Đa Phương Tiện - Hệ Thống Tìm Kiếm Giọng Nói Nam</h1>
            <p>Bài tập lớn: Nhận diện & Truy vấn Top-5 file âm thanh tương đồng nhất | Vector 15D (13 MFCC + F0 Median + Spectral Centroid)</p>
        </header>

        <div class="main-card">
            <div class="tabs">
                <button class="tab-btn active" onclick="switchTab('upload')">1. Tải lên tệp âm thanh WAV mới</button>
                <button class="tab-btn" onclick="switchTab('sample')">2. Chọn nhanh file mẫu có sẵn trong CSDL</button>
            </div>

            <!-- Tab 1: Upload WAV file -->
            <div id="tab-upload" class="tab-content active">
                <div class="upload-box" onclick="document.getElementById('fileInput').click()">
                    <input type="file" id="fileInput" accept=".wav" onchange="handleFileSelect(event)">
                    <p style="font-size: 32px; margin: 0 0 10px 0;">🎙️</p>
                    <p style="font-size: 16px; font-weight: 600; margin: 0 0 5px 0;">Nhấn vào đây để tải file .WAV từ máy tính</p>
                    <p style="font-size: 13px; color: #64748b; margin: 0;">(Chấp nhận mọi file giọng nam, 16kHz Mono hoặc tự động quy đổi)</p>
                </div>
            </div>

            <!-- Tab 2: Chọn mẫu -->
            <div id="tab-sample" class="tab-content">
                <p style="font-size: 14px; color: #64748b; margin-top: 0;">Chọn thử một file có sẵn trong 1.085 file để kiểm tra xem hệ thống có trả về chính nó ở vị trí Top 1 (100%) và các file cùng người nói hay không:</p>
                <select id="sampleSelect" class="select-box" onchange="handleSampleSelect()">
                    <option value="">-- Chọn một file mẫu để test --</option>
                    <option value="Male0001.wav">Male0001.wav (VIVOSSPK12 - Nam trung Baritone)</option>
                    <option value="Male0050.wav">Male0050.wav (VIVOSSPK12 - Nam trung Baritone)</option>
                    <option value="Male0100.wav">Male0100.wav (VIVOSSPK15 - Nam cao Tenor)</option>
                    <option value="Male0200.wav">Male0200.wav (VIVOSSPK19 - Nam cao Tenor)</option>
                    <option value="Male0300.wav">Male0300.wav (VIVOSSPK20 - Nam cao Tenor)</option>
                    <option value="Male0400.wav">Male0400.wav (VIVOSSPK21 - Nam trung Baritone)</option>
                    <option value="Male0500.wav">Male0500.wav (VIVOSSPK24 - Nam trầm Bass)</option>
                    <option value="Male0600.wav">Male0600.wav (VIVOSSPK27 - Nam cao Tenor)</option>
                    <option value="Male0700.wav">Male0700.wav (VIVOSSPK29 - Nam trung Baritone)</option>
                    <option value="Male0800.wav">Male0800.wav (VIVOSSPK32 - Nam cao Tenor)</option>
                    <option value="Male0900.wav">Male0900.wav (VIVOSSPK33 - Nam trung Baritone)</option>
                    <option value="Male1000.wav">Male1000.wav (VIVOSSPK36 - Nam cao Tenor)</option>
                    <option value="Male1050.wav">Male1050.wav (VIVOSSPK37 - Nam trung Baritone)</option>
                </select>
            </div>

            <!-- Query Preview -->
            <div id="queryPreview" class="query-preview">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <span style="font-weight: 700; color: var(--primary);" id="queryName">File đã chọn</span>
                        <div id="queryStats" style="font-size: 13px; color: #64748b; margin-top: 4px;"></div>
                    </div>
                    <div style="min-width: 250px;">
                        <audio id="queryAudio" controls></audio>
                    </div>
                </div>
            </div>

            <div style="margin-top: 20px; text-align: right;">
                <button id="btnSubmit" class="btn-submit" onclick="submitSearch()" disabled>
                    🔍 BẮT ĐẦU TÌM KIẾM TOP-5 TƯƠNG ĐỒNG
                </button>
            </div>

            <div id="loading" class="loading">
                <div class="spinner"></div>
                <p style="font-weight: 600; color: var(--primary); margin: 0;">Đang xử lý tách khoảng lặng (VAD), trích xuất 15D và so khớp CSDL...</p>
            </div>
        </div>

        <!-- Kết quả Top 5 -->
        <div id="resultsSection" class="results-section">
            <h3 style="color: var(--primary); margin: 0 0 15px 0;">KẾT QUẢ TOP 5 TỆP ÂM THANH GIỐNG NHẤT (SẮP XẾP GIẢM DẦN):</h3>
            <div id="resultsList"></div>
        </div>
    </div>

    <script>
        let selectedFile = null;
        let selectedSample = null;

        function switchTab(tab) {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            if(tab === 'upload') {
                document.querySelectorAll('.tab-btn')[0].classList.add('active');
                document.getElementById('tab-upload').classList.add('active');
            } else {
                document.querySelectorAll('.tab-btn')[1].classList.add('active');
                document.getElementById('tab-sample').classList.add('active');
            }
        }

        function handleFileSelect(e) {
            if (e.target.files.length > 0) {
                selectedFile = e.target.files[0];
                selectedSample = null;
                document.getElementById('queryName').innerText = "File tải lên: " + selectedFile.name;
                document.getElementById('queryStats').innerText = "Kích thước: " + (selectedFile.size / 1024).toFixed(1) + " KB";
                
                const audioPlayer = document.getElementById('queryAudio');
                audioPlayer.src = URL.createObjectURL(selectedFile);
                document.getElementById('queryPreview').style.display = 'block';
                document.getElementById('btnSubmit').disabled = false;
            }
        }

        function handleSampleSelect() {
            const val = document.getElementById('sampleSelect').value;
            if (val) {
                selectedSample = val;
                selectedFile = null;
                document.getElementById('queryName').innerText = "Tệp mẫu từ CSDL: " + val;
                document.getElementById('queryStats').innerText = "Nằm trong bộ ngữ liệu chuẩn 1.085 file";
                
                const audioPlayer = document.getElementById('queryAudio');
                audioPlayer.src = '/audio_by_name/' + val;
                document.getElementById('queryPreview').style.display = 'block';
                document.getElementById('btnSubmit').disabled = false;
            }
        }

        async function submitSearch() {
            const btn = document.getElementById('btnSubmit');
            btn.disabled = true;
            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultsSection').style.display = 'none';

            let formData = new FormData();
            if (selectedFile) {
                formData.append('audio', selectedFile);
            } else if (selectedSample) {
                formData.append('sample_name', selectedSample);
            }

            try {
                const res = await fetch('/api/search', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                displayResults(data);
            } catch (err) {
                alert('Có lỗi khi tìm kiếm: ' + err);
            } finally {
                btn.disabled = false;
                document.getElementById('loading').style.display = 'none';
            }
        }

        function displayResults(data) {
            const container = document.getElementById('resultsList');
            container.innerHTML = '';

            data.results.forEach(item => {
                const isTop1 = item.rank === 1;
                const card = document.createElement('div');
                card.className = 'result-card ' + (isTop1 ? 'top1' : '');

                card.innerHTML = `
                    <div class="rank-badge">#${item.rank}</div>
                    <div class="info-col">
                        <h4>${item.filename}</h4>
                        <div>
                            <span class="tag tag-spk">👤 Người nói: ${item.speaker_code}</span>
                            <span class="tag tag-voice">🎵 ${item.voice_type}</span>
                            <span class="tag">⏱️ ${item.duration_sec}s</span>
                        </div>
                        <div class="metric">
                            Cao độ Pitch: <b>${item.f0_median} Hz</b> | Trọng tâm phổ: <b>${item.sc_mean} Hz</b>
                        </div>
                    </div>
                    <div class="sim-col">
                        <div class="sim-val">${item.similarity_pct}%</div>
                        <div style="font-size: 11px; color: #64748b;">Độ tương đồng</div>
                    </div>
                    <div class="player-col">
                        <audio controls src="/audio_by_name/${encodeURIComponent(item.filename)}"></audio>
                        <div style="font-size: 10.5px; color: #64748b; margin-top: 5px; word-break: break-all;">📁 ${item.filepath}</div>
                    </div>
                `;
                container.appendChild(card);
            });

            document.getElementById('resultsSection').style.display = 'block';
            document.getElementById('resultsSection').scrollIntoView({ behavior: 'smooth' });
        }
    </script>
</body>
</html>
"""

# ==============================================================================
# 4. HTTP REQUEST HANDLER
# ==============================================================================
class VoiceSearchHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        
        # Trang chủ UI
        if path == '/' or path == '/index.html':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode('utf-8'))
            return
            
        # Phát file audio theo tên (e.g., /audio_by_name/Male0001.wav)
        if path.startswith('/audio_by_name/'):
            fname = urllib.parse.unquote(path[len('/audio_by_name/'):])
            if fname in FILENAMES:
                idx = FILENAMES.index(fname)
                fp = FILEPATHS[idx]
                full_audio_path = fp if os.path.isabs(fp) else os.path.join(BASE_DIR, fp)
                self.serve_audio_file(full_audio_path)
                return

        # Phát file audio theo đường dẫn (hỗ trợ cả đường dẫn tuyệt đối hoặc tương đối)
        if path.startswith('/audio/'):
            raw_path = urllib.parse.unquote(path[len('/audio/'):])
            if os.path.isabs(raw_path) and os.path.exists(raw_path):
                full_audio_path = raw_path
            else:
                full_audio_path = os.path.join(BASE_DIR, raw_path)
            self.serve_audio_file(full_audio_path)
            return

        self.send_response(404)
        self.end_headers()
        self.wfile.write(b"404 Not Found")

    def serve_audio_file(self, full_path):
        if os.path.exists(full_path):
            self.send_response(200)
            self.send_header('Content-Type', 'audio/wav')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(os.path.getsize(full_path)))
            self.end_headers()
            with open(full_path, 'rb') as f:
                self.wfile.write(f.read())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == '/api/search':
            content_type = self.headers.get('Content-Type', '')
            content_length = int(self.headers.get('Content-Length', 0))
            post_body = self.rfile.read(content_length)

            raw_vector = None
            query_name = ""

            # Trường hợp 1: Nhận file upload qua multipart/form-data
            if 'multipart/form-data' in content_type:
                boundary = content_type.split('boundary=')[-1].encode()
                parts = post_body.split(b'--' + boundary)
                
                audio_bytes = None
                sample_name = None
                
                for part in parts:
                    if b'name="sample_name"' in part:
                        lines = part.split(b'\r\n\r\n')
                        if len(lines) > 1:
                            sample_name = lines[1].split(b'\r\n')[0].decode('utf-8').strip()
                    elif b'name="audio"' in part:
                        lines = part.split(b'\r\n\r\n')
                        if len(lines) > 1:
                            # Tách dữ liệu audio
                            audio_bytes = lines[1].rstrip(b'\r\n')

                # Nếu là chọn sample trong dataset
                if sample_name and sample_name in FILENAMES:
                    idx = FILENAMES.index(sample_name)
                    raw_vector = FEATURE_MATRIX[idx]
                    query_name = sample_name
                # Nếu là file audio tải lên
                elif audio_bytes and len(audio_bytes) > 100:
                    try:
                        with io.BytesIO(audio_bytes) as bio:
                            signal, sr = sf.read(bio)
                        # Trích xuất vector 15 chiều trực tiếp
                        raw_vector, _, _ = extract_features_from_audio(signal, sr)
                        query_name = "Uploaded Audio"
                    except Exception as e:
                        print("Lỗi đọc file upload:", e)

            if raw_vector is not None:
                top5 = search_top5_voices(raw_vector)
                resp = json.dumps({'status': 'success', 'query': query_name, 'results': top5})
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.end_headers()
                self.wfile.write(resp.encode('utf-8'))
                return

            self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'status': 'error', 'message': 'Không thể phân tích file âm thanh'}).encode('utf-8'))

def run_server():
    server = HTTPServer(('127.0.0.1', PORT), VoiceSearchHandler)
    print("\n" + "=" * 80)
    print(f"HỆ THỐNG TÌM KIẾM GIỌNG NÓI TƯƠNG ĐỒNG ĐÃ KHỞI CHẠY THÀNH CÔNG!")
    print(f"👉 Mở trình duyệt Web (Chrome, Edge) và truy cập: http://localhost:{PORT}")
    print("=" * 80)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == '__main__':
    run_server()
