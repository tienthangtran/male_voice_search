"""
HỆ CSDL ĐA PHƯƠNG TIỆN - CÂU 3: TRIỂN KHAI TRÍCH RÚT ĐẶC TRƯNG VÀ XÂY DỰNG CSDL SQLITE
Tập dữ liệu: 1.085 file giọng nói nam (15 người nói)
Vector đặc trưng: 15 chiều (13 MFCC [c1->c13], 1 Pitch F0 median, 1 Spectral Centroid mean)
Cơ sở dữ liệu: SQLite (voice_multimedia.db)
"""

import os
import sys
import time
import sqlite3
import pandas as pd
import numpy as np
import soundfile as sf
import librosa

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, 'voice_multimedia.db')
PITCH_CSV = os.path.join(BASE_DIR, 'ket_qua_pitch_1085_files.csv')

def init_database(conn):
    """Khởi tạo cấu trúc các bảng trong SQLite Database"""
    cursor = conn.cursor()
    
    # 1. Bảng quản lý người nói (Speakers)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS speakers (
        speaker_id INTEGER PRIMARY KEY AUTOINCREMENT,
        speaker_code TEXT UNIQUE NOT NULL,
        gender TEXT DEFAULT 'Male',
        voice_type TEXT,
        total_files INTEGER DEFAULT 0
    )
    ''')
    
    # 2. Bảng quản lý tệp âm thanh (Audio Files)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS audio_files (
        file_id INTEGER PRIMARY KEY AUTOINCREMENT,
        speaker_id INTEGER NOT NULL,
        filename TEXT UNIQUE NOT NULL,
        filepath TEXT NOT NULL,
        duration_sec REAL NOT NULL,
        sample_rate INTEGER DEFAULT 16000,
        channels INTEGER DEFAULT 1,
        bit_depth INTEGER DEFAULT 16,
        speech_frames INTEGER DEFAULT 0,
        voiced_frames INTEGER DEFAULT 0,
        FOREIGN KEY (speaker_id) REFERENCES speakers(speaker_id) ON DELETE CASCADE
    )
    ''')
    
    # 3. Bảng quản lý vector đặc trưng 15 chiều (Features)
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS features (
        feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
        file_id INTEGER UNIQUE NOT NULL,
        c1 REAL NOT NULL,
        c2 REAL NOT NULL,
        c3 REAL NOT NULL,
        c4 REAL NOT NULL,
        c5 REAL NOT NULL,
        c6 REAL NOT NULL,
        c7 REAL NOT NULL,
        c8 REAL NOT NULL,
        c9 REAL NOT NULL,
        c10 REAL NOT NULL,
        c11 REAL NOT NULL,
        c12 REAL NOT NULL,
        c13 REAL NOT NULL,
        f0_median REAL NOT NULL,
        sc_mean REAL NOT NULL,
        FOREIGN KEY (file_id) REFERENCES audio_files(file_id) ON DELETE CASCADE
    )
    ''')
    
    # 4. Tạo các chỉ mục (Indexes) để tăng tốc độ truy vấn tìm kiếm
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_audio_speaker ON audio_files(speaker_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_feat_file ON features(file_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_feat_f0 ON features(f0_median)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_feat_sc ON features(sc_mean)')
    
    # 5. Tạo View tổng hợp dữ liệu để dễ dàng kiểm tra và truy vấn
    cursor.execute('''
    CREATE VIEW IF NOT EXISTS v_voice_catalog AS
    SELECT 
        af.file_id,
        af.filename,
        af.filepath,
        s.speaker_code,
        s.voice_type,
        af.duration_sec,
        af.speech_frames,
        af.voiced_frames,
        f.c1, f.c2, f.c3, f.c4, f.c5, f.c6, f.c7, f.c8, f.c9, f.c10, f.c11, f.c12, f.c13,
        f.f0_median,
        f.sc_mean
    FROM audio_files af
    JOIN speakers s ON af.speaker_id = s.speaker_id
    JOIN features f ON af.file_id = f.file_id
    ''')
    
    conn.commit()
    print("-> Đã khởi tạo cấu trúc CSDL SQLite thành công.")

def load_precomputed_pitch():
    """Tải trước bảng kết quả Pitch F0 đã đo đạc trước đó từ file CSV"""
    pitch_dict = {}
    if os.path.exists(PITCH_CSV):
        try:
            df = pd.read_csv(PITCH_CSV)
            for _, row in df.iterrows():
                fname = str(row['Filename']).strip()
                pitch_dict[fname] = {
                    'f0_median': float(row['F0_Median_Hz']),
                    'voiced_frames': int(row['Voiced_Frames']) if 'Voiced_Frames' in row and not pd.isna(row['Voiced_Frames']) else 0
                }
        except Exception as e:
            print(f"Cảnh báo khi đọc CSV pitch: {e}")
    return pitch_dict

def extract_audio_features(file_path):
    """
    Trích xuất vector 15 chiều cho 1 tệp âm thanh theo đúng đặc tả Chương 2:
    - Loại bỏ khoảng lặng (VAD) với ngưỡng năng lượng 25dB
    - MFCC: 13 hệ số (c1 -> c13, bỏ c0), lấy Mean qua các khung tiếng nói Ts
    - Spectral Centroid: Lấy Mean qua các khung tiếng nói Ts
    """
    signal, sr = sf.read(file_path)
    duration = len(signal) / sr
    
    # 1. Tách khoảng lặng (Voice Activity Detection - VAD)
    intervals = librosa.effects.split(signal, top_db=25)
    if len(intervals) > 0:
        speech_signal = np.concatenate([signal[start:end] for start, end in intervals])
    else:
        speech_signal = signal
        
    # 2. Trích xuất 13 hệ số MFCC (n_mfcc=14, cắt bỏ c0)
    # n_fft=512 (~32ms tại 16kHz), hop_length=256 (16ms)
    mfcc_matrix = librosa.feature.mfcc(y=speech_signal, sr=sr, n_mfcc=14, n_fft=512, hop_length=256)
    mfcc_13_frames = mfcc_matrix[1:]  # Lấy từ hàng 1 đến 13 (c1 -> c13)
    mfcc_mean_13 = np.mean(mfcc_13_frames, axis=1)  # Lấy trung bình toàn bộ khung tiếng nói Ts
    speech_frames_count = mfcc_13_frames.shape[1]
    
    # 3. Trích xuất Spectral Centroid
    sc_matrix = librosa.feature.spectral_centroid(y=speech_signal, sr=sr, n_fft=512, hop_length=256)
    sc_mean = float(np.mean(sc_matrix))
    
    return {
        'duration': duration,
        'speech_frames': speech_frames_count,
        'mfcc_13': mfcc_mean_13.tolist(),
        'sc_mean': sc_mean
    }

def populate_database():
    """Quét toàn bộ dữ liệu 1.085 file và nạp vào CSDL SQLite"""
    start_time = time.time()
    
    # Xóa file CSDL cũ nếu có để tạo mới hoàn toàn
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
        except Exception:
            pass
            
    conn = sqlite3.connect(DB_PATH)
    init_database(conn)
    cursor = conn.cursor()
    
    # Tải trước kết quả Pitch F0
    pitch_data = load_precomputed_pitch()
    print(f"-> Đã nạp thông tin Pitch F0 của {len(pitch_data)} tệp.")
    
    speakers = sorted([d for d in os.listdir(BASE_DIR) if os.path.isdir(os.path.join(BASE_DIR, d)) and d.startswith('VIVOS')])
    print(f"-> Phát hiện {len(speakers)} thư mục người nói: {speakers}")
    
    total_processed = 0
    speaker_files_map = {}
    
    print("\n" + "=" * 80)
    print("BẮT ĐẦU TRÍCH XUẤT ĐẶC TRƯNG VÀ NẠP DỮ LIỆU VÀO SQLITE...")
    print("=" * 80)
    
    for spk_code in speakers:
        spk_dir = os.path.join(BASE_DIR, spk_code)
        wav_files = sorted([f for f in os.listdir(spk_dir) if f.endswith('.wav')])
        
        # Thêm người nói vào bảng speakers
        cursor.execute('INSERT INTO speakers (speaker_code, gender, total_files) VALUES (?, ?, ?)',
                       (spk_code, 'Male', len(wav_files)))
        spk_id = cursor.lastrowid
        
        spk_f0s = []
        
        for fname in wav_files:
            fpath = os.path.abspath(os.path.join(spk_dir, fname))
            rel_path = os.path.join(spk_code, fname)
            
            # Trích xuất MFCC và Spectral Centroid
            feats = extract_audio_features(fpath)
            
            # Lấy Pitch F0 từ dữ liệu
            f0_info = pitch_data.get(fname, {'f0_median': 150.0, 'voiced_frames': 150})
            f0_val = f0_info['f0_median']
            voiced_frames = f0_info['voiced_frames']
            spk_f0s.append(f0_val)
            
            # 1. Thêm vào bảng audio_files (đường dẫn tương đối gọn nhẹ, cơ động)
            cursor.execute('''
            INSERT INTO audio_files (speaker_id, filename, filepath, duration_sec, sample_rate, channels, bit_depth, speech_frames, voiced_frames)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (spk_id, fname, rel_path, round(feats['duration'], 2), 16000, 1, 16, feats['speech_frames'], voiced_frames))
            file_id = cursor.lastrowid
            
            # 2. Thêm vào bảng features (13 MFCC + F0 median + SC mean)
            c = feats['mfcc_13']
            cursor.execute('''
            INSERT INTO features (file_id, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, f0_median, sc_mean)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (file_id, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12], f0_val, feats['sc_mean']))
            
            total_processed += 1
            if total_processed % 100 == 0 or total_processed == 1085:
                print(f"  [Tiến độ: {total_processed:>4}/1085 tệp] Đã nạp: {fname} (Speaker: {spk_code})")
        
        # Cập nhật phân loại dải giọng cho speaker (Trầm / Trung / Cao)
        avg_f0_spk = np.mean(spk_f0s)
        if avg_f0_spk < 130:
            v_type = "Nam trầm (Bass)"
        elif avg_f0_spk <= 155:
            v_type = "Nam trung (Baritone)"
        else:
            v_type = "Nam cao (Tenor)"
        cursor.execute('UPDATE speakers SET voice_type = ? WHERE speaker_id = ?', (v_type, spk_id))
    
    conn.commit()
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("HOÀN TẤT NẠP CƠ SỞ DỮ LIỆU SQLITE!")
    print("=" * 80)
    print(f"- Tổng số tệp đã xử lý và nạp vào DB: {total_processed} files")
    print(f"- Thời gian thực thi                  : {elapsed:.2f} giây")
    print(f"- Kích thước tệp CSDL (.db)           : {os.path.getsize(DB_PATH) / 1024:.2f} KB")
    print(f"- Đường dẫn tệp CSDL                  : {DB_PATH}")
    
    # In mẫu một số bản ghi kiểm tra
    print("\n[KIỂM TRA MẪU 3 BẢN GHI ĐẦU TIÊN TRONG VIEW v_voice_catalog]:")
    cursor.execute('SELECT file_id, filename, speaker_code, voice_type, duration_sec, f0_median, sc_mean, c1, c2, c3 FROM v_voice_catalog LIMIT 3')
    for row in cursor.fetchall():
        print(f"  File ID {row[0]}: {row[1]} | {row[2]} ({row[3]}) | Dur: {row[4]}s | F0: {row[5]:.1f}Hz | SC: {row[6]:.1f}Hz | c1: {row[7]:.2f}, c2: {row[8]:.2f}, c3: {row[9]:.2f}")
        
    conn.close()

if __name__ == '__main__':
    populate_database()
