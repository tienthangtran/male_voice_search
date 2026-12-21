"""
Script vẽ biểu đồ Phân bố Mật độ Năng lượng Phổ (Power Spectral Density)
cho bộ dữ liệu 1000+ files giọng nói nam.

Kết quả:
- Biểu đồ: Đường phổ trung bình của từng người nói + đường trung bình toàn bộ dataset
"""

import os
import sys
import wave
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Dùng backend không cần GUI
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

sys.stdout.reconfigure(encoding='utf-8')

# ==============================
# CẤU HÌNH
# ==============================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FRAME_SIZE = 0.025   # 25ms
N_FFT = 512
OUTPUT_DIR = os.path.join(DATA_DIR, 'bieu_do')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# HÀM TÍNH PHỔ NĂNG LƯỢNG TRUNG BÌNH CHO 1 FILE
# ==============================
def compute_avg_spectrum(wav_path, n_fft=512):
    """Tính phổ công suất trung bình của 1 file WAV."""
    with wave.open(wav_path, 'rb') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        signal = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0

    frame_len = int(sr * FRAME_SIZE)
    hop_len = int(sr * 0.010)
    window = np.hamming(frame_len)

    spectra = []
    for i in range(0, len(signal) - frame_len, hop_len):
        frame = signal[i:i+frame_len] * window
        mag = np.abs(np.fft.rfft(frame, n=n_fft))
        power = mag ** 2
        spectra.append(power)

    avg_spectrum = np.mean(spectra, axis=0)
    freqs = np.fft.rfftfreq(n_fft, d=1/sr)
    return freqs, avg_spectrum, sr

# ==============================
# THU THẬP DỮ LIỆU TỪ TẤT CẢ CÁC FILE
# ==============================
speakers = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d)) and d.startswith('VIVOS')])
print(f"Tìm thấy {len(speakers)} người nói: {speakers}")

# Lưu phổ trung bình của TỪNG NGƯỜI NÓI
speaker_avg_spectra = {}
# Lưu phổ của TẤT CẢ các file để tính trung bình toàn bộ
all_spectra = []
freqs_global = None
sr_global = None

total_files = 0
for spk in speakers:
    spk_dir = os.path.join(DATA_DIR, spk)
    wav_files = sorted([f for f in os.listdir(spk_dir) if f.endswith('.wav')])
    
    spk_spectra = []
    for wf_name in wav_files:
        fpath = os.path.join(spk_dir, wf_name)
        try:
            freqs, spectrum, sr = compute_avg_spectrum(fpath, N_FFT)
            spk_spectra.append(spectrum)
            all_spectra.append(spectrum)
            if freqs_global is None:
                freqs_global = freqs
                sr_global = sr
            total_files += 1
        except Exception as e:
            print(f"  Lỗi khi xử lý {fpath}: {e}")
    
    if spk_spectra:
        speaker_avg_spectra[spk] = np.mean(spk_spectra, axis=0)
    
    print(f"  {spk}: đã xử lý {len(spk_spectra)} files")

# Phổ trung bình của TOÀN BỘ DATASET
overall_avg_spectrum = np.mean(all_spectra, axis=0)
print(f"\nTổng cộng đã xử lý: {total_files} files")

# ==============================
# TÍNH TỶ LỆ NĂNG LƯỢNG < 2500 Hz
# ==============================
idx_2500 = np.argmin(np.abs(freqs_global - 2500))
total_energy = np.sum(overall_avg_spectrum)
energy_below_2500 = np.sum(overall_avg_spectrum[:idx_2500+1])
ratio = energy_below_2500 / total_energy * 100
print(f"\nTỷ lệ năng lượng tập trung dưới 2500 Hz: {ratio:.1f}%")
print(f"Tỷ lệ năng lượng trên 2500 Hz: {100-ratio:.1f}%")

# ==============================
# BIỂU ĐỒ 1: PHỔ NĂNG LƯỢNG CỦA TỪNG NGƯỜI NÓI + TRUNG BÌNH TOÀN BỘ
# ==============================
fig, ax = plt.subplots(figsize=(14, 7))

# Bảng màu cho từng người nói
colors = plt.cm.tab20(np.linspace(0, 1, len(speakers)))

# Vẽ đường phổ từng người nói (mảnh, mờ)
for i, (spk, spectrum) in enumerate(speaker_avg_spectra.items()):
    spectrum_db = 10 * np.log10(spectrum + 1e-12)
    ax.plot(freqs_global, spectrum_db, color=colors[i], alpha=0.45, linewidth=1.0, label=spk)

# Vẽ đường TRUNG BÌNH TOÀN BỘ DATASET (đậm, nổi bật)
overall_db = 10 * np.log10(overall_avg_spectrum + 1e-12)
ax.plot(freqs_global, overall_db, color='red', linewidth=3.0, label=f'TRUNG BÌNH toàn bộ ({total_files} files)', zorder=10)

# Đánh dấu vạch 2500 Hz
ax.axvline(x=2500, color='black', linestyle='--', linewidth=1.5, alpha=0.8)
ax.text(2600, ax.get_ylim()[1] - 5, f'2500 Hz\n({ratio:.0f}% năng lượng\nnằm bên trái)', 
        fontsize=10, color='black', fontweight='bold', va='top')

# Tô màu vùng < 2500 Hz
ax.axvspan(0, 2500, alpha=0.08, color='blue', label='Vùng tập trung năng lượng (< 2500 Hz)')

ax.set_xlabel('Tần số (Hz)', fontsize=13, fontweight='bold')
ax.set_ylabel('Mật độ năng lượng phổ (dB)', fontsize=13, fontweight='bold')
ax.set_title(f'PHÂN BỐ MẬT ĐỘ NĂNG LƯỢNG PHỔ - BỘ DỮ LIỆU {total_files} FILES GIỌNG NAM\n(Power Spectral Density)', 
             fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=8, ncol=2)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 8000)

plt.tight_layout()
output_path_1 = os.path.join(OUTPUT_DIR, 'pho_nang_luong_giong_nam.png')
with open(output_path_1, 'wb') as f:
    fig.savefig(f, dpi=150, format='png', bbox_inches='tight')
print(f"\nĐã lưu biểu đồ: {output_path_1}")
plt.close(fig)

print(f"\n===== HOÀN TẤT =====")
print(f"Biểu đồ phổ đã được lưu tại: {os.path.abspath(output_path_1)}")
