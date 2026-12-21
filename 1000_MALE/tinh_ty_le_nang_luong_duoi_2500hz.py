import os
import sys
import wave
import csv
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

def tinh_ty_le_nang_luong_duoi_2500hz(wav_path):
    with wave.open(wav_path, 'rb') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        signal = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32)

    fft_spectrum = np.fft.rfft(signal)
    power_spectrum = np.abs(fft_spectrum) ** 2
    freqs = np.fft.rfftfreq(len(signal), d=1/sr)

    tong_nang_luong = np.sum(power_spectrum)
    if tong_nang_luong == 0:
        return 0.0
    
    nang_luong_duoi_2500hz = np.sum(power_spectrum[freqs <= 2500])
    return (nang_luong_duoi_2500hz / tong_nang_luong) * 100

# ==========================================
# QUÉT VÀ IN TỪNG FILE TRONG 1085 FILES
# ==========================================
thu_muc_dataset = os.path.dirname(os.path.abspath(__file__))
file_csv = os.path.join(thu_muc_dataset, "ket_qua_nang_luong_1085_files.csv")
danh_sach_ket_qua = []
stt = 0

print(f"{'STT':<6} | {'Người nói':<12} | {'Tên file':<16} | {'Tỷ lệ năng lượng (<2500Hz)':<25}")
print("-" * 65)

speakers = sorted([d for d in os.listdir(thu_muc_dataset) if os.path.isdir(os.path.join(thu_muc_dataset, d)) and d.startswith('VIVOS')])

for nguoi_noi in speakers:
    spk_dir = os.path.join(thu_muc_dataset, nguoi_noi)
    for file in sorted(os.listdir(spk_dir)):
        if file.endswith('.wav'):
            stt += 1
            duong_dan_file = os.path.join(spk_dir, file)
            
            try:
                ty_le = tinh_ty_le_nang_luong_duoi_2500hz(duong_dan_file)
                # IN KẾT QUẢ TỪNG FILE RA MÀN HÌNH LUÔN:
                print(f"{stt:<6} | {nguoi_noi:<12} | {file:<16} | {ty_le:.2f}%")
                
                danh_sach_ket_qua.append({
                    'STT': stt,
                    'Speaker': nguoi_noi,
                    'Filename': file,
                    'Energy_Ratio_Below_2500Hz': f"{ty_le:.2f}%"
                })
            except Exception as e:
                pass

# ==========================================
# LƯU VÀO FILE CSV ĐỂ MỞ BẰNG EXCEL
# ==========================================
with open(file_csv, mode='w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=['STT', 'Speaker', 'Filename', 'Energy_Ratio_Below_2500Hz'])
    writer.writeheader()
    writer.writerows(danh_sach_ket_qua)

print("-" * 65)
print(f"Đã in xong toàn bộ {stt} files!")
print(f"Toàn bộ kết quả chi tiết đã được lưu vào file: {file_csv} (Mở bằng Excel cực đẹp)")

# import os
# import wave
# import numpy as np

# def tinh_ty_le_nang_luong_duoi_2500hz(wav_path):
#     with wave.open(wav_path, 'rb') as wf:
#         sr = wf.getframerate()
#         n_frames = wf.getnframes()
#         signal = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32)

#     # Biến đổi Fourier (FFT)
#     fft_spectrum = np.fft.rfft(signal)
#     power_spectrum = np.abs(fft_spectrum) ** 2
#     freqs = np.fft.rfftfreq(len(signal), d=1/sr)

#     # Tính tổng năng lượng và năng lượng dưới 2500 Hz
#     tong_nang_luong = np.sum(power_spectrum)
#     if tong_nang_luong == 0:
#         return 0.0
    
#     nang_luong_duoi_2500hz = np.sum(power_spectrum[freqs <= 2500])
#     return (nang_luong_duoi_2500hz / tong_nang_luong) * 100

# # ==========================================
# # QUÉT VÀ TÍNH TOÀN BỘ 1085 FILES
# # ==========================================
# danh_sach_ty_le = []
# thu_muc_dataset = "."  # Thư mục hiện tại (1000_MALE)

# print("Đang tính toán trên toàn bộ dataset...")

# for root, dirs, files in os.walk(thu_muc_dataset):
#     for file in files:
#         if file.endswith('.wav'):
#             duong_dan_file = os.path.join(root, file)
#             try:
#                 ty_le = tinh_ty_le_nang_luong_duoi_2500hz(duong_dan_file)
#                 danh_sach_ty_le.append(ty_le)
#             except Exception as e:
#                 pass

# # ==========================================
# # IN KẾT QUẢ THỐNG KÊ TOÀN DIỆN
# # ==========================================
# danh_sach_ty_le = np.array(danh_sach_ty_le)
# print("\n" + "="*50)
# print(f"Tổng số file đã quét thành công : {len(danh_sach_ty_le)} files")
# print(f"Tỷ lệ năng lượng TRUNG BÌNH (< 2500Hz): {np.mean(danh_sach_ty_le):.2f}%")
# print(f"File có tỷ lệ THẤP NHẤT          : {np.min(danh_sach_ty_le):.2f}%")
# print(f"File có tỷ lệ CAO NHẤT           : {np.max(danh_sach_ty_le):.2f}%")
# print(f"Độ lệch chuẩn (Std)              : {np.std(danh_sach_ty_le):.2f}%")
# print("="*50)