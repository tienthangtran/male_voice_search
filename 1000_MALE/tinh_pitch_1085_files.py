"""
Script tinh toan Tan so co ban (F0 - Pitch) cho toan bo 1086 files giong nam
Luu ket qua chi tiet ra file CSV de mo bang Excel.
"""

import os
import sys
import wave
import csv
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

def compute_f0_file(fpath):
    """
    Trich xuat F0 (Pitch) theo phuong phap Normalized Autocorrelation (ACF) tren mien tan so (FFT).
    Co su dung Parabolic Interpolation de tang do chinh xac.
    """
    with wave.open(fpath, 'rb') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        signal = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0

    duration = len(signal) / sr

    # Tham so phan tich
    frame_len = int(sr * 0.035)  # 35ms (chua duoc it nhat 2-3 chu ky cua 70Hz)
    hop_len = int(sr * 0.015)    # 15ms
    min_lag = int(sr / 300)      # F0 toi da ~300 Hz
    max_lag = int(sr / 65)       # F0 toi thieu ~65 Hz

    f0_list = []
    rms_all = np.sqrt(np.mean(signal**2))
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

        # Nguong xac dinh am huu thanh (voiced)
        if best_val > 0.45:
            # Noi suy Parabolic de tinh lag le (sub-sample)
            if 0 < lag < len(norm_acf) - 1:
                alpha = norm_acf[lag - 1]
                beta = norm_acf[lag]
                gamma = norm_acf[lag + 1]
                denom = 2 * (2 * beta - alpha - gamma)
                if abs(denom) > 1e-6:
                    delta = (alpha - gamma) / denom
                    lag = lag + delta

            f0 = sr / lag
            if 65 <= f0 <= 300:
                f0_list.append(f0)

    if len(f0_list) >= 5:
        return {
            'duration': duration,
            'f0_mean': float(np.mean(f0_list)),
            'f0_median': float(np.median(f0_list)),
            'f0_min': float(np.min(f0_list)),
            'f0_max': float(np.max(f0_list)),
            'f0_std': float(np.std(f0_list)),
            'voiced_frames': len(f0_list)
        }
    else:
        return {
            'duration': duration,
            'f0_mean': 0.0,
            'f0_median': 0.0,
            'f0_min': 0.0,
            'f0_max': 0.0,
            'f0_std': 0.0,
            'voiced_frames': 0
        }

if __name__ == '__main__':
    dataset_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(dataset_dir, 'ket_qua_pitch_1085_files.csv')
    results = []

    print("=" * 80)
    print(f"{'STT':<5} | {'Người nói':<11} | {'Tên file':<13} | {'F0 Mean':<10} | {'F0 Median':<10} | {'Dải F0 (Min-Max)':<16} | {'Độ dài':<7}")
    print("=" * 80)

    stt = 0
    speaker_f0_map = {}

    speakers = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith('VIVOS')])

    for spk_name in speakers:
        spk_dir = os.path.join(dataset_dir, spk_name)
        for f in sorted(os.listdir(spk_dir)):
            if f.endswith('.wav'):
                stt += 1
                fpath = os.path.join(spk_dir, f)
                res = compute_f0_file(fpath)

                if spk_name not in speaker_f0_map:
                    speaker_f0_map[spk_name] = []

                if res['f0_mean'] > 0:
                    speaker_f0_map[spk_name].append(res['f0_mean'])

                # In ra man hinh
                f0_mean_str = f"{res['f0_mean']:.1f} Hz"
                f0_med_str = f"{res['f0_median']:.1f} Hz"
                f0_rng_str = f"{res['f0_min']:.0f} - {res['f0_max']:.0f} Hz"
                dur_str = f"{res['duration']:.2f}s"

                print(f"{stt:<5} | {spk_name:<11} | {f:<13} | {f0_mean_str:<10} | {f0_med_str:<10} | {f0_rng_str:<16} | {dur_str:<7}")

                results.append({
                    'STT': stt,
                    'Speaker': spk_name,
                    'Filename': f,
                    'Duration_s': round(res['duration'], 2),
                    'F0_Mean_Hz': round(res['f0_mean'], 2),
                    'F0_Median_Hz': round(res['f0_median'], 2),
                    'F0_Min_Hz': round(res['f0_min'], 2),
                    'F0_Max_Hz': round(res['f0_max'], 2),
                    'F0_Std_Hz': round(res['f0_std'], 2),
                    'Voiced_Frames': res['voiced_frames']
                })

    # Ghi vao CSV
    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        fieldnames = ['STT', 'Speaker', 'Filename', 'Duration_s', 'F0_Mean_Hz', 'F0_Median_Hz', 'F0_Min_Hz', 'F0_Max_Hz', 'F0_Std_Hz', 'Voiced_Frames']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Thong ke tong the
    all_f0_means = [r['F0_Mean_Hz'] for r in results if r['F0_Mean_Hz'] > 0]
    all_f0_medians = [r['F0_Median_Hz'] for r in results if r['F0_Median_Hz'] > 0]

    in_range_85_180 = [f for f in all_f0_means if 85.0 <= f <= 180.0]
    pct_in_range = len(in_range_85_180) / len(all_f0_means) * 100

    print("\n" + "=" * 80)
    print("BẢNG TỔNG HỢP CAO ĐỘ TRUNG BÌNH THEO TỪNG NGƯỜI NÓI (15 NGƯỜI NAM):")
    print("=" * 80)
    print(f"{'Người nói':<12} | {'Số file':<8} | {'F0 Mean (Hz)':<14} | {'F0 Min-Max giữa các file':<25} | {'Phân loại giọng'}")
    print("-" * 80)

    for spk, f0s in sorted(speaker_f0_map.items()):
        mean_spk = np.mean(f0s)
        min_spk = np.min(f0s)
        max_spk = np.max(f0s)
        
        # Phan loai am vuc giong nam
        if mean_spk < 130:
            voice_type = "Nam trầm (Bass)"
        elif mean_spk <= 155:
            voice_type = "Nam trung (Baritone)"
        else:
            voice_type = "Nam cao (Tenor)"

        print(f"{spk:<12} | {len(f0s):<8} | {mean_spk:<14.1f} | {min_spk:.1f} - {max_spk:.1f} Hz{'':<11} | {voice_type}")

    print("=" * 80)
    print("THỐNG KÊ TOÀN DIỆN TRÊN TOÀN BỘ TẬP DỮ LIỆU:")
    print(f"- Tổng số file đã xử lý: {len(results)} files")
    print(f"- F0 trung bình toàn bộ dataset : {np.mean(all_f0_means):.2f} Hz")
    print(f"- F0 trung vị (Median)          : {np.median(all_f0_medians):.2f} Hz")
    print(f"- File có F0 trung bình nhỏ nhất: {np.min(all_f0_means):.2f} Hz")
    print(f"- File có F0 trung bình lớn nhất: {np.max(all_f0_means):.2f} Hz")
    print(f"- Tỷ lệ file nằm trong dải 85 - 180 Hz: {pct_in_range:.2f}% ({len(in_range_85_180)}/{len(all_f0_means)} files)")
    print(f"- File CSV kết quả đã được lưu tại: {os.path.abspath(csv_file)}")
    print("=" * 80)
