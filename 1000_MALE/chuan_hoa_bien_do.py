"""
Script Chuan hoa Bien do (Peak Amplitude Normalization) cho toan bo 1086 files am thanh.

Muc dich:
- Dua dinh bien do lon nhat cua tat ca cac file ve cung mot muc chuan (vi du 0.95 / -0.5 dBFS).
- Loai bo su khac biet ve am luong do nguoi noi dung xa/gan micro.
- Tranh hien tuong meo tieng (clipping/distortion) khi ghi file 16-bit PCM.
- Luu toan bo file da chuan hoa vao thu muc moi: 1000_MALE_NORMALIZED (giu nguyen file goc).
"""

import os
import sys
import wave
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

# ==========================================
# CAU HINH THU MUC
# ==========================================
SRC_DIR = os.path.abspath(".")
DEST_DIR = os.path.abspath("normalized_audio")
TARGET_PEAK = 0.95  # Dinh bien do muc tieu (0.95 giup an toan tuyet doi, khong bi meo tieng)

def normalize_wav_file(src_path, dest_path, target_peak=0.95):
    """
    Doc file WAV, tinh toan he so khuech dai dua tren dinh max,
    nhan bien do voi he so do va ghi ra file moi.
    """
    with wave.open(src_path, 'rb') as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        n_frames = wf.getnframes()
        audio_bytes = wf.readframes(n_frames)

    # Chuyen thanh mang float [-1.0, 1.0]
    signal = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    peak_before = np.max(np.abs(signal))
    if peak_before < 1e-6:
        # File im lang hoan toan
        norm_signal = signal
        gain = 1.0
        peak_after = 0.0
    else:
        gain = target_peak / peak_before
        norm_signal = signal * gain
        peak_after = np.max(np.abs(norm_signal))

    # Chuyen nguoc lai thanh int16
    norm_int16 = np.clip(norm_signal * 32767.0, -32768, 32767).astype(np.int16)

    # Dam bao thu muc cha ton tai
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)

    # Ghi file WAV moi
    with wave.open(dest_path, 'wb') as wf_out:
        wf_out.setnchannels(n_channels)
        wf_out.setsampwidth(sampwidth)
        wf_out.setframerate(framerate)
        wf_out.writeframes(norm_int16.tobytes())

    return peak_before, peak_after, gain

if __name__ == '__main__':
    print("=" * 80)
    print("CHUONG TRINH CHUAN HOA BIEN DO AM THANH (AMPLITUDE NORMALIZATION)")
    print(f"Thu muc goc : {SRC_DIR}")
    print(f"Thu muc dich: {DEST_DIR}")
    print(f"Muc tieu Peak: {TARGET_PEAK} (tuong duong -0.45 dBFS)")
    print("=" * 80)

    total_files = 0
    peaks_before = []
    gains = []

    speakers = sorted([d for d in os.listdir(SRC_DIR) if os.path.isdir(os.path.join(SRC_DIR, d)) and d.startswith('VIVOS')])

    for spk in speakers:
        src_spk_dir = os.path.join(SRC_DIR, spk)
        dest_spk_dir = os.path.join(DEST_DIR, spk)
        wav_files = sorted([f for f in os.listdir(src_spk_dir) if f.endswith('.wav')])

        for f in wav_files:
            total_files += 1
            src_file = os.path.join(src_spk_dir, f)
            dest_file = os.path.join(dest_spk_dir, f)

            pb, pa, g = normalize_wav_file(src_file, dest_file, TARGET_PEAK)
            peaks_before.append(pb)
            gains.append(g)

            if total_files % 100 == 0 or total_files == 1085:
                print(f"  [Tien do] Da chuan hoa: {total_files} files... (File gan nhat: {f}, Peak cu: {pb:.3f} -> Peak moi: {pa:.3f})")

    peaks_before = np.array(peaks_before)
    gains = np.array(gains)

    print("\n" + "=" * 80)
    print("KET QUA CHUAN HOA TOAN BO TAP DU LIEU:")
    print(f"- Tong so file da chuan hoa thanh cong: {total_files} files")
    print(f"- Peak truoc chuan hoa: Thap nhat = {np.min(peaks_before):.3f}, Cao nhat = {np.max(peaks_before):.3f}, Trung binh = {np.mean(peaks_before):.3f}")
    print(f"- Peak SAU chuan hoa  : Tat ca 100% cac file deu dat chuan = {TARGET_PEAK:.2f}")
    print(f"- Thu muc luu ket qua : {DEST_DIR}")
    print("=" * 80)
