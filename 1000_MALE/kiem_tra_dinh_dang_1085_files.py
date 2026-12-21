"""
Script kiem tra dinh dang ky thuat cua toan bo 1085 files am thanh giong nam:
- Su dung soundfile.info() (libsndfile)
- Kiem tra: Bit depth (16-bit PCM), Sample rate (16.000 Hz), So kenh (Mono - 1 kenh)
"""

import os
import sys
import soundfile as sf

sys.stdout.reconfigure(encoding='utf-8')

def verify_dataset_technical_specs():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    speakers = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith('VIVOS')])

    total_files = 0
    pcm16_count = 0
    sr16k_count = 0
    mono_count = 0
    errors = []

    print("=" * 75)
    print("TIẾN HÀNH KIỂM TRA ĐỊNH DẠNG TOÀN BỘ FILES VỚI soundfile.info()")
    print("=" * 75)

    sample_info_printed = False

    for spk in speakers:
        spk_dir = os.path.join(base_dir, spk)
        wav_files = sorted([f for f in os.listdir(spk_dir) if f.endswith('.wav')])
        
        for fname in wav_files:
            fpath = os.path.join(spk_dir, fname)
            total_files += 1
            try:
                info = sf.info(fpath)
                
                # In mau 1 file dau tien lam bang chung
                if not sample_info_printed:
                    print(f"[MẪU THÔNG TIN TỪ soundfile.info() CHO FILE ĐẦU TIÊN: {fname}]")
                    print(f"  - Format      : {info.format}")
                    print(f"  - Subtype     : {info.subtype} (Signed 16-bit PCM)")
                    print(f"  - Sample Rate : {info.samplerate} Hz")
                    print(f"  - Channels    : {info.channels} (1 = Mono)")
                    print(f"  - Duration    : {info.duration:.3f} s")
                    print("-" * 75)
                    sample_info_printed = True

                # Kiem tra 16-bit PCM
                if info.subtype == 'PCM_16':
                    pcm16_count += 1
                else:
                    errors.append(f"{fpath}: Subtype khong phai PCM_16 ({info.subtype})")

                # Kiem tra 16.000 Hz
                if info.samplerate == 16000:
                    sr16k_count += 1
                else:
                    errors.append(f"{fpath}: Sample rate khong phai 16000 ({info.samplerate})")

                # Kiem tra Mono
                if info.channels == 1:
                    mono_count += 1
                else:
                    errors.append(f"{fpath}: Channels khong phai 1 ({info.channels})")

            except Exception as e:
                errors.append(f"{fpath}: Loi doc file - {e}")

    print("\n" + "=" * 75)
    print("BÁO CÁO KẾT QUẢ KIỂM TRA TOÀN DIỆN (1.085 FILES):")
    print("=" * 75)
    print(f"- Tổng số files đã kiểm tra     : {total_files} files")
    print(f"- Đạt chuẩn 16-bit PCM (PCM_16) : {pcm16_count} / {total_files} files ({pcm16_count/total_files*100:.1f}%)")
    print(f"- Đạt chuẩn 16.000 Hz (16 kHz)  : {sr16k_count} / {total_files} files ({sr16k_count/total_files*100:.1f}%)")
    print(f"- Đạt chuẩn Đơn kênh (Mono)     : {mono_count} / {total_files} files ({mono_count/total_files*100:.1f}%)")
    
    if len(errors) == 0:
        print("\n=> KẾT LUẬN: 100% CÁC FILE ĐỀU ĐẠT CHUẨN KỸ THUẬT:")
        print("   16-bit Depth PCM | 16 kHz Sampling Rate | Mono 1 Channel!")
    else:
        print(f"\n=> PHÁT HIỆN {len(errors)} LỖI:")
        for err in errors[:10]:
            print(f"   ! {err}")

if __name__ == '__main__':
    verify_dataset_technical_specs()
