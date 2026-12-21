import os
import sys
import wave
import numpy as np
from scipy.fft import dct

sys.stdout.reconfigure(encoding='utf-8')

def get_mel_filterbank(sr, n_fft, n_mels=13, fmin=0, fmax=None):
    if fmax is None:
        fmax = sr / 2
    mel_min = 2595 * np.log10(1 + fmin / 700.0)
    mel_max = 2595 * np.log10(1 + fmax / 700.0)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = 700 * (10**(mel_points / 2595.0) - 1)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    fbank = np.zeros((n_mels, int(n_fft // 2 + 1)))
    for m in range(1, n_mels + 1):
        f_m_minus = bins[m - 1]
        f_m = bins[m]
        f_m_plus = bins[m + 1]
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1] + 1e-8)
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m] + 1e-8)
    return fbank

def extract_features(wav_path):
    with wave.open(wav_path, 'rb') as wf:
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        signal = np.frombuffer(wf.readframes(n_frames), dtype=np.int16).astype(np.float32) / 32768.0

    duration = len(signal) / sr
    rms = np.sqrt(np.mean(signal**2))
    zcr = np.mean(0.5 * np.abs(np.diff(np.sign(signal))))

    # 25ms frame, 10ms hop
    frame_len = int(sr * 0.025)
    hop_len = int(sr * 0.010)
    n_fft = 512
    window = np.hamming(frame_len)
    fbank = get_mel_filterbank(sr, n_fft, n_mels=13)

    freqs = np.fft.rfftfreq(n_fft, d=1/sr)
    centroids, rolloffs, bandwidths, pitches, mfcc_frames = [], [], [], [], []

    for i in range(0, len(signal) - frame_len, hop_len):
        frame = signal[i:i+frame_len] * window
        # Pad to n_fft
        mag = np.abs(np.fft.rfft(frame, n=n_fft))
        pow_frames = (mag ** 2) / n_fft
        mag_sum = np.sum(mag)

        if mag_sum > 1e-6:
            c = np.sum(freqs * mag) / mag_sum
            centroids.append(c)
            bw = np.sqrt(np.sum(((freqs - c)**2) * mag) / mag_sum)
            bandwidths.append(bw)
            cum_mag = np.cumsum(mag)
            idx = np.where(cum_mag >= 0.85 * mag_sum)[0][0]
            rolloffs.append(freqs[idx])

        # MFCC
        filter_banks = np.dot(fbank, pow_frames)
        filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
        log_mel = np.log(filter_banks)
        mfcc = dct(log_mel, type=2, norm='ortho')
        mfcc_frames.append(mfcc)

        # Pitch (Autocorrelation)
        if np.sum(frame**2) > 0.005:
            corr = np.correlate(frame, frame, mode='full')
            corr = corr[len(corr)//2:]
            min_lag = int(sr / 280) # 280Hz
            max_lag = int(sr / 75)  # 75Hz
            if max_lag < len(corr):
                lag = min_lag + np.argmax(corr[min_lag:max_lag])
                if corr[lag] > 0.35 * corr[0]:
                    pitches.append(sr / lag)

    mfcc_arr = np.array(mfcc_frames) if mfcc_frames else np.zeros((1, 13))
    mfcc_means = np.mean(mfcc_arr, axis=0)

    return {
        'duration': duration,
        'rms': rms,
        'zcr': zcr,
        'f0_mean': np.mean(pitches) if len(pitches) > 0 else 0.0,
        'f0_min': np.min(pitches) if len(pitches) > 0 else 0.0,
        'f0_max': np.max(pitches) if len(pitches) > 0 else 0.0,
        'centroid_mean': np.mean(centroids) if len(centroids) > 0 else 0.0,
        'rolloff_mean': np.mean(rolloffs) if len(rolloffs) > 0 else 0.0,
        'bandwidth_mean': np.mean(bandwidths) if len(bandwidths) > 0 else 0.0,
        'mfcc_means': mfcc_means
    }

if __name__ == '__main__':
    speakers = sorted([d for d in os.listdir('.') if os.path.isdir(d)])
    print(f"Loaded {len(speakers)} speakers.")
    print("-" * 110)
    print(f"{'Speaker':<12} | {'File':<14} | {'F0 Mean':<9} | {'F0 Range':<14} | {'Centroid':<10} | {'Rolloff':<10} | {'Bandwidth':<10} | {'RMS':<7} | {'ZCR':<7}")
    print("-" * 110)

    for spk in speakers[:8]: # Show first 8 speakers to illustrate differences
        wav_files = [f for f in os.listdir(spk) if f.endswith('.wav')]
        if not wav_files:
            continue
        sample_file = wav_files[0]
        fpath = os.path.join(spk, sample_file)
        feats = extract_features(fpath)
        f0_m = f"{feats['f0_mean']:.1f} Hz"
        f0_rng = f"{feats['f0_min']:.0f}-{feats['f0_max']:.0f} Hz"
        cent = f"{feats['centroid_mean']:.1f} Hz"
        roll = f"{feats['rolloff_mean']:.1f} Hz"
        bw = f"{feats['bandwidth_mean']:.1f} Hz"
        rms_val = f"{feats['rms']:.4f}"
        zcr_val = f"{feats['zcr']:.4f}"
        print(f"{spk:<12} | {sample_file:<14} | {f0_m:<9} | {f0_rng:<14} | {cent:<10} | {roll:<10} | {bw:<10} | {rms_val:<7} | {zcr_val:<7}")

    # Also show 2 different files from the SAME speaker to show consistency
    print("-" * 110)
    print("DEMO CÙNG 1 NGƯỜI NÓI (VIVOSSPK12 - kiểm tra tính nhất quán / tương đồng):")
    spk12_files = [f for f in os.listdir('VIVOSSPK12') if f.endswith('.wav')][:3]
    for sf in spk12_files:
        fpath = os.path.join('VIVOSSPK12', sf)
        feats = extract_features(fpath)
        f0_m = f"{feats['f0_mean']:.1f} Hz"
        f0_rng = f"{feats['f0_min']:.0f}-{feats['f0_max']:.0f} Hz"
        cent = f"{feats['centroid_mean']:.1f} Hz"
        roll = f"{feats['rolloff_mean']:.1f} Hz"
        bw = f"{feats['bandwidth_mean']:.1f} Hz"
        rms_val = f"{feats['rms']:.4f}"
        zcr_val = f"{feats['zcr']:.4f}"
        print(f"{'VIVOSSPK12':<12} | {sf:<14} | {f0_m:<9} | {f0_rng:<14} | {cent:<10} | {roll:<10} | {bw:<10} | {rms_val:<7} | {zcr_val:<7}")

    # Print MFCC sample vector
    feats_spk12 = extract_features(os.path.join('VIVOSSPK12', spk12_files[0]))
    print("-" * 110)
    print(f"Ví dụ giá trị thực tế của Vector 13 hệ số MFCC trung bình ({spk12_files[0]}):")
    print(np.round(feats_spk12['mfcc_means'], 3).tolist())
