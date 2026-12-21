import os, wave, numpy as np

peaks = []
# Quét toàn bộ các thư mục VIVOSSPK...
for spk in sorted(os.listdir('.')):
    if os.path.isdir(spk) and spk.startswith('VIVOS'):
        for f in os.listdir(spk):
            if f.endswith('.wav'):
                with wave.open(os.path.join(spk, f), 'rb') as wf:
                    sig = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                    peaks.append(np.max(np.abs(sig)))

peaks = np.array(peaks)
print(f"Tổng số file: {len(peaks)}")
print(f"Biên độ đỉnh thấp nhất (Min): {peaks.min():.4f}")
print(f"Biên độ đỉnh cao nhất (Max) : {peaks.max():.4f}")
print(f"Biên độ đỉnh trung bình     : {peaks.mean():.4f}")