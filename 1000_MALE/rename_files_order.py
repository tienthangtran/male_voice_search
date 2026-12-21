"""
Script doi ten file trong cac thu muc VIVOSSPK theo thu tu lien tuc:
- Thu vien 4 chu so: Male0001.wav -> Male1085.wav
- VIVOSSPK12: Male0001 -> Male0068
- VIVOSSPK15: Male0069 -> Male0139
- ...
- VIVOSSPK37: ... -> Male1085
Luu file mapping_renamed_1085.csv de tien theo doi.
"""

import os
import sys
import csv

sys.stdout.reconfigure(encoding='utf-8')

dataset_dir = os.path.dirname(os.path.abspath(__file__))
mapping_csv = os.path.join(dataset_dir, 'mapping_renamed_1085.csv')

speakers = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d)) and d.startswith('VIVOS')])

print(f"Tim thay {len(speakers)} thu muc nguoi noi.")

# Buoc 1: Thu thap danh sach can doi ten
rename_plan = []
stt = 0

for spk in speakers:
    spk_path = os.path.join(dataset_dir, spk)
    files = sorted([f for f in os.listdir(spk_path) if f.endswith('.wav')])
    for f in files:
        stt += 1
        new_name = f"Male{stt:04d}.wav"
        old_path = os.path.join(spk_path, f)
        temp_name = f"__temp_{stt:04d}__.wav"
        temp_path = os.path.join(spk_path, temp_name)
        new_path = os.path.join(spk_path, new_name)
        rename_plan.append({
            'stt': stt,
            'speaker': spk,
            'old_name': f,
            'old_path': old_path,
            'temp_path': temp_path,
            'new_name': new_name,
            'new_path': new_path
        })

print(f"Tong so file len ke hoach doi ten: {len(rename_plan)} files.")

# Buoc 2: Doi ten sang ten tam (tranh trung lap file hien co)
print("Dang thuc hien Buoc 1: Chuyen sang ten tam thoi de chong trung lap...")
for item in rename_plan:
    os.rename(item['old_path'], item['temp_path'])

# Buoc 3: Doi ten tu ten tam sang ten cuoi cung MaleXXXX.wav
print("Dang thuc hien Buoc 2: Chuyen sang ten chuan Male0001.wav -> Male1085.wav...")
for item in rename_plan:
    os.rename(item['temp_path'], item['new_path'])

# Buoc 4: Luu file mapping CSV
with open(mapping_csv, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=['STT', 'Speaker', 'Old_Filename', 'New_Filename'])
    writer.writeheader()
    for item in rename_plan:
        writer.writerow({
            'STT': item['stt'],
            'Speaker': item['speaker'],
            'Old_Filename': item['old_name'],
            'New_Filename': item['new_name']
        })

print("\n" + "=" * 80)
print(f"HOAN TAT DOI TEN {len(rename_plan)} FILES:")
print(f"- File dau tien : {rename_plan[0]['speaker']} / {rename_plan[0]['new_name']}")
print(f"- Chuyen giao 1 : {rename_plan[67]['speaker']} / {rename_plan[67]['new_name']} -> {rename_plan[68]['speaker']} / {rename_plan[68]['new_name']}")
print(f"- File cuoi cung: {rename_plan[-1]['speaker']} / {rename_plan[-1]['new_name']}")
print(f"- File mapping da luu tai: {mapping_csv}")
print("=" * 80)
