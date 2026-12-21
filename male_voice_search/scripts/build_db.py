"""Trích xuất đặc trưng một lần và cập nhật MySQL, SQLite."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cau_hinh
from core import database as csdl
from core.feature_extractor import extract_features as trich_xuat


def doc_va_chuan_hoa():
    cac_tep = sorted(cau_hinh.DATASET_DIR.glob("VIVOSSPK*/*.wav"))
    if not cac_tep or len({tep.name.casefold() for tep in cac_tep}) != len(cac_tep):
        raise ValueError("Cần có tệp WAV và tên mỗi tệp phải duy nhất.")
    ban_ghi = []
    for thu_tu, tep in enumerate(cac_tep, 1):
        dac_trung = trich_xuat(tep, include_trace=False)
        ban_ghi.append((tep, dac_trung))
        if thu_tu % 100 == 0 or thu_tu == len(cac_tep):
            print(f"Đã trích xuất {thu_tu}/{len(cac_tep)} tệp.", flush=True)
    # Mỗi hàng là một tệp, mỗi cột là một đặc trưng cần chuẩn hóa.
    ma_tran = np.asarray([dac_trung["vector_raw"] for _, dac_trung in ban_ghi])
    if ma_tran.shape != (len(cac_tep), 15) or not np.isfinite(ma_tran).all():
        raise ValueError("Vector đặc trưng phải có 15 giá trị hữu hạn.")
    trung_binh, do_lech = ma_tran.mean(axis=0), ma_tran.std(axis=0)
    do_lech[do_lech < 1e-9] = 1
    return ban_ghi, trung_binh, do_lech, (ma_tran - trung_binh) / do_lech

def cap_nhat_tep_mysql(ket_noi, ma, tep, duong_dan, dac_trung, vector_z):
    # Giữ audio_id khi cập nhật tệp đã có trong MySQL.
    csdl.upsert_speaker_placeholder(ket_noi, tep.parent.name)
    cac_cot = ("duration_sec", "sample_rate", "channels", "file_size_bytes",
               "total_frames", "speech_frames_ts", "voiced_frames_tv")
    phep_gan = ", ".join(f"{cot}=?" for cot in cac_cot)
    ket_noi.execute(f"UPDATE audio_files SET speaker_id=?, file_path=?, bit_depth=16, {phep_gan} WHERE audio_id=?",
                    (tep.parent.name, duong_dan, *(dac_trung[cot] for cot in cac_cot), ma))
    vector = dac_trung["vector_raw"]
    cac_cot = ["audio_id", *csdl.ALL_FEATURE_COLUMNS, "vector_raw", "vector_norm"]
    ket_noi.execute(f"REPLACE INTO audio_features ({', '.join(cac_cot)}) "
                    f"VALUES ({', '.join(['?'] * len(cac_cot))})",
                    (ma, *vector, json.dumps(vector), json.dumps(vector_z)))


def ghi_csdl(he_csdl, ban_ghi, trung_binh, do_lech, ma_tran_z):
    csdl.init_db(cau_hinh.DB_PATH, backend=he_csdl)
    with csdl.get_connection(cau_hinh.DB_PATH, backend=he_csdl, allow_fallback=False) as ket_noi:
        ma_theo_ten = {}
        if he_csdl == "mysql":
            hang = ket_noi.execute("SELECT file_name, audio_id FROM audio_files FOR UPDATE").fetchall()
            ma_theo_ten = {dong["file_name"]: dong["audio_id"] for dong in hang}
            if ma_theo_ten.keys() - {tep.name for tep, _ in ban_ghi}:
                raise ValueError("MySQL chứa tệp ngoài bộ WAV. Hãy kiểm tra MYSQL_DB.")
        else:
            ket_noi.execute("BEGIN IMMEDIATE")
            for bang in ("audio_features", "audio_files", "speakers", "system_meta"):
                ket_noi.execute(f"DELETE FROM {bang}")
            if ket_noi.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_sequence'").fetchone():
                ket_noi.execute("DELETE FROM sqlite_sequence WHERE name='audio_files'")

        csdl.save_scaler_params(ket_noi, trung_binh, do_lech)
        tham_so = {ten.lower(): getattr(cau_hinh, ten) for ten in (
            "TARGET_PEAK", "F0_BAND_MARGIN_HZ", "SAMPLE_RATE", "FRAME_LENGTH", "HOP_LENGTH", "N_MELS", "N_MFCC", "VAD_TOP_DB",
            "VAD_MIN_RMS", "F0_MIN_HZ", "F0_MAX_HZ", "ACF_VOICED_THRESHOLD")}
        tham_so.update(window=cau_hinh.WINDOW_TYPE, pitch_method="acf")
        csdl.save_meta(ket_noi, "extraction_config", tham_so)
        for (tep, dac_trung), vector in zip(ban_ghi, ma_tran_z, strict=True):
            duong_dan = tep.relative_to(cau_hinh.PROJECT_ROOT).as_posix()
            vector_z = vector.tolist()
            if tep.name in ma_theo_ten:
                cap_nhat_tep_mysql(ket_noi, ma_theo_ten[tep.name], tep, duong_dan, dac_trung, vector_z)
            else:
                csdl.insert_audio_with_features(ket_noi, tep.parent.name, tep.name, duong_dan, dac_trung, vector_z)
        csdl.rebuild_speakers_summary(ket_noi)
        ket_noi.execute("DELETE FROM system_meta WHERE meta_key IN ('evaluation_summary','recommended_metric')")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mysql", "sqlite"), help="Chỉ ghi vào hệ CSDL đã chọn.")
    args = parser.parse_args()
    ket_qua = doc_va_chuan_hoa()
    co_loi = False
    for he_csdl in ((args.backend,) if args.backend else ("sqlite", "mysql")):
        try:
            ghi_csdl(he_csdl, *ket_qua)
            print(f"Đã ghi {len(ket_qua[0])} tệp vào {he_csdl}.", flush=True)
        except Exception as loi:
            co_loi = True
            print(f"Lỗi khi ghi vào {he_csdl}: {loi}", file=sys.stderr)
    if co_loi:
        raise SystemExit(1)
