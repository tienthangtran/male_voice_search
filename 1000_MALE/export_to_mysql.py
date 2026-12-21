import sqlite3
import os
import sys

sys.stdout.reconfigure(encoding='utf-8')

DB_PATH = 'voice_multimedia.db'
SQL_OUT_PATH = 'voice_multimedia_mysql.sql'

def export():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    lines = []
    lines.append('-- ==============================================================')
    lines.append('-- CSDL ĐA PHƯƠNG TIỆN: HỆ CSDL LƯU TRỮ VÀ TÌM KIẾM GIỌNG NÓI')
    lines.append('-- DÀNH CHO: MySQL / MariaDB (hỗ trợ utf8mb4 lưu tiếng Việt)')
    lines.append('-- ==============================================================\n')
    
    lines.append('CREATE DATABASE IF NOT EXISTS `voice_multimedia`')
    lines.append('  DEFAULT CHARACTER SET utf8mb4')
    lines.append('  DEFAULT COLLATE utf8mb4_unicode_ci;\n')
    lines.append('USE `voice_multimedia`;\n')
    
    lines.append('SET FOREIGN_KEY_CHECKS = 0;')
    lines.append('DROP TABLE IF EXISTS `features`;')
    lines.append('DROP TABLE IF EXISTS `audio_files`;')
    lines.append('DROP TABLE IF EXISTS `speakers`;')
    lines.append('SET FOREIGN_KEY_CHECKS = 1;\n')

    # 1. Bảng speakers
    lines.append('-- 1. Bảng thông tin người nói (speakers)')
    lines.append('''CREATE TABLE `speakers` (
    `speaker_id` INT AUTO_INCREMENT PRIMARY KEY,
    `speaker_code` VARCHAR(50) NOT NULL UNIQUE,
    `gender` VARCHAR(20) DEFAULT 'Male',
    `voice_type` VARCHAR(100),
    `total_files` INT DEFAULT 0
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;\n''')

    # 2. Bảng audio_files
    lines.append('-- 2. Bảng thông tin tệp âm thanh (audio_files)')
    lines.append('''CREATE TABLE `audio_files` (
    `file_id` INT AUTO_INCREMENT PRIMARY KEY,
    `speaker_id` INT NOT NULL,
    `filename` VARCHAR(100) NOT NULL UNIQUE,
    `filepath` VARCHAR(500) NOT NULL,
    `duration_sec` DECIMAL(6, 2) NOT NULL,
    `sample_rate` INT DEFAULT 16000,
    `channels` INT DEFAULT 1,
    `bit_depth` INT DEFAULT 16,
    `speech_frames` INT DEFAULT 0,
    `voiced_frames` INT DEFAULT 0,
    INDEX `idx_audio_speaker` (`speaker_id`),
    CONSTRAINT `fk_audio_speaker` FOREIGN KEY (`speaker_id`) REFERENCES `speakers`(`speaker_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;\n''')

    # 3. Bảng features
    lines.append('-- 3. Bảng vector 15 đặc trưng âm thanh (features)')
    lines.append('''CREATE TABLE `features` (
    `feature_id` INT AUTO_INCREMENT PRIMARY KEY,
    `file_id` INT NOT NULL UNIQUE,
    `c1` DOUBLE NOT NULL,
    `c2` DOUBLE NOT NULL,
    `c3` DOUBLE NOT NULL,
    `c4` DOUBLE NOT NULL,
    `c5` DOUBLE NOT NULL,
    `c6` DOUBLE NOT NULL,
    `c7` DOUBLE NOT NULL,
    `c8` DOUBLE NOT NULL,
    `c9` DOUBLE NOT NULL,
    `c10` DOUBLE NOT NULL,
    `c11` DOUBLE NOT NULL,
    `c12` DOUBLE NOT NULL,
    `c13` DOUBLE NOT NULL,
    `f0_median` DOUBLE NOT NULL,
    `sc_mean` DOUBLE NOT NULL,
    INDEX `idx_feat_file` (`file_id`),
    INDEX `idx_feat_f0` (`f0_median`),
    INDEX `idx_feat_sc` (`sc_mean`),
    CONSTRAINT `fk_feature_file` FOREIGN KEY (`file_id`) REFERENCES `audio_files`(`file_id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;\n''')

    # Dữ liệu speakers
    cur.execute('SELECT speaker_id, speaker_code, gender, voice_type, total_files FROM speakers ORDER BY speaker_id')
    lines.append('-- Dữ liệu mẫu bảng speakers')
    lines.append('INSERT INTO `speakers` (`speaker_id`, `speaker_code`, `gender`, `voice_type`, `total_files`) VALUES')
    spk_vals = []
    for r in cur.fetchall():
        vt = f"'{r[3]}'" if r[3] else "NULL"
        spk_vals.append(f"({r[0]}, '{r[1]}', '{r[2]}', {vt}, {r[4]})")
    lines.append(',\n'.join(spk_vals) + ';\n')

    # Dữ liệu audio_files
    cur.execute('''
    SELECT file_id, speaker_id, filename, filepath, duration_sec, sample_rate, channels, bit_depth, speech_frames, voiced_frames 
    FROM audio_files ORDER BY file_id
    ''')
    lines.append('-- Dữ liệu 1.085 tệp bảng audio_files')
    lines.append('INSERT INTO `audio_files` (`file_id`, `speaker_id`, `filename`, `filepath`, `duration_sec`, `sample_rate`, `channels`, `bit_depth`, `speech_frames`, `voiced_frames`) VALUES')
    af_vals = []
    for r in cur.fetchall():
        fp_escaped = r[3].replace('\\', '\\\\').replace("'", "\\'")
        af_vals.append(f"({r[0]}, {r[1]}, '{r[2]}', '{fp_escaped}', {r[4]}, {r[5]}, {r[6]}, {r[7]}, {r[8]}, {r[9]})")
    lines.append(',\n'.join(af_vals) + ';\n')

    # Dữ liệu features
    cur.execute('''
    SELECT feature_id, file_id, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, f0_median, sc_mean 
    FROM features ORDER BY feature_id
    ''')
    lines.append('-- Dữ liệu 1.085 vector 15 chiều bảng features')
    lines.append('INSERT INTO `features` (`feature_id`, `file_id`, `c1`, `c2`, `c3`, `c4`, `c5`, `c6`, `c7`, `c8`, `c9`, `c10`, `c11`, `c12`, `c13`, `f0_median`, `sc_mean`) VALUES')
    feat_vals = []
    for r in cur.fetchall():
        row_str = f"({r[0]}, {r[1]}, " + ", ".join(f"{x:.6f}" for x in r[2:]) + ")"
        feat_vals.append(row_str)
    lines.append(',\n'.join(feat_vals) + ';\n')

    # 4. View v_voice_catalog
    lines.append('-- 4. View tổng hợp v_voice_catalog')
    lines.append('''CREATE OR REPLACE VIEW `v_voice_catalog` AS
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
JOIN features f ON af.file_id = f.file_id;\n''')

    with open(SQL_OUT_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    conn.close()
    print(f"Đã xuất thành công file MySQL: {SQL_OUT_PATH} (kích thước: {os.path.getsize(SQL_OUT_PATH)/1024:.1f} KB)")

if __name__ == '__main__':
    export()
