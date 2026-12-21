-- MySQL 8. Trên Workbench, Ctrl + Shift + Enter để chạy toàn bộ.
USE male_voice_search;

SELECT DATABASE() AS ten_csdl,
       (SELECT COUNT(*) FROM audio_files) AS so_tep,
       (SELECT COUNT(*) FROM speakers) AS so_nguoi_noi,
       (SELECT COUNT(*) FROM audio_features) AS so_vector,
       (SELECT COUNT(*) FROM scaler_params) AS so_chieu;

-- Một WAV và đặc trưng tương ứng, liên kết qua audio_id.
SELECT a.file_name, a.speaker_id, a.file_path, a.sample_rate, a.duration_sec,
       a.speech_frames_ts, a.voiced_frames_tv, f.f0_median, f.spectral_centroid_mean,
       f.vector_raw, f.vector_norm
FROM audio_files AS a
JOIN audio_features AS f ON f.audio_id = a.audio_id
WHERE a.file_name = 'Male0001.wav';

-- Đối chiếu Top 5 với chế độ chọn tệp mẫu và đánh dấu loại chính tệp đó.
-- Mỗi tọa độ z của truy vấn được ghép với cùng chiều của ứng viên.
WITH query_vector AS (
    SELECT a.audio_id, q.dim_no, q.z
    FROM audio_files AS a
    JOIN audio_features AS f ON f.audio_id = a.audio_id
    CROSS JOIN JSON_TABLE(f.vector_norm, '$[*]' COLUMNS (
        dim_no FOR ORDINALITY, z DOUBLE PATH '$'
    )) AS q
    WHERE a.file_name = 'Male0001.wav'
), distances AS (
    SELECT f.audio_id, SQRT(SUM(POW(v.z - q.z, 2))) AS d
    FROM audio_features AS f
    CROSS JOIN JSON_TABLE(f.vector_norm, '$[*]' COLUMNS (
        dim_no FOR ORDINALITY, z DOUBLE PATH '$'
    )) AS v
    JOIN query_vector AS q ON q.dim_no = v.dim_no AND q.audio_id <> f.audio_id
    GROUP BY f.audio_id
)
SELECT a.file_name, a.speaker_id, ROUND(distances.d, 4) AS khoang_cach,
       ROUND(100 / (1 + distances.d / 15), 2) AS diem_tuong_dong
FROM distances
JOIN audio_files AS a ON a.audio_id = distances.audio_id
ORDER BY distances.d, a.audio_id
LIMIT 5;
