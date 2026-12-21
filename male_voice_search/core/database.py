"""Database management module supporting both MySQL (PyMySQL) and SQLite.

Schema design (4 core relational tables + 1 metadata table):
1. speakers: Speaker summary (speaker_id, file_count, avg_f0, avg_centroid, voice_group).
2. audio_files: Audio metadata (file_name, file_path, duration, Ts/Tv frame counts).
3. audio_features: 15 explicit raw feature columns + JSON raw/normalized vectors.
4. scaler_params: Z-score mean and std for each of the 15 dimensions.
5. system_meta: Extraction configuration and cached evaluation results.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pymysql
from pymysql.cursors import DictCursor

import config

MFCC_COLUMNS = [f"mfcc_{i}" for i in range(1, 14)]
ALL_FEATURE_COLUMNS = MFCC_COLUMNS + ["f0_median", "spectral_centroid_mean"]


class DBConnection:
    """Unified connection wrapper over sqlite3 and pymysql (dict rows + '?' placeholders)."""

    def __init__(self, raw_conn: Any, backend: str):
        self._conn = raw_conn
        self.backend = backend

    def _adapt_sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.backend == "mysql" else sql

    def execute(self, sql: str, params: tuple | list = ()) -> Any:
        adapted = self._adapt_sql(sql)
        if self.backend == "mysql":
            cur = self._conn.cursor()
            cur.execute(adapted, tuple(params))
            return cur
        return self._conn.execute(adapted, tuple(params))

    def executemany(self, sql: str, seq_of_params: list[tuple | list]) -> Any:
        adapted = self._adapt_sql(sql)
        if self.backend == "mysql":
            cur = self._conn.cursor()
            cur.executemany(adapted, seq_of_params)
            return cur
        return self._conn.executemany(adapted, seq_of_params)

    def commit(self) -> None:
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "DBConnection":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is None:
            self._conn.commit()
        else:
            self._conn.rollback()
        self._conn.close()


def get_connection(
    db_path: str | Path = config.DB_PATH,
    backend: str | None = None,
    allow_fallback: bool = True,
) -> DBConnection:
    """Open a connection to MySQL or SQLite based on config.DB_BACKEND."""
    active_backend = (backend or config.DB_BACKEND).lower()
    if active_backend == "mysql":
        try:
            conn = pymysql.connect(
                host=config.MYSQL_HOST,
                port=config.MYSQL_PORT,
                user=config.MYSQL_USER,
                password=config.MYSQL_PASSWORD,
                database=config.MYSQL_DB,
                charset="utf8mb4",
                cursorclass=DictCursor,
                autocommit=False,
            )
            return DBConnection(conn, "mysql")
        except Exception as exc:
            if allow_fallback and Path(db_path).exists():
                print(f"[WARN] Không thể kết nối MySQL ({exc}). Tự động chuyển sang CSDL SQLite: {db_path}")
                conn = sqlite3.connect(str(db_path))
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA foreign_keys = ON;")
                return DBConnection(conn, "sqlite")
            raise

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return DBConnection(conn, "sqlite")


def init_mysql_schema(
    host: str = config.MYSQL_HOST,
    port: int = config.MYSQL_PORT,
    user: str = config.MYSQL_USER,
    password: str = config.MYSQL_PASSWORD,
    db_name: str = config.MYSQL_DB,
) -> None:
    """Create the MySQL database and all 5 relational tables if not present."""
    root_conn = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        charset="utf8mb4",
    )
    try:
        with root_conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        root_conn.commit()
    finally:
        root_conn.close()

    with get_connection(backend="mysql", allow_fallback=False) as conn:
        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS speakers (
                speaker_id VARCHAR(64) PRIMARY KEY,
                file_count INT NOT NULL DEFAULT 0,
                avg_f0 DOUBLE,
                avg_centroid DOUBLE,
                voice_group VARCHAR(64)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS audio_files (
                audio_id INT AUTO_INCREMENT PRIMARY KEY,
                speaker_id VARCHAR(64) NOT NULL,
                file_name VARCHAR(255) NOT NULL UNIQUE,
                file_path VARCHAR(512) NOT NULL,
                duration_sec DOUBLE NOT NULL,
                sample_rate INT NOT NULL,
                channels INT NOT NULL,
                bit_depth INT NOT NULL DEFAULT 16,
                file_size_bytes BIGINT NOT NULL,
                total_frames INT NOT NULL,
                speech_frames_ts INT NOT NULL,
                voiced_frames_tv INT NOT NULL,
                created_at VARCHAR(64) NOT NULL,
                INDEX idx_audio_files_speaker (speaker_id),
                CONSTRAINT fk_audio_speaker
                    FOREIGN KEY (speaker_id) REFERENCES speakers(speaker_id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS audio_features (
                audio_id INT PRIMARY KEY,
                mfcc_1 DOUBLE NOT NULL,
                mfcc_2 DOUBLE NOT NULL,
                mfcc_3 DOUBLE NOT NULL,
                mfcc_4 DOUBLE NOT NULL,
                mfcc_5 DOUBLE NOT NULL,
                mfcc_6 DOUBLE NOT NULL,
                mfcc_7 DOUBLE NOT NULL,
                mfcc_8 DOUBLE NOT NULL,
                mfcc_9 DOUBLE NOT NULL,
                mfcc_10 DOUBLE NOT NULL,
                mfcc_11 DOUBLE NOT NULL,
                mfcc_12 DOUBLE NOT NULL,
                mfcc_13 DOUBLE NOT NULL,
                f0_median DOUBLE NOT NULL,
                spectral_centroid_mean DOUBLE NOT NULL,
                vector_raw TEXT NOT NULL,
                vector_norm TEXT NOT NULL,
                CONSTRAINT fk_feat_audio
                    FOREIGN KEY (audio_id) REFERENCES audio_files(audio_id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS scaler_params (
                dim_index INT PRIMARY KEY,
                feature_name VARCHAR(64) NOT NULL,
                mean_val DOUBLE NOT NULL,
                std_val DOUBLE NOT NULL,
                updated_at VARCHAR(64) NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
            """
            CREATE TABLE IF NOT EXISTS system_meta (
                meta_key VARCHAR(128) PRIMARY KEY,
                meta_value LONGTEXT NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
            """,
        ]
        for stmt in ddl_statements:
            conn.execute(stmt)
        conn.commit()


def init_db(db_path: str | Path = config.DB_PATH, backend: str | None = None) -> None:
    """Create all tables if they do not already exist (for active backend)."""
    if (backend or config.DB_BACKEND) == "mysql":
        init_mysql_schema()
        return

    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(str(db_path))
    try:
        raw.execute("PRAGMA foreign_keys = ON;")
        raw.executescript(
            """
            CREATE TABLE IF NOT EXISTS speakers (
                speaker_id TEXT PRIMARY KEY,
                file_count INTEGER NOT NULL DEFAULT 0,
                avg_f0 REAL,
                avg_centroid REAL,
                voice_group TEXT
            );

            CREATE TABLE IF NOT EXISTS audio_files (
                audio_id INTEGER PRIMARY KEY AUTOINCREMENT,
                speaker_id TEXT NOT NULL,
                file_name TEXT NOT NULL UNIQUE,
                file_path TEXT NOT NULL,
                duration_sec REAL NOT NULL,
                sample_rate INTEGER NOT NULL,
                channels INTEGER NOT NULL,
                bit_depth INTEGER NOT NULL DEFAULT 16,
                file_size_bytes INTEGER NOT NULL,
                total_frames INTEGER NOT NULL,
                speech_frames_ts INTEGER NOT NULL,
                voiced_frames_tv INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (speaker_id) REFERENCES speakers(speaker_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audio_features (
                audio_id INTEGER PRIMARY KEY,
                mfcc_1 REAL NOT NULL,
                mfcc_2 REAL NOT NULL,
                mfcc_3 REAL NOT NULL,
                mfcc_4 REAL NOT NULL,
                mfcc_5 REAL NOT NULL,
                mfcc_6 REAL NOT NULL,
                mfcc_7 REAL NOT NULL,
                mfcc_8 REAL NOT NULL,
                mfcc_9 REAL NOT NULL,
                mfcc_10 REAL NOT NULL,
                mfcc_11 REAL NOT NULL,
                mfcc_12 REAL NOT NULL,
                mfcc_13 REAL NOT NULL,
                f0_median REAL NOT NULL,
                spectral_centroid_mean REAL NOT NULL,
                vector_raw TEXT NOT NULL,
                vector_norm TEXT NOT NULL,
                FOREIGN KEY (audio_id) REFERENCES audio_files(audio_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS scaler_params (
                dim_index INTEGER PRIMARY KEY,
                feature_name TEXT NOT NULL,
                mean_val REAL NOT NULL,
                std_val REAL NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS system_meta (
                meta_key TEXT PRIMARY KEY,
                meta_value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_audio_files_speaker ON audio_files(speaker_id);
            """
        )
        raw.commit()
    finally:
        raw.close()


def reset_db(db_path: str | Path = config.DB_PATH) -> None:
    """Reset the active database cleanly."""
    if config.DB_BACKEND == "mysql":
        init_mysql_schema()
        with get_connection(backend="mysql", allow_fallback=False) as conn:
            conn.execute("DELETE FROM audio_features;")
            conn.execute("DELETE FROM audio_files;")
            conn.execute("DELETE FROM speakers;")
            conn.execute("DELETE FROM scaler_params;")
            conn.execute("DELETE FROM system_meta;")
            conn.commit()
        return

    path = Path(db_path)
    if path.exists():
        path.unlink()
    init_db(path)


def upsert_speaker_placeholder(conn: DBConnection, speaker_id: str) -> None:
    """Ensure a speaker row exists before inserting child audio_files."""
    if conn.backend == "mysql":
        conn.execute(
            "INSERT IGNORE INTO speakers (speaker_id, file_count) VALUES (?, 0);",
            (speaker_id,),
        )
    else:
        conn.execute(
            "INSERT OR IGNORE INTO speakers (speaker_id, file_count) VALUES (?, 0);",
            (speaker_id,),
        )


def save_scaler_params(
    conn: DBConnection,
    means: np.ndarray | list[float],
    stds: np.ndarray | list[float],
) -> None:
    """Persist Z-score mean and std for all 15 feature dimensions."""
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute("DELETE FROM scaler_params;")
    rows = [
        (idx, config.FEATURE_NAMES[idx], float(means[idx]), float(stds[idx]), now)
        for idx in range(len(config.FEATURE_NAMES))
    ]
    conn.executemany(
        """
        INSERT INTO scaler_params (dim_index, feature_name, mean_val, std_val, updated_at)
        VALUES (?, ?, ?, ?, ?);
        """,
        rows,
    )


def load_scaler_params(conn: DBConnection) -> tuple[np.ndarray, np.ndarray]:
    """Load Z-score mean and std arrays ordered by dim_index."""
    rows = conn.execute(
        "SELECT mean_val, std_val FROM scaler_params ORDER BY dim_index ASC;"
    ).fetchall()
    if len(rows) != len(config.FEATURE_NAMES):
        raise RuntimeError("scaler_params table is empty or incomplete. Build database first.")
    means = np.array([r["mean_val"] for r in rows], dtype=np.float64)
    stds = np.array([r["std_val"] for r in rows], dtype=np.float64)
    stds = np.where(stds < 1e-9, 1.0, stds)
    return means, stds


def insert_audio_with_features(
    conn: DBConnection,
    speaker_id: str,
    file_name: str,
    file_path: str,
    feat: dict[str, Any],
    vector_norm: list[float],
) -> int:
    """Insert an audio file record and its 15D feature record, returning the new audio_id."""
    upsert_speaker_placeholder(conn, speaker_id)
    now = datetime.now().isoformat(timespec="seconds")

    cur = conn.execute(
        """
        INSERT INTO audio_files (
            speaker_id, file_name, file_path, duration_sec,
            sample_rate, channels, bit_depth, file_size_bytes,
            total_frames, speech_frames_ts, voiced_frames_tv, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            speaker_id,
            file_name,
            file_path,
            float(feat["duration_sec"]),
            int(feat["sample_rate"]),
            int(feat["channels"]),
            16,
            int(feat["file_size_bytes"]),
            int(feat["total_frames"]),
            int(feat["speech_frames_ts"]),
            int(feat["voiced_frames_tv"]),
            now,
        ),
    )
    audio_id = int(cur.lastrowid)
    vec_raw = [float(x) for x in feat["vector_raw"]]
    vec_norm = [round(float(x), 6) for x in vector_norm]

    placeholders = ", ".join(["?"] * 18)
    col_sql = ", ".join(["audio_id"] + ALL_FEATURE_COLUMNS + ["vector_raw", "vector_norm"])
    conn.execute(
        f"INSERT INTO audio_features ({col_sql}) VALUES ({placeholders});",
        [audio_id, *vec_raw, json.dumps(vec_raw), json.dumps(vec_norm)],
    )
    return audio_id


def classify_voice_group(avg_f0: float, low_cut: float, high_cut: float) -> str:
    """Classify speaker pitch group into Trầm / Tầm trung / Cao."""
    if avg_f0 < low_cut:
        return "Giọng trầm"
    if avg_f0 <= high_cut:
        return "Giọng tầm trung"
    return "Giọng cao"


def rebuild_speakers_summary(conn: DBConnection) -> None:
    """Recompute speaker aggregates (file_count, avg_f0, avg_centroid, voice_group)."""
    rows = conn.execute(
        """
        SELECT
            af.speaker_id,
            COUNT(af.audio_id) AS file_count,
            AVG(ft.f0_median) AS avg_f0,
            AVG(ft.spectral_centroid_mean) AS avg_centroid
        FROM audio_files af
        JOIN audio_features ft ON af.audio_id = ft.audio_id
        GROUP BY af.speaker_id
        ORDER BY af.speaker_id ASC;
        """
    ).fetchall()

    conn.execute(
        """DELETE FROM speakers
           WHERE NOT EXISTS (
               SELECT 1 FROM audio_files af WHERE af.speaker_id = speakers.speaker_id
           )"""
    )
    if not rows:
        return

    f0_values = [float(r["avg_f0"]) for r in rows]
    low_cut = float(np.percentile(f0_values, 33.33))
    high_cut = float(np.percentile(f0_values, 66.67))

    for r in rows:
        avg_f0 = round(float(r["avg_f0"]), 2)
        avg_cent = round(float(r["avg_centroid"]), 2)
        group = classify_voice_group(avg_f0, low_cut, high_cut)
        conn.execute(
            """
            UPDATE speakers
            SET file_count = ?, avg_f0 = ?, avg_centroid = ?, voice_group = ?
            WHERE speaker_id = ?;
            """,
            (int(r["file_count"]), avg_f0, avg_cent, group, r["speaker_id"]),
        )


def fetch_all_vectors(
    conn: DBConnection,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    """Load all audio records along with raw and normalized 15D feature matrices."""
    rows = conn.execute(
        """
        SELECT
            af.audio_id, af.speaker_id, af.file_name, af.file_path,
            af.duration_sec, af.sample_rate, af.speech_frames_ts, af.voiced_frames_tv,
            sp.voice_group,
            ft.f0_median, ft.spectral_centroid_mean, ft.vector_raw, ft.vector_norm
        FROM audio_files af
        JOIN audio_features ft ON af.audio_id = ft.audio_id
        LEFT JOIN speakers sp ON af.speaker_id = sp.speaker_id
        ORDER BY af.audio_id ASC;
        """
    ).fetchall()

    records: list[dict[str, Any]] = []
    raw_list: list[list[float]] = []
    norm_list: list[list[float]] = []

    for r in rows:
        vec_raw = json.loads(r["vector_raw"])
        vec_norm = json.loads(r["vector_norm"])
        records.append(
            {
                "audio_id": int(r["audio_id"]),
                "speaker_id": r["speaker_id"],
                "file_name": r["file_name"],
                "file_path": r["file_path"],
                "duration_sec": float(r["duration_sec"]),
                "sample_rate": int(r["sample_rate"]),
                "speech_frames_ts": int(r["speech_frames_ts"]),
                "voiced_frames_tv": int(r["voiced_frames_tv"]),
                "voice_group": r["voice_group"],
                "f0_median": float(r["f0_median"]),
                "spectral_centroid_mean": float(r["spectral_centroid_mean"]),
                "vector_raw": vec_raw,
            }
        )
        raw_list.append(vec_raw)
        norm_list.append(vec_norm)

    if not records:
        return [], np.empty((0, 15), dtype=np.float64), np.empty((0, 15), dtype=np.float64)

    return (
        records,
        np.array(raw_list, dtype=np.float64),
        np.array(norm_list, dtype=np.float64),
    )


def list_audio_files(
    conn: DBConnection,
    speaker_id: str | None = None,
    search: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Paginated query for the Database Management UI tab."""
    where_clauses: list[str] = []
    params: list[Any] = []
    if speaker_id:
        where_clauses.append("af.speaker_id = ?")
        params.append(speaker_id)
    if search:
        where_clauses.append("(af.file_name LIKE ? OR af.speaker_id LIKE ?)")
        like_q = f"%{search}%"
        params.extend([like_q, like_q])

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    total = int(
        conn.execute(
            f"SELECT COUNT(*) AS cnt FROM audio_files af {where_sql};",
            params,
        ).fetchone()["cnt"]
    )

    rows = conn.execute(
        f"""
        SELECT
            af.audio_id, af.speaker_id, af.file_name, af.file_path,
            af.duration_sec, af.sample_rate, af.channels, af.file_size_bytes,
            af.total_frames, af.speech_frames_ts, af.voiced_frames_tv, af.created_at,
            ft.f0_median, ft.spectral_centroid_mean, ft.vector_raw
        FROM audio_files af
        JOIN audio_features ft ON af.audio_id = ft.audio_id
        {where_sql}
        ORDER BY af.audio_id ASC
        LIMIT ? OFFSET ?;
        """,
        [*params, limit, offset],
    ).fetchall()

    items = []
    for r in rows:
        item = dict(r)
        item["vector_raw"] = json.loads(item["vector_raw"])
        items.append(item)
    return items, total


def get_audio_by_id(conn: DBConnection, audio_id: int) -> dict[str, Any] | None:
    """Fetch a single audio record joined with its features."""
    row = conn.execute(
        """
        SELECT
            af.*, ft.f0_median, ft.spectral_centroid_mean, ft.vector_raw, ft.vector_norm,
            sp.voice_group
        FROM audio_files af
        JOIN audio_features ft ON af.audio_id = ft.audio_id
        LEFT JOIN speakers sp ON af.speaker_id = sp.speaker_id
        WHERE af.audio_id = ?;
        """,
        (audio_id,),
    ).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["vector_raw"] = json.loads(data["vector_raw"])
    data["vector_norm"] = json.loads(data["vector_norm"])
    return data


def delete_audio_by_id(conn: DBConnection, audio_id: int) -> bool:
    """Delete an audio file record (cascades to audio_features) and refresh speaker stats."""
    cur = conn.execute("DELETE FROM audio_files WHERE audio_id = ?;", (audio_id,))
    deleted = cur.rowcount > 0
    if deleted:
        rebuild_speakers_summary(conn)
        conn.commit()
    return deleted


def get_db_stats(conn: DBConnection) -> dict[str, Any]:
    """Return high-level database statistics and speaker breakdown."""
    agg = conn.execute(
        """
        SELECT
            COUNT(*) AS total_files,
            COALESCE(SUM(file_size_bytes), 0) AS total_bytes,
            COALESCE(AVG(duration_sec), 0) AS avg_duration,
            COALESCE(MIN(duration_sec), 0) AS min_duration,
            COALESCE(MAX(duration_sec), 0) AS max_duration
        FROM audio_files;
        """
    ).fetchone()

    speakers = [
        dict(r)
        for r in conn.execute(
            "SELECT * FROM speakers ORDER BY speaker_id ASC;"
        ).fetchall()
    ]

    scaler = [
        dict(r)
        for r in conn.execute(
            "SELECT dim_index, feature_name, mean_val, std_val FROM scaler_params ORDER BY dim_index ASC;"
        ).fetchall()
    ]

    return {
        "backend": conn.backend,
        "total_files": int(agg["total_files"]),
        "total_speakers": len(speakers),
        "total_size_mb": round(float(agg["total_bytes"]) / (1024 * 1024), 2),
        "avg_duration_sec": round(float(agg["avg_duration"]), 3),
        "min_duration_sec": round(float(agg["min_duration"]), 3),
        "max_duration_sec": round(float(agg["max_duration"]), 3),
        "speakers": speakers,
        "scaler_params": scaler,
    }


def save_meta(conn: DBConnection, key: str, value: Any) -> None:
    """Persist JSON-serializable metadata into system_meta."""
    val_json = json.dumps(value, ensure_ascii=False)
    if conn.backend == "mysql":
        conn.execute(
            """
            INSERT INTO system_meta (meta_key, meta_value) VALUES (?, ?)
            ON DUPLICATE KEY UPDATE meta_value = VALUES(meta_value);
            """,
            (key, val_json),
        )
    else:
        conn.execute(
            """
            INSERT INTO system_meta (meta_key, meta_value) VALUES (?, ?)
            ON CONFLICT(meta_key) DO UPDATE SET meta_value = excluded.meta_value;
            """,
            (key, val_json),
        )


def load_meta(conn: DBConnection, key: str) -> Any | None:
    """Load JSON metadata from system_meta."""
    row = conn.execute(
        "SELECT meta_value FROM system_meta WHERE meta_key = ?;",
        (key,),
    ).fetchone()
    return json.loads(row["meta_value"]) if row else None
