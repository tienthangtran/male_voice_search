"""Central configuration for the Male Voice Search System."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = (
    BASE_DIR.parent.parent
    if BASE_DIR.parent.name == "1000_MALE" and (BASE_DIR.parent.parent / "1000_MALE").exists()
    else BASE_DIR.parent
)


def _load_env_file(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from .env if present (without extra dependencies)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file(BASE_DIR / ".env")

# Dataset directory (15 speakers, 1085 wav files)
DATASET_DIR = PROJECT_ROOT / "1000_MALE"

# Database backend: "mysql" or "sqlite"
DB_BACKEND = os.environ.get("DB_BACKEND", "sqlite").lower()

# SQLite database path (fallback / offline snapshot)
DB_PATH = BASE_DIR / "voice_db.sqlite"

# MySQL 8.0 connection settings
MYSQL_HOST = os.environ.get("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
MYSQL_USER = os.environ.get("MYSQL_USER", "root")
MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
MYSQL_DB = os.environ.get("MYSQL_DB", "male_voice_search")

# Upload directory for temporary query files & newly added files
UPLOAD_DIR = BASE_DIR / "uploads"

# Report & evaluation artifacts directory
REPORT_ASSETS_DIR = BASE_DIR / "report_assets"

# Audio & Feature Extraction Parameters (aligned with Report Section 2)
SAMPLE_RATE = 16000
TARGET_PEAK = 0.95      # Peak normalization target (-0.45 dBFS safe headroom)
FRAME_LENGTH = 512      # 32 ms at 16 kHz (PDF specifies 25-40 ms)
HOP_LENGTH = 160        # 10 ms hop (overlap)
WINDOW_TYPE = "hamming"
N_MELS = 40             # Mel filterbank channels (PDF mentions M=26 or M=40)
N_MFCC = 13             # c1..c13 (c0 is discarded)

# VAD (Voice Activity Detection) threshold to extract Ts speech frames
VAD_TOP_DB = 28.0
VAD_MIN_RMS = 0.003

# Pitch (F0) ACF parameters for adult male voices (PDF mentions 85-180 Hz typical)
F0_MIN_HZ = 65.0
F0_MAX_HZ = 260.0
F0_BAND_MARGIN_HZ = 2.0
ACF_VOICED_THRESHOLD = 0.40
PITCH_METHOD = "acf_peak"

FEATURE_NAMES = [f"c{i}" for i in range(1, 14)] + [
    "f0_median",
    "spectral_centroid_mean",
]

FEATURE_LABELS_VI = [f"MFCC c{i}" for i in range(1, 14)] + [
    "Pitch F0 trung vị (Hz)",
    "Spectral Centroid TB (Hz)",
]
