"""Similarity search and ranking engine for the Male Voice Search System."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

import config
from core import database
from core.feature_extractor import extract_features


def compute_similarities(
    query_norm: np.ndarray,
    db_norm_matrix: np.ndarray,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute similarity scores (higher = more similar) and distances against all DB vectors.

    Returns:
        (similarity_pct, raw_scores, euclidean_distances)
    """
    diffs = db_norm_matrix - query_norm
    distances = np.linalg.norm(diffs, axis=1)

    if metric == "euclidean":
        # Monotonic conversion from Euclidean distance in 15D Z-score space to [0, 100]%
        raw_scores = 1.0 / (1.0 + distances / float(len(query_norm)))
        similarity_pct = np.round(raw_scores * 100.0, 2)
        return similarity_pct, raw_scores, distances

    if metric != "cosine":
        raise ValueError(f"Unknown metric: {metric}")
    # Cosine is used only by the offline evaluation.
    q_norm_len = float(np.linalg.norm(query_norm)) + 1e-12
    db_lens = np.linalg.norm(db_norm_matrix, axis=1) + 1e-12
    cos_sims = (db_norm_matrix @ query_norm) / (db_lens * q_norm_len)
    cos_sims = np.clip(cos_sims, -1.0, 1.0)
    # Map [-1, 1] or [0, 1] -> [0, 100]%: clamp negative to 0 for intuitive percentage display
    similarity_pct = np.round(np.clip(cos_sims, 0.0, 1.0) * 100.0, 2)
    return similarity_pct, cos_sims, distances


def _rank_top_k(
    query_raw: list[float],
    query_norm: np.ndarray,
    records: list[dict[str, Any]],
    db_norm_matrix: np.ndarray,
    top_k: int = 5,
    exclude_audio_id: int | None = None,
    exclude_file_name: str | None = None,
) -> list[dict[str, Any]]:
    """Score all DB records, sort descending by similarity, and return Top-K with deltas."""
    sim_pct, raw_scores, distances = compute_similarities(query_norm, db_norm_matrix)

    # fetch_all_vectors orders records by audio_id, also used to break distance ties.
    order = np.argsort(distances, kind="stable")
    q_raw_arr = np.array(query_raw, dtype=np.float64)

    top_results: list[dict[str, Any]] = []
    for idx in order:
        rec = records[int(idx)]
        if exclude_audio_id is not None and rec["audio_id"] == exclude_audio_id:
            continue
        if exclude_file_name is not None and rec["file_name"] == exclude_file_name:
            continue

        r_raw_arr = np.array(rec["vector_raw"], dtype=np.float64)
        r_norm_arr = db_norm_matrix[int(idx)]

        top_results.append(
            {
                "rank": len(top_results) + 1,
                "audio_id": rec["audio_id"],
                "speaker_id": rec["speaker_id"],
                "file_name": rec["file_name"],
                "file_path": rec["file_path"],
                "duration_sec": rec["duration_sec"],
                "speech_frames_ts": rec["speech_frames_ts"],
                "voiced_frames_tv": rec["voiced_frames_tv"],
                "voice_group": rec["voice_group"],
                "f0_median": rec["f0_median"],
                "spectral_centroid_mean": rec["spectral_centroid_mean"],
                "similarity_pct": float(sim_pct[int(idx)]),
                "raw_score": round(float(raw_scores[int(idx)]), 6),
                "euclidean_distance": round(float(distances[int(idx)]), 4),
                "vector_raw": [round(float(x), 4) for x in r_raw_arr],
                "vector_norm": [round(float(x), 4) for x in r_norm_arr],
                "delta_raw": [round(float(x), 4) for x in (r_raw_arr - q_raw_arr)],
                "delta_norm": [round(float(x), 4) for x in (r_norm_arr - query_norm)],
            }
        )
        if len(top_results) >= top_k:
            break

    return top_results


def search_by_file(
    file_path: str | Path,
    top_k: int = 5,
    exclude_file_name: str | None = None,
    include_trace: bool = True,
    db_path: str | Path = config.DB_PATH,
) -> dict[str, Any]:
    """Extract features from an input WAV file and search Top-K most similar voices in the active database."""
    t0 = time.perf_counter()
    feat = extract_features(file_path, include_trace=include_trace)
    t1 = time.perf_counter()

    with database.get_connection(db_path) as conn:
        means, stds = database.load_scaler_params(conn)
        records, _, db_norm_matrix = database.fetch_all_vectors(conn)

    if len(records) == 0:
        raise RuntimeError("Database has no audio feature vectors.")

    query_raw = feat["vector_raw"]
    query_norm = (np.array(query_raw, dtype=np.float64) - means) / stds

    results = _rank_top_k(
        query_raw=query_raw,
        query_norm=query_norm,
        records=records,
        db_norm_matrix=db_norm_matrix,
        top_k=top_k,
        exclude_file_name=exclude_file_name,
    )
    t2 = time.perf_counter()

    return {
        "metric": "euclidean",
        "query_info": {
            "file_name": Path(file_path).name,
            "duration_sec": feat["duration_sec"],
            "sample_rate": feat["sample_rate"],
            "orig_sample_rate": feat["orig_sample_rate"],
            "orig_channels": feat["orig_channels"],
            "total_frames": feat["total_frames"],
            "speech_frames_ts": feat["speech_frames_ts"],
            "voiced_frames_tv": feat["voiced_frames_tv"],
            "f0_median": feat["f0_median"],
            "spectral_centroid_mean": feat["spectral_centroid_mean"],
            "vector_raw": [round(float(x), 4) for x in query_raw],
            "vector_norm": [round(float(x), 4) for x in query_norm],
            "trace": feat.get("trace"),
        },
        "feature_names": config.FEATURE_NAMES,
        "feature_labels": config.FEATURE_LABELS_VI,
        "scaler_params": {
            "means": [round(float(x), 4) for x in means],
            "stds": [round(float(x), 4) for x in stds],
        },
        "results": results,
        "timing_ms": {
            "extract_ms": round((t1 - t0) * 1000.0, 2),
            "search_ms": round((t2 - t1) * 1000.0, 2),
            "total_ms": round((t2 - t0) * 1000.0, 2),
        },
        "db_total_searched": len(records),
    }


def search_by_audio_id(
    audio_id: int,
    top_k: int = 5,
    exclude_self: bool = False,
    include_trace: bool = True,
    db_path: str | Path = config.DB_PATH,
) -> dict[str, Any]:
    """Query using an existing audio file in the database (quick sample demo mode)."""
    with database.get_connection(db_path) as conn:
        item = database.get_audio_by_id(conn, audio_id)
        if item is None:
            raise ValueError(f"audio_id={audio_id} not found in database.")
        means, stds = database.load_scaler_params(conn)
        records, _, db_norm_matrix = database.fetch_all_vectors(conn)

    abs_path = config.PROJECT_ROOT / item["file_path"]
    t0 = time.perf_counter()
    trace = None
    if include_trace and abs_path.exists():
        trace = extract_features(abs_path, include_trace=True).get("trace")
    t1 = time.perf_counter()

    query_raw = item["vector_raw"]
    query_norm = np.array(item["vector_norm"], dtype=np.float64)

    results = _rank_top_k(
        query_raw=query_raw,
        query_norm=query_norm,
        records=records,
        db_norm_matrix=db_norm_matrix,
        top_k=top_k,
        exclude_audio_id=audio_id if exclude_self else None,
    )
    t2 = time.perf_counter()

    return {
        "metric": "euclidean",
        "query_info": {
            "audio_id": int(item["audio_id"]),
            "speaker_id": item["speaker_id"],
            "file_name": item["file_name"],
            "file_path": item["file_path"],
            "duration_sec": item["duration_sec"],
            "sample_rate": item["sample_rate"],
            "orig_sample_rate": item["sample_rate"],
            "orig_channels": item["channels"],
            "total_frames": item["total_frames"],
            "speech_frames_ts": item["speech_frames_ts"],
            "voiced_frames_tv": item["voiced_frames_tv"],
            "f0_median": item["f0_median"],
            "spectral_centroid_mean": item["spectral_centroid_mean"],
            "vector_raw": [round(float(x), 4) for x in query_raw],
            "vector_norm": [round(float(x), 4) for x in query_norm],
            "trace": trace,
        },
        "feature_names": config.FEATURE_NAMES,
        "feature_labels": config.FEATURE_LABELS_VI,
        "scaler_params": {
            "means": [round(float(x), 4) for x in means],
            "stds": [round(float(x), 4) for x in stds],
        },
        "results": results,
        "timing_ms": {
            "extract_ms": round((t1 - t0) * 1000.0, 2),
            "search_ms": round((t2 - t1) * 1000.0, 2),
            "total_ms": round((t2 - t0) * 1000.0, 2),
        },
        "db_total_searched": len(records),
    }
