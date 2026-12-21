"""Quantitative evaluation & report visualization script (for Section 4b & 4c).

Evaluates:
1. Leave-One-Out (LOO) across all 1,085 files comparing:
   - Unscaled + Euclidean vs Unscaled + Cosine
   - Z-score Scaled + Euclidean vs Z-score Scaled + Cosine
2. Leave-One-Speaker-Out (LOSO) simulating unseen speakers outside the DB.
3. Query latency benchmark & speaker feature distributions.
4. Saves PNG figures and JSON summaries to report_assets/ and SQLite system_meta.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

import config
from core import database
from core.feature_extractor import extract_features
from core.search_engine import compute_similarities


def evaluate_loo_matrix(
    vectors: np.ndarray,
    speaker_ids: list[str],
    metric: str,
) -> dict[str, Any]:
    """Fast Leave-One-Out evaluation over all N records for a given matrix & metric."""
    n = len(speaker_ids)
    unique_speakers = sorted(set(speaker_ids))
    spk_to_idx = {sp: i for i, sp in enumerate(unique_speakers)}
    conf_mat = np.zeros((len(unique_speakers), len(unique_speakers)), dtype=int)

    top1_hits = 0
    top5_any_hits = 0
    precision_at_5_sum = 0.0
    mrr_sum = 0.0

    # Pre-normalize rows for fast vectorized cosine similarity
    if metric == "cosine":
        norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
        v_unit = vectors / norms
        sim_mat = v_unit @ v_unit.T
        np.fill_diagonal(sim_mat, -np.inf)
    else:
        # Pairwise squared Euclidean distance
        sq = np.sum(vectors ** 2, axis=1, keepdims=True)
        dist2 = np.maximum(0.0, sq + sq.T - 2.0 * (vectors @ vectors.T))
        sim_mat = -dist2
        np.fill_diagonal(sim_mat, -np.inf)

    for i in range(n):
        row_scores = sim_mat[i]
        # Top-5 indices descending
        top5_idx = np.argpartition(-row_scores, 5)[:5]
        top5_idx = top5_idx[np.argsort(-row_scores[top5_idx])]

        true_sp = speaker_ids[i]
        pred_speakers = [speaker_ids[int(j)] for j in top5_idx]

        # Confusion matrix on Top-1
        conf_mat[spk_to_idx[true_sp], spk_to_idx[pred_speakers[0]]] += 1

        if pred_speakers[0] == true_sp:
            top1_hits += 1

        matches = [1 if sp == true_sp else 0 for sp in pred_speakers]
        if any(matches):
            top5_any_hits += 1
            first_hit = matches.index(1) + 1
            mrr_sum += 1.0 / first_hit
        precision_at_5_sum += sum(matches) / 5.0

    return {
        "top1_accuracy": round(top1_hits / n * 100.0, 2),
        "top5_hit_rate": round(top5_any_hits / n * 100.0, 2),
        "precision_at_5": round(precision_at_5_sum / n * 100.0, 2),
        "mrr": round(mrr_sum / n, 4),
        "confusion_matrix": conf_mat.tolist(),
        "speaker_labels": unique_speakers,
    }


def evaluate_unseen_speakers(
    raw_matrix: np.ndarray,
    records: list[dict[str, Any]],
    metric: str = "cosine",
) -> list[dict[str, Any]]:
    """Leave-One-Speaker-Out: hide each speaker completely and query against remaining 14."""
    speaker_ids = np.array([r["speaker_id"] for r in records])
    f0_vals = np.array([r["f0_median"] for r in records])
    cent_vals = np.array([r["spectral_centroid_mean"] for r in records])
    unique_speakers = sorted(set(speaker_ids))

    loso_rows: list[dict[str, Any]] = []
    for sp in unique_speakers:
        sp_mask = speaker_ids == sp
        other_mask = ~sp_mask

        gallery = raw_matrix[other_mask]
        mean = gallery.mean(axis=0)
        std = gallery.std(axis=0)
        std = np.where(std < 1e-9, 1.0, std)
        q_vecs = (raw_matrix[sp_mask] - mean) / std
        db_vecs = (gallery - mean) / std
        db_sp = speaker_ids[other_mask]
        db_f0 = f0_vals[other_mask]
        db_cent = cent_vals[other_mask]

        matched_counts: dict[str, int] = {}
        f0_diffs: list[float] = []
        cent_diffs: list[float] = []
        top_sims: list[float] = []

        for idx, q_v in enumerate(q_vecs):
            sim_pct, raw_scores, _ = compute_similarities(q_v, db_vecs, metric=metric)
            top5 = np.argsort(-raw_scores)[:5]
            q_f0 = float(f0_vals[sp_mask][idx])
            q_cent = float(cent_vals[sp_mask][idx])
            for j in top5:
                m_sp = str(db_sp[j])
                matched_counts[m_sp] = matched_counts.get(m_sp, 0) + 1
                f0_diffs.append(abs(float(db_f0[j]) - q_f0))
                cent_diffs.append(abs(float(db_cent[j]) - q_cent))
                top_sims.append(float(sim_pct[j]))

        top_matched = sorted(matched_counts.items(), key=lambda kv: -kv[1])[:3]
        loso_rows.append(
            {
                "hidden_speaker": sp,
                "query_count": int(np.sum(sp_mask)),
                "avg_f0_hz": round(float(np.mean(f0_vals[sp_mask])), 2),
                "top_nearest_speakers": [
                    {"speaker_id": k, "top5_share_pct": round(v / (int(np.sum(sp_mask)) * 5) * 100.0, 1)}
                    for k, v in top_matched
                ],
                "mean_f0_gap_hz": round(float(np.mean(f0_diffs)), 2),
                "mean_centroid_gap_hz": round(float(np.mean(cent_diffs)), 2),
                "mean_top5_similarity_pct": round(float(np.mean(top_sims)), 2),
            }
        )
    return loso_rows


def generate_plots(
    out_dir: Path,
    stats: dict[str, Any],
    comparisons: list[dict[str, Any]],
    best_conf: dict[str, Any],
    records: list[dict[str, Any]],
    norm_matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> dict[str, Any]:
    """Generate publication-quality charts for Section 4b & 4c and sample trace data."""
    out_dir.mkdir(parents=True, exist_ok=True)
    best_metric = best_conf["metric"]
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

    # 1. Speaker distribution plot (F0 vs Spectral Centroid)
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=140)
    group_colors = {
        "Giọng trầm": "#1d4ed8",
        "Giọng tầm trung": "#059669",
        "Giọng cao": "#d97706",
    }
    for sp in stats["speakers"]:
        color = group_colors.get(sp["voice_group"], "#4b5563")
        ax.scatter(sp["avg_f0"], sp["avg_centroid"], s=130, color=color, alpha=0.88, edgecolors="white", linewidth=1.2)
        ax.annotate(
            sp["speaker_id"].replace("VIVOSSPK", "SPK"),
            (sp["avg_f0"], sp["avg_centroid"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8.5,
            fontweight="bold",
        )
    for grp, col in group_colors.items():
        ax.scatter([], [], s=100, color=col, label=grp)
    ax.set_title("Phân bố đặc trưng F0 trung bình & Spectral Centroid của 15 người nói", fontsize=12, fontweight="bold")
    ax.set_xlabel("Pitch F0 trung vị (Hz)", fontsize=10)
    ax.set_ylabel("Spectral Centroid trung bình (Hz)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Nhóm chất giọng")
    fig.tight_layout()
    fig.savefig(out_dir / "speaker_distribution.png")
    plt.close(fig)

    # 2. Method comparison bar chart
    fig, ax = plt.subplots(figsize=(9.5, 5), dpi=140)
    labels = [c["name"] for c in comparisons]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [c["top1_accuracy"] for c in comparisons], width=w, label="Top-1 Accuracy (%)", color="#2563eb")
    ax.bar(x, [c["precision_at_5"] for c in comparisons], width=w, label="Precision@5 (%)", color="#10b981")
    ax.bar(x + w, [c["top5_hit_rate"] for c in comparisons], width=w, label="Top-5 Hit Rate (%)", color="#f59e0b")
    for idx, c in enumerate(comparisons):
        ax.text(idx - w, c["top1_accuracy"] + 1.2, f"{c['top1_accuracy']:.1f}%", ha="center", fontsize=8)
        ax.text(idx, c["precision_at_5"] + 1.2, f"{c['precision_at_5']:.1f}%", ha="center", fontsize=8)
        ax.text(idx + w, c["top5_hit_rate"] + 1.2, f"{c['top5_hit_rate']:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Tỷ lệ chính xác (%)")
    ax.set_title("So sánh hiệu quả tìm kiếm (Leave-One-Out trên 1.085 file)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_comparison.png")
    plt.close(fig)

    # 3. Confusion matrix for best Z-score configuration
    cm = np.array(best_conf["confusion_matrix"], dtype=float)
    cm_pct = cm / np.maximum(1, cm.sum(axis=1, keepdims=True)) * 100.0
    sp_labels = [s.replace("VIVOSSPK", "SPK") for s in best_conf["speaker_labels"]]

    fig, ax = plt.subplots(figsize=(9.5, 8), dpi=140)
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(sp_labels)))
    ax.set_yticks(np.arange(len(sp_labels)))
    ax.set_xticklabels(sp_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(sp_labels, fontsize=8.5)
    for i in range(len(sp_labels)):
        for j in range(len(sp_labels)):
            val = int(cm[i, j])
            if val > 0:
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    color="white" if cm_pct[i, j] > 50 else "#111827",
                    fontsize=7.5,
                )
    ax.set_xlabel("Người nói dự đoán (Top-1)")
    ax.set_ylabel("Người nói thực tế")
    ax.set_title(f"Confusion Matrix Top-1 ({best_conf['name']} - Acc: {best_conf['top1_accuracy']}%)", fontsize=11.5, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Tỷ lệ (%)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_top1.png")
    plt.close(fig)

    # 4. Sample Query Trace Illustration (Section 4b) using Male0001.wav
    sample_rec = records[0]
    sample_path = config.PROJECT_ROOT / sample_rec["file_path"]
    feat_trace = extract_features(sample_path, include_trace=True)
    tr = feat_trace["trace"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=140)
    # Panel 1: Waveform & Speech mask
    wf = np.array(tr["waveform"])
    t_wf = np.linspace(0, feat_trace["duration_sec"], len(wf))
    axes[0, 0].plot(t_wf, wf, color="#2563eb", linewidth=0.7)
    axes[0, 0].set_title(f"Dạng sóng & Khung tiếng nói Ts={feat_trace['speech_frames_ts']}/{feat_trace['total_frames']}")
    axes[0, 0].set_xlabel("Thời gian (s)")
    axes[0, 0].set_ylabel("Biên độ")
    axes[0, 0].grid(True, alpha=0.3)

    # Panel 2: F0 series
    t_fr = np.array(tr["frame_times"])
    f0_arr = np.array([np.nan if v is None else v for v in tr["f0_series"]], dtype=float)
    axes[0, 1].plot(t_fr, f0_arr, "o-", markersize=2.2, linewidth=1.0, color="#dc2626")
    axes[0, 1].axhline(feat_trace["f0_median"], color="#111827", linestyle="--", label=f"F0 median = {feat_trace['f0_median']:.2f} Hz")
    axes[0, 1].set_title(f"Pitch F0 theo khung (Tv={feat_trace['voiced_frames_tv']} khung hữu thanh)")
    axes[0, 1].set_xlabel("Thời gian (s)")
    axes[0, 1].set_ylabel("Tần số (Hz)")
    axes[0, 1].legend(fontsize=8.5)
    axes[0, 1].grid(True, alpha=0.3)

    # Panel 3: Spectral Centroid series
    cent_arr = np.array(tr["centroid_series"], dtype=float)
    mask_arr = np.array(tr["speech_mask"], dtype=bool)
    axes[1, 0].plot(t_fr, cent_arr, color="#9ca3af", linewidth=0.8, label="Tất cả khung")
    axes[1, 0].scatter(t_fr[mask_arr], cent_arr[mask_arr], s=8, color="#059669", label="Khung tiếng nói Ts")
    axes[1, 0].axhline(feat_trace["spectral_centroid_mean"], color="#111827", linestyle="--", label=f"Centroid mean = {feat_trace['spectral_centroid_mean']:.1f} Hz")
    axes[1, 0].set_title("Spectral Centroid theo khung thời gian")
    axes[1, 0].set_xlabel("Thời gian (s)")
    axes[1, 0].set_ylabel("Tần số (Hz)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    # Panel 4: Normalized 15D vector comparison (Query vs Top-1 non-self match)
    q_norm = norm_matrix[0]
    sim_pct, raw_scores, distances = compute_similarities(q_norm, norm_matrix, metric=best_metric)
    order = np.lexsort((distances, -raw_scores))
    top5_indices = [int(i) for i in order if i != 0][:5]
    top_other_idx = top5_indices[0]
    dim_x = np.arange(15)
    axes[1, 1].plot(dim_x, q_norm, "o-", label=f"Query: {sample_rec['file_name']} ({sample_rec['speaker_id']})", color="#2563eb")
    axes[1, 1].plot(dim_x, norm_matrix[top_other_idx], "s--", label=f"Top match: {records[top_other_idx]['file_name']} ({sim_pct[top_other_idx]:.2f}%)", color="#d97706")
    axes[1, 1].set_xticks(dim_x)
    axes[1, 1].set_xticklabels([f"c{i}" for i in range(1, 14)] + ["F0", "Cent"], rotation=45, fontsize=8)
    axes[1, 1].set_title("Đối chiếu Vector 15 chiều sau chuẩn hóa Z-score")
    axes[1, 1].set_ylabel("Giá trị chuẩn hóa (Z-score)")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f"Minh họa kết quả trung gian truy vấn: {sample_rec['file_name']} ({sample_rec['speaker_id']})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "sample_query_trace_4b.png")
    plt.close(fig)

    # Save exact numeric trace JSON for Section 4b table
    sample_4b = {
        "pitch_method": config.PITCH_METHOD,
        "metric": best_metric,
        "query_file": sample_rec["file_name"],
        "query_speaker": sample_rec["speaker_id"],
        "total_frames": feat_trace["total_frames"],
        "speech_frames_ts": feat_trace["speech_frames_ts"],
        "voiced_frames_tv": feat_trace["voiced_frames_tv"],
        "f0_median": feat_trace["f0_median"],
        "spectral_centroid_mean": feat_trace["spectral_centroid_mean"],
        "vector_raw": sample_rec["vector_raw"],
        "vector_norm": [round(float(x), 4) for x in q_norm],
        "top5_excluding_self": [
            {
                "rank": r_i + 1,
                "file_name": records[idx]["file_name"],
                "speaker_id": records[idx]["speaker_id"],
                "similarity_pct": float(sim_pct[idx]),
                "euclidean_distance": round(float(distances[idx]), 6),
                "f0_median": records[idx]["f0_median"],
                "spectral_centroid_mean": records[idx]["spectral_centroid_mean"],
                "vector_raw": records[idx]["vector_raw"],
                "vector_norm": [round(float(x), 4) for x in norm_matrix[idx]],
            }
            for r_i, idx in enumerate(top5_indices)
        ],
    }
    return sample_4b


def run_evaluation() -> None:
    with database.get_connection(config.DB_PATH) as conn:
        records, raw_matrix, norm_matrix = database.fetch_all_vectors(conn)
        means, stds = database.load_scaler_params(conn)
        stats = database.get_db_stats(conn)

    speaker_ids = [r["speaker_id"] for r in records]
    print(f"Evaluating on {len(records)} files across {len(set(speaker_ids))} speakers...")

    configs = [
        ("Khong chuan hoa + Euclidean", raw_matrix, "euclidean"),
        ("Khong chuan hoa + Cosine", raw_matrix, "cosine"),
        ("Z-score + Euclidean", norm_matrix, "euclidean"),
        ("Z-score + Cosine", norm_matrix, "cosine"),
    ]

    comparisons: list[dict[str, Any]] = []
    full_details: dict[str, Any] = {}
    for name, mat, metric in configs:
        t0 = time.perf_counter()
        res = evaluate_loo_matrix(mat, speaker_ids, metric=metric)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        entry = {
            "name": name,
            "metric": metric,
            "scaled": mat is norm_matrix,
            "top1_accuracy": res["top1_accuracy"],
            "top5_hit_rate": res["top5_hit_rate"],
            "precision_at_5": res["precision_at_5"],
            "mrr": res["mrr"],
            "eval_ms": round(elapsed_ms, 2),
        }
        comparisons.append(entry)
        full_details[name] = {**entry, **res}
        print(
            f"  {name:<30} | Top-1: {res['top1_accuracy']:6.2f}% | "
            f"Top-5 Hit: {res['top5_hit_rate']:6.2f}% | P@5: {res['precision_at_5']:6.2f}% | MRR: {res['mrr']:.4f}"
        )

    # Pick best scaled configuration
    scaled_candidates = [c for c in comparisons if c["scaled"]]
    best_entry = max(scaled_candidates, key=lambda c: (c["precision_at_5"], c["top1_accuracy"]))
    best_metric = best_entry["metric"]
    best_full = full_details[best_entry["name"]]
    print(f"\nBest configuration: {best_entry['name']} (offline metric = '{best_metric}')")

    # Query latency benchmark (single query search over 1,085 vectors)
    q_sample = norm_matrix[0]
    t0 = time.perf_counter()
    for _ in range(200):
        compute_similarities(q_sample, norm_matrix, metric=best_metric)
    avg_vector_search_ms = (time.perf_counter() - t0) / 200.0 * 1000.0

    # Leave-One-Speaker-Out evaluation (unseen speaker simulation)
    loso_summary = evaluate_unseen_speakers(raw_matrix, records, metric=best_metric)

    # Generate report charts + 4b sample trace
    sample_4b = generate_plots(
        out_dir=config.REPORT_ASSETS_DIR,
        stats=stats,
        comparisons=comparisons,
        best_conf=best_full,
        records=records,
        norm_matrix=norm_matrix,
        means=means,
        stds=stds,
    )

    eval_payload = {
        "pitch_method": config.PITCH_METHOD,
        "total_files": len(records),
        "total_speakers": len(set(speaker_ids)),
        "recommended_metric": best_metric,
        "comparisons": comparisons,
        "best_confusion_matrix": {
            "labels": best_full["speaker_labels"],
            "matrix": best_full["confusion_matrix"],
        },
        "avg_vector_search_ms": round(avg_vector_search_ms, 3),
        "loso_unseen_speaker": loso_summary,
    }

    (config.REPORT_ASSETS_DIR / "evaluation_summary.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (config.REPORT_ASSETS_DIR / "sample_query_4b.json").write_text(
        json.dumps(sample_4b, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with database.get_connection(config.DB_PATH) as conn:
        database.save_meta(conn, "evaluation_summary", eval_payload)
        database.save_meta(conn, "recommended_metric", best_metric)
        conn.commit()

    print(f"Saved charts & JSON to: {config.REPORT_ASSETS_DIR}")
    print(f"Avg vector matching latency over 1,085 DB vectors: {avg_vector_search_ms:.3f} ms")


if __name__ == "__main__":
    run_evaluation()
