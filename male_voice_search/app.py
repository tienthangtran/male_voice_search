"""Flask Web Application for the Male Voice Storage & Similarity Search System."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

import config
from core import database
from core.search_engine import search_by_audio_id, search_by_file

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30 MB max upload
config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def api_health():
    with database.get_connection(config.DB_PATH) as conn:
        stats = database.get_db_stats(conn)
    return jsonify({"status": "ok", "total_files": stats["total_files"], "total_speakers": stats["total_speakers"]})


@app.route("/api/samples", methods=["GET"])
def api_samples():
    """Return a few sample audio files per speaker for quick dropdown testing in the UI."""
    with database.get_connection(config.DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT af.audio_id, af.speaker_id, af.file_name, af.duration_sec,
                   ft.f0_median, ft.spectral_centroid_mean, sp.voice_group
            FROM audio_files af
            JOIN audio_features ft ON af.audio_id = ft.audio_id
            LEFT JOIN speakers sp ON af.speaker_id = sp.speaker_id
            ORDER BY af.speaker_id ASC, af.audio_id ASC;
            """
        ).fetchall()

    by_speaker: dict[str, list[dict]] = {}
    for r in rows:
        sp = r["speaker_id"]
        lst = by_speaker.setdefault(sp, [])
        if len(lst) < 5:
            lst.append(dict(r))

    flat_samples = []
    for sp in sorted(by_speaker):
        flat_samples.extend(by_speaker[sp])
    return jsonify({"samples": flat_samples})


@app.route("/api/search", methods=["POST"])
def api_search():
    """Search Top-5 similar voices by uploaded WAV file or existing sample audio_id."""
    options = request.get_json(silent=True) if request.is_json else request.form
    if options is None or not hasattr(options, "get"):
        return jsonify({"error": "Dữ liệu truy vấn không hợp lệ."}), 400
    if options.get("metric", "euclidean") != "euclidean":
        return jsonify({"error": "Web chỉ dùng khoảng cách Euclid trên Z-score."}), 400

    # Mode 1: Quick search using an existing audio_id in DB
    if request.is_json or request.form.get("audio_id"):
        audio_id_raw = request.json.get("audio_id") if request.is_json else request.form.get("audio_id")
        exclude_self_raw = request.json.get("exclude_self", False) if request.is_json else (request.form.get("exclude_self") == "true")
        try:
            audio_id = int(audio_id_raw)
        except (TypeError, ValueError):
            return jsonify({"error": "audio_id không hợp lệ."}), 400

        try:
            payload = search_by_audio_id(
                audio_id=audio_id,
                top_k=5,
                exclude_self=bool(exclude_self_raw),
                include_trace=False,
            )
            payload["query_audio_url"] = f"/api/audio/{audio_id}"
            return jsonify(payload)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    # Mode 2: Uploaded WAV file
    if "file" not in request.files:
        return jsonify({"error": "Vui lòng chọn file âm thanh (.wav) hoặc chọn file mẫu."}), 400

    uploaded = request.files["file"]
    if not uploaded or not uploaded.filename:
        return jsonify({"error": "Tên file trống."}), 400

    safe_name = secure_filename(uploaded.filename) or "query.wav"
    temp_name = f"query_{uuid.uuid4().hex[:8]}_{safe_name}"
    temp_path = config.UPLOAD_DIR / temp_name
    uploaded.save(str(temp_path))

    exclude_self_upload = request.form.get("exclude_self") == "true"

    try:
        payload = search_by_file(
            file_path=temp_path,
            top_k=5,
            exclude_file_name=uploaded.filename if exclude_self_upload else None,
            include_trace=False,
        )
        # Keep original uploaded file name for display
        payload["query_info"]["file_name"] = uploaded.filename
        payload["query_audio_url"] = f"/api/uploads/{temp_name}"
        return jsonify(payload)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        return jsonify({"error": f"Không thể xử lý file âm thanh: {exc}"}), 400


@app.route("/api/audio/<int:audio_id>", methods=["GET"])
def api_serve_audio(audio_id: int):
    """Stream a WAV file stored in the database for browser <audio> playback."""
    with database.get_connection(config.DB_PATH) as conn:
        item = database.get_audio_by_id(conn, audio_id)
    if item is None:
        return jsonify({"error": "Không tìm thấy file âm thanh."}), 404

    abs_path = (config.PROJECT_ROOT / item["file_path"]).resolve()
    if not abs_path.exists():
        # Fallback to BASE_DIR if 1000_MALE is placed inside voice_search_app
        candidate = (config.BASE_DIR / item["file_path"]).resolve()
        if candidate.exists():
            abs_path = candidate
        else:
            return jsonify({"error": f"File không tồn tại trên đĩa: {abs_path}"}), 404

    return send_file(str(abs_path), mimetype="audio/wav")


@app.route("/api/uploads/<path:filename>", methods=["GET"])
def api_serve_upload(filename: str):
    """Serve temporary uploaded query audio back to the browser audio player."""
    safe = Path(filename).name
    target = (config.UPLOAD_DIR / safe).resolve()
    if not target.exists():
        return jsonify({"error": "File tạm không tồn tại."}), 404
    return send_file(str(target), mimetype="audio/wav")


@app.route("/api/db/stats", methods=["GET"])
def api_db_stats():
    with database.get_connection(config.DB_PATH) as conn:
        stats = database.get_db_stats(conn)
    return jsonify(stats)


@app.route("/api/db/files", methods=["GET"])
def api_db_list_files():
    speaker_id = request.args.get("speaker_id") or None
    search_q = request.args.get("search") or None
    try:
        page = max(1, int(request.args.get("page", 1)))
        limit = min(100, max(10, int(request.args.get("limit", 20))))
    except ValueError:
        page, limit = 1, 20
    offset = (page - 1) * limit

    with database.get_connection(config.DB_PATH) as conn:
        items, total = database.list_audio_files(
            conn,
            speaker_id=speaker_id,
            search=search_q,
            limit=limit,
            offset=offset,
        )
    return jsonify({"items": items, "total": total, "page": page, "limit": limit})


@app.route("/api/db/files/<int:audio_id>", methods=["DELETE"])
def api_db_delete_file(audio_id: int):
    with database.get_connection(config.DB_PATH) as conn:
        ok = database.delete_audio_by_id(conn, audio_id)
    if not ok:
        return jsonify({"error": "Không tìm thấy bản ghi"}), 404
    return jsonify({"status": "deleted", "audio_id": audio_id})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8013))
    print(f"Starting Male Voice Search Server at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
