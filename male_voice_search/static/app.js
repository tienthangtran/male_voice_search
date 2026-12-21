/* Frontend controller for Male Voice Search & Database Management */

let currentMode = "upload";
let selectedFile = null;
let dbPage = 1;
const dbLimit = 15;
let dbLoadedOnce = false;

document.addEventListener("DOMContentLoaded", () => {
  initNavigation();
  initSearchControls();
  loadSampleDropdown();
  initDbTab();
});

function initNavigation() {
  const btns = document.querySelectorAll(".nav-btn");
  const panels = document.querySelectorAll(".tab-panel");
  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      btns.forEach((b) => b.classList.remove("active"));
      panels.forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const targetId = btn.dataset.tab;
      document.getElementById(targetId).classList.add("active");

      if (targetId === "tab-db" && !dbLoadedOnce) {
        dbLoadedOnce = true;
        loadDbStats();
        loadDbFiles(1);
      }
    });
  });
}

function initSearchControls() {
  const modeUploadBtn = document.getElementById("mode-upload-btn");
  const modeSampleBtn = document.getElementById("mode-sample-btn");
  const modeUploadPanel = document.getElementById("mode-upload-panel");
  const modeSamplePanel = document.getElementById("mode-sample-panel");

  modeUploadBtn.addEventListener("click", () => {
    currentMode = "upload";
    modeUploadBtn.classList.add("active");
    modeSampleBtn.classList.remove("active");
    modeUploadPanel.classList.add("active");
    modeSamplePanel.classList.remove("active");
  });

  modeSampleBtn.addEventListener("click", () => {
    currentMode = "sample";
    modeSampleBtn.classList.add("active");
    modeUploadBtn.classList.remove("active");
    modeSamplePanel.classList.add("active");
    modeUploadPanel.classList.remove("active");
  });

  const fileInput = document.getElementById("wav-file-input");
  const dropzone = document.querySelector(".dropzone");

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      setUploadedFile(e.target.files[0]);
    }
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setUploadedFile(e.dataTransfer.files[0]);
    }
  });

  document.getElementById("sample-select").addEventListener("change", updateSamplePreview);
  document.getElementById("btn-run-search").addEventListener("click", runSearch);
}

function setUploadedFile(file) {
  selectedFile = file;
  document.getElementById("upload-file-name").textContent = file.name;
  const player = document.getElementById("upload-audio-player");
  player.src = URL.createObjectURL(file);
  document.getElementById("upload-preview-box").classList.remove("hidden");
}

async function loadSampleDropdown() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const sel = document.getElementById("sample-select");
    sel.innerHTML = "";

    const grouped = {};
    (data.samples || []).forEach((s) => {
      if (!grouped[s.speaker_id]) grouped[s.speaker_id] = [];
      grouped[s.speaker_id].push(s);
    });

    Object.keys(grouped)
      .sort()
      .forEach((sp) => {
        const grp = document.createElement("optgroup");
        grp.label = `${sp} (${grouped[sp][0].voice_group || ""})`;
        grouped[sp].forEach((s) => {
          const opt = document.createElement("option");
          opt.value = s.audio_id;
          opt.dataset.fileName = s.file_name;
          opt.dataset.speakerId = s.speaker_id;
          opt.textContent = `${s.file_name} — ${s.speaker_id} (${s.duration_sec.toFixed(2)}s | F0: ${s.f0_median.toFixed(1)} Hz)`;
          grp.appendChild(opt);
        });
        sel.appendChild(grp);
      });

    updateSamplePreview();
  } catch (err) {
    console.error("Failed to load sample list:", err);
  }
}

function updateSamplePreview() {
  const sel = document.getElementById("sample-select");
  const opt = sel.options[sel.selectedIndex];
  if (!opt) return;
  document.getElementById("sample-file-name").textContent = opt.dataset.fileName || "";
  document.getElementById("sample-speaker-badge").textContent = opt.dataset.speakerId || "";
  document.getElementById("sample-audio-player").src = `/api/audio/${opt.value}`;
  document.getElementById("sample-preview-box").classList.remove("hidden");
}

async function runSearch() {
  const errBox = document.getElementById("search-error");
  const loading = document.getElementById("search-loading");
  const resultsArea = document.getElementById("search-results-area");
  errBox.classList.add("hidden");

  const excludeSelf = document.getElementById("exclude-self-chk").checked;

  let fetchOpts;
  if (currentMode === "upload") {
    if (!selectedFile) {
      errBox.textContent = "Vui lòng chọn hoặc kéo thả một file .WAV trước khi tìm kiếm.";
      errBox.classList.remove("hidden");
      return;
    }
    const fd = new FormData();
    fd.append("file", selectedFile);
    fd.append("exclude_self", excludeSelf ? "true" : "false");
    fetchOpts = { method: "POST", body: fd };
  } else {
    const audioId = document.getElementById("sample-select").value;
    if (!audioId) {
      errBox.textContent = "Chưa có file mẫu được chọn.";
      errBox.classList.remove("hidden");
      return;
    }
    fetchOpts = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ audio_id: Number(audioId), exclude_self: excludeSelf }),
    };
  }

  loading.classList.remove("hidden");
  resultsArea.classList.add("hidden");

  try {
    const res = await fetch("/api/search", fetchOpts);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || "Lỗi tìm kiếm.");
    }
    renderSearchResults(data);
    resultsArea.classList.remove("hidden");
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    loading.classList.add("hidden");
  }
}

function renderSearchResults(data) {
  const q = data.query_info;
  const t = data.timing_ms;

  document.getElementById("timing-badge").textContent =
    `Trích rút: ${t.extract_ms} ms | Tìm kiếm DB: ${t.search_ms} ms | Tổng: ${t.total_ms} ms`;

  document.getElementById("searched-count-badge").textContent =
    `Đã so khớp ${data.db_total_searched} bản ghi (${data.metric.toUpperCase()})`;

  // Query KPIs
  const kpis = [
    { label: "Tệp đầu vào", value: q.file_name },
    { label: "Thời lượng / Chuẩn", value: `${q.duration_sec.toFixed(2)}s (${q.sample_rate} Hz)` },
    { label: "Khung tiếng nói (Ts)", value: `${q.speech_frames_ts} / ${q.total_frames}` },
    { label: "Khung hữu thanh (Tv)", value: `${q.voiced_frames_tv} khung` },
    { label: "Pitch F0 trung vị", value: `${q.f0_median.toFixed(2)} Hz` },
    { label: "Spectral Centroid TB", value: `${q.spectral_centroid_mean.toFixed(1)} Hz` },
  ];
  document.getElementById("query-kpi-grid").innerHTML = kpis
    .map(
      (k) => `<div class="kpi-item"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.value}</div></div>`
    )
    .join("");

  // Top 5 cards
  const querySpeaker = q.speaker_id || null;
  const top5El = document.getElementById("top5-list");
  top5El.innerHTML = data.results
    .map((item) => {
      const sameSpk = querySpeaker && item.speaker_id === querySpeaker;
      const badgeSame = sameSpk ? `<span class="pill pill-green">Cùng người nói</span>` : "";
      const voiceBadge = item.voice_group ? `<span class="pill pill-amber">${item.voice_group}</span>` : "";
      const rankClass = item.rank === 1 ? "rank-1" : "";

      return `
        <div class="result-item ${rankClass}">
          <div class="rank-badge">#${item.rank}</div>
          <div>
            <div class="result-title-row">
              <strong>${item.file_name}</strong>
              <span class="pill pill-blue">${item.speaker_id}</span>
              ${voiceBadge}
              ${badgeSame}
            </div>
            <div class="result-meta">
              Cao độ F0: <strong>${item.f0_median.toFixed(2)} Hz</strong> |
              Trọng tâm phổ: <strong>${item.spectral_centroid_mean.toFixed(1)} Hz</strong> |
              Thời lượng: ${item.duration_sec.toFixed(2)}s |
              Khoảng cách d: ${item.euclidean_distance.toFixed(3)}
            </div>
          </div>
          <div class="sim-box">
            <div class="sim-pct">${item.similarity_pct}%</div>
            <div class="sim-sub">Độ tương đồng</div>
          </div>
          <audio controls preload="none" src="/api/audio/${item.audio_id}"></audio>
        </div>
      `;
    })
    .join("");

  // Render Intermediate 15D Comparison Table (Question 4b)
  renderIntermediateTable(data);
}

function renderIntermediateTable(data) {
  const q = data.query_info;
  const scaler = data.scaler_params;
  const labels = data.feature_labels;
  const top5 = data.results.slice(0, 5);

  const headHtml = `
    <thead>
      <tr>
        <th>Chiều</th>
        <th>Đặc trưng</th>
        <th>Vector gốc</th>
        <th> mean/std </th>
        <th>Chuẩn hóa Z-score</th>
        ${top5.map((r) => `<th>#${r.rank} ${r.file_name}<br>(Gốc | Z-score)</th>`).join("")}
      </tr>
    </thead>
  `;

  const rowsHtml = labels
    .map((lbl, i) => {
      const qRaw = q.vector_raw[i].toFixed(2);
      const qNorm = q.vector_norm[i].toFixed(3);
      const mu = scaler.means[i].toFixed(2);
      const sd = scaler.stds[i].toFixed(2);
      const topCols = top5
        .map((r) => `<td>${r.vector_raw[i].toFixed(2)} &nbsp;|&nbsp; <strong>${r.vector_norm[i].toFixed(3)}</strong></td>`)
        .join("");

      return `
        <tr>
          <td>${i + 1}</td>
          <td><strong>${lbl}</strong></td>
          <td>${qRaw}</td>
          <td>${mu} / ${sd}</td>
          <td><strong>${qNorm}</strong></td>
          ${topCols}
        </tr>
      `;
    })
    .join("");

  document.getElementById("intermediate-table").innerHTML = `${headHtml}<tbody>${rowsHtml}</tbody>`;
}

/* ==================== TAB 2: DATABASE MANAGEMENT ==================== */
function initDbTab() {
  document.getElementById("db-filter-btn").addEventListener("click", () => loadDbFiles(1));
  document.getElementById("db-prev-btn").addEventListener("click", () => {
    if (dbPage > 1) loadDbFiles(dbPage - 1);
  });
  document.getElementById("db-next-btn").addEventListener("click", () => loadDbFiles(dbPage + 1));

  document.getElementById("modal-close-btn").addEventListener("click", () => {
    document.getElementById("vector-modal").classList.add("hidden");
  });

}

async function loadDbStats() {
  const res = await fetch("/api/db/stats");
  const stats = await res.json();

  document.getElementById("db-kpi-grid").innerHTML = [
    { label: `Tổng số tệp · ${stats.backend === "mysql" ? "MySQL" : "SQLite"}`, value: stats.total_files },
    { label: "Số người nói", value: stats.total_speakers },
    { label: "Tổng dung lượng", value: `${stats.total_size_mb} MB` },
    { label: "Thời lượng TB (Min - Max)", value: `${stats.avg_duration_sec}s (${stats.min_duration_sec}–${stats.max_duration_sec}s)` },
  ]
    .map((k) => `<div class="kpi-item"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.value}</div></div>`)
    .join("");

  const filterSel = document.getElementById("db-speaker-filter");
  const curVal = filterSel.value;
  filterSel.innerHTML = `<option value="">-- Tất cả ${stats.total_speakers} người nói --</option>` +
    stats.speakers.map((s) => `<option value="${s.speaker_id}">${s.speaker_id} (${s.file_count} file)</option>`).join("");
  filterSel.value = curVal;

  const spHead = `
    <thead>
      <tr>
        <th>Speaker ID</th>
        <th>Số file</th>
        <th>F0 trung bình (Hz)</th>
        <th>Spectral Centroid TB (Hz)</th>
        <th>Phân nhóm giọng</th>
      </tr>
    </thead>
  `;
  const spRows = stats.speakers
    .map(
      (s) => `
      <tr>
        <td><strong>${s.speaker_id}</strong></td>
        <td>${s.file_count}</td>
        <td>${s.avg_f0.toFixed(2)} Hz</td>
        <td>${s.avg_centroid.toFixed(2)} Hz</td>
        <td><span class="pill pill-blue">${s.voice_group || ""}</span></td>
      </tr>
    `
    )
    .join("");
  document.getElementById("speakers-table").innerHTML = `${spHead}<tbody>${spRows}</tbody>`;
}

async function loadDbFiles(page) {
  dbPage = page;
  const sp = document.getElementById("db-speaker-filter").value;
  const q = document.getElementById("db-search-input").value.trim();
  const params = new URLSearchParams({ page, limit: dbLimit });
  if (sp) params.set("speaker_id", sp);
  if (q) params.set("search", q);

  const res = await fetch(`/api/db/files?${params.toString()}`);
  const data = await res.json();

  const totalPages = Math.max(1, Math.ceil(data.total / dbLimit));
  document.getElementById("db-page-info").textContent = `Trang ${dbPage} / ${totalPages} (Tổng ${data.total} bản ghi)`;

  const head = `
    <thead>
      <tr>
        <th>ID</th>
        <th>Tên file</th>
        <th>Người nói</th>
        <th>Thời lượng</th>
        <th>Ts / Tv</th>
        <th>F0 median</th>
        <th>Centroid mean</th>
        <th>Nghe thử</th>
        <th>Thao tác</th>
      </tr>
    </thead>
  `;

  window._dbItemsMap = {};
  const rows = data.items
    .map((it) => {
      window._dbItemsMap[it.audio_id] = it;
      return `
        <tr>
          <td>${it.audio_id}</td>
          <td><strong>${it.file_name}</strong></td>
          <td><span class="pill pill-blue">${it.speaker_id}</span></td>
          <td>${it.duration_sec.toFixed(2)}s</td>
          <td>${it.speech_frames_ts} / ${it.voiced_frames_tv}</td>
          <td>${it.f0_median.toFixed(2)} Hz</td>
          <td>${it.spectral_centroid_mean.toFixed(1)} Hz</td>
          <td><audio controls preload="none" src="/api/audio/${it.audio_id}" style="height:30px;width:190px;"></audio></td>
          <td>
            <button class="btn-secondary" type="button" onclick="showVectorModal(${it.audio_id})">15D</button>
            <button class="btn-danger" type="button" onclick="deleteDbFile(${it.audio_id}, '${it.file_name}')">Xóa</button>
          </td>
        </tr>
      `;
    })
    .join("");

  document.getElementById("db-files-table").innerHTML = `${head}<tbody>${rows}</tbody>`;
}

window.showVectorModal = function (audioId) {
  const it = window._dbItemsMap[audioId];
  if (!it) return;
  document.getElementById("modal-title").textContent = `Vector 15 chiều của ${it.file_name} (${it.speaker_id})`;
  const names = [
    ...Array.from({ length: 13 }, (_, i) => `MFCC c${i + 1}`),
    "Pitch F0 median (Hz)",
    "Spectral Centroid mean (Hz)",
  ];
  const rows = names
    .map((n, i) => `<tr><td>${i + 1}</td><td>${n}</td><td><strong>${it.vector_raw[i]}</strong></td></tr>`)
    .join("");
  document.getElementById("modal-body").innerHTML = `
    <table class="data-table">
      <thead><tr><th>Chiều</th><th>Đặc trưng</th><th>Giá trị gốc lưu trong CSDL</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
  document.getElementById("vector-modal").classList.remove("hidden");
};

window.deleteDbFile = async function (audioId, fileName) {
  if (!confirm(`Bạn có chắc muốn xóa bản ghi ${fileName} (ID=${audioId}) khỏi CSDL?`)) return;
  const res = await fetch(`/api/db/files/${audioId}`, { method: "DELETE" });
  if (res.ok) {
    loadDbStats();
    loadDbFiles(dbPage);
  }
};

