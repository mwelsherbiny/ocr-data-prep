"""Zero-dependency local web UI for visually auditing staged_drive/ and combined_dataset/.

Features:
- Browse Accepted, Dropped, Combined Train, Combined Val, and Combined Test splits.
- Filter by source (drive/gnhk), domain (math/prose), status/tier, CER sort, and text search.
- Zoom/pan image viewer, in-place 90°/180° rotation, live text editing with CER recomputation,
  and one-click Accept/Drop movement between staged_drive/images/ and staged_drive/dropped/.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import threading
from urllib.parse import unquote, urlparse

from datasets import Image as HFImage, load_from_disk
from PIL import Image
import prep_drive

OUT_DIR = Path("staged_drive")
IMAGES_DIR = OUT_DIR / "images"
DROPPED_DIR = OUT_DIR / "dropped"
ACCEPTED_JSONL = OUT_DIR / "accepted.jsonl"
DROPPED_JSONL = DROPPED_DIR / "dropped.jsonl"
COMBINED_DIR = Path("combined_dataset")
PROMPTS = json.loads(Path("prompts.json").read_text(encoding="utf-8"))
LOCK = threading.Lock()
COMBINED_CACHE = None


def get_combined_ds():
    global COMBINED_CACHE
    if COMBINED_CACHE is None and COMBINED_DIR.exists():
        ds = load_from_disk(str(COMBINED_DIR))
        # Keep raw JPEG bytes undecoded for instant HTTP serving
        for split in ds:
            ds[split] = ds[split].cast_column("image", HFImage(decode=False))
        COMBINED_CACHE = ds
    return COMBINED_CACHE


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict]):
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>OCR Dataset Reviewer</title>
<style>
  :root {
    --bg: #0f1117;
    --panel: #161922;
    --panel2: #1d2130;
    --border: #2a3042;
    --text: #e6e9f2;
    --muted: #8b93a7;
    --accent: #6366f1;
    --green: #22c55e;
    --red: #ef4444;
    --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    display: flex; align-items: center; gap: 12px; padding: 10px 16px;
    background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  header h1 { font-size: 15px; margin: 0; font-weight: 600; letter-spacing: 0.2px; }
  .tabs { display: flex; gap: 6px; margin-left: 12px; }
  .tab {
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
    padding: 5px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; font-weight: 500;
  }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  .filters { display: flex; gap: 8px; margin-left: auto; align-items: center; }
  select, input[type="text"] {
    background: var(--panel2); border: 1px solid var(--border); color: var(--text);
    padding: 5px 9px; border-radius: 6px; font-size: 12px; outline: none;
  }
  input[type="text"] { width: 200px; }
  main { display: flex; flex: 1; min-height: 0; }
  aside {
    width: 320px; border-right: 1px solid var(--border); background: var(--panel);
    display: flex; flex-direction: column; flex-shrink: 0;
  }
  .list-meta {
    padding: 8px 12px; font-size: 12px; color: var(--muted); border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between;
  }
  .list { flex: 1; overflow-y: auto; }
  .item {
    padding: 9px 12px; border-bottom: 1px solid var(--border); cursor: pointer;
    display: flex; flex-direction: column; gap: 4px;
  }
  .item:hover { background: var(--panel2); }
  .item.active { background: #232946; border-left: 3px solid var(--accent); padding-left: 9px; }
  .item-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .item-name { font-size: 12px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item-sub { font-size: 11px; color: var(--muted); display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .badge {
    font-size: 10px; padding: 1px 6px; border-radius: 99px; font-weight: 600; text-transform: uppercase;
  }
  .b-acc { background: rgba(34,197,94,0.16); color: #4ade80; }
  .b-warn { background: rgba(245,158,11,0.18); color: #fbbf24; }
  .b-drop { background: rgba(239,68,68,0.18); color: #f87171; }
  .b-dom { background: rgba(99,102,241,0.18); color: #a5b4fc; }

  .workspace { flex: 1; display: flex; min-width: 0; }
  .img-pane {
    flex: 1.25; display: flex; flex-direction: column; border-right: 1px solid var(--border);
    background: #0a0c10; min-width: 0;
  }
  .img-toolbar {
    display: flex; align-items: center; gap: 8px; padding: 8px 12px;
    background: var(--panel); border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .img-wrap {
    flex: 1; overflow: auto; display: flex; align-items: flex-start; justify-content: center; padding: 14px;
  }
  .img-wrap img {
    max-width: 100%; max-height: 100%; object-fit: contain; cursor: zoom-in; border-radius: 4px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5);
  }
  .img-wrap.zoomed { align-items: flex-start; justify-content: flex-start; }
  .img-wrap.zoomed img { max-width: none; max-height: none; cursor: zoom-out; }

  .detail-pane {
    flex: 1; display: flex; flex-direction: column; background: var(--panel); min-width: 340px;
  }
  .meta-box {
    padding: 12px 14px; border-bottom: 1px solid var(--border); font-size: 12px;
    display: grid; grid-template-columns: auto 1fr; gap: 5px 10px;
  }
  .meta-k { color: var(--muted); }
  .meta-v { word-break: break-word; }
  .editor-wrap { flex: 1; display: flex; flex-direction: column; padding: 12px 14px; gap: 8px; min-height: 0; }
  .editor-wrap label { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  textarea {
    flex: 1; width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 10px; font-size: 14px; line-height: 1.55; resize: none; outline: none;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  textarea:focus { border-color: var(--accent); }
  .actions {
    display: flex; gap: 8px; padding: 10px 14px; border-top: 1px solid var(--border);
    background: var(--panel2); align-items: center; flex-wrap: wrap;
  }
  button.btn {
    border: 1px solid var(--border); background: var(--panel); color: var(--text);
    padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12px; font-weight: 600;
  }
  button.btn:hover { background: #262c3f; }
  button.btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.btn-primary:hover { background: #4f46e5; }
  button.btn-green { background: rgba(34,197,94,0.16); border-color: var(--green); color: #4ade80; }
  button.btn-red { background: rgba(239,68,68,0.16); border-color: var(--red); color: #f87171; }
  .toast {
    margin-left: auto; font-size: 12px; color: #4ade80; opacity: 0; transition: opacity 0.2s;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<header>
  <h1>OCR Dataset Reviewer</h1>
  <div class="tabs">
    <button class="tab active" data-tab="accepted" id="tab-accepted">Accepted</button>
    <button class="tab" data-tab="dropped" id="tab-dropped">Dropped</button>
    <button class="tab" data-tab="combined_train" id="tab-combined-train">Combined Train</button>
    <button class="tab" data-tab="combined_val" id="tab-combined-val">Combined Val</button>
    <button class="tab" data-tab="combined_test" id="tab-combined-test">Combined Test</button>
  </div>
  <div class="filters">
    <select id="filter-source">
      <option value="all">Source: All</option>
      <option value="student_sheets">Student Sheets</option>
      <option value="gnhk">GNHK</option>
      <option value="hme100k">HME100K</option>
      <option value="mathwriting">MathWriting</option>
    </select>
    <select id="filter-domain">
      <option value="all">Domain: All</option>
      <option value="math">Math</option>
      <option value="text">Text</option>
      <option value="prose">Prose (staged)</option>
    </select>
    <select id="filter-status">
      <option value="all">Status: All</option>
    </select>
    <select id="sort-by">
      <option value="default">Sort: Default</option>
      <option value="cer-desc">CER: High → Low</option>
      <option value="cer-asc">CER: Low → High</option>
      <option value="writer">Writer ID</option>
    </select>
    <input type="text" id="search" placeholder="Search name, writer, IDs, text..." />
  </div>
</header>

<main>
  <aside>
    <div class="list-meta">
      <span id="list-count">0 items</span>
      <span>Keys: ← / → or j / k</span>
    </div>
    <div class="list" id="list"></div>
  </aside>

  <div class="workspace">
    <div class="img-pane">
      <div class="img-toolbar">
        <button class="btn" id="btn-prev">← Prev</button>
        <button class="btn" id="btn-next">Next →</button>
        <button class="btn" id="btn-zoom">Toggle Zoom</button>
        <span style="flex:1"></span>
        <button class="btn" onclick="rotateCurrent(270)">↺ 90° CCW</button>
        <button class="btn" onclick="rotateCurrent(90)">↻ 90° CW</button>
        <button class="btn" onclick="rotateCurrent(180)">⇅ 180°</button>
      </div>
      <div class="img-wrap" id="img-wrap">
        <img id="preview-img" src="" alt="Select an image" />
      </div>
    </div>

    <div class="detail-pane">
      <div class="meta-box" id="meta-box"></div>
      <div class="editor-wrap">
        <label>
          <span>Transcribed Text (editable)</span>
          <span id="char-count">0 chars</span>
        </label>
        <textarea id="text-editor" spellcheck="false"></textarea>
      </div>
      <div class="actions">
        <button class="btn btn-primary" id="btn-save">Save Text (⌘S)</button>
        <button class="btn btn-green" id="btn-accept">Move to Accepted</button>
        <button class="btn btn-red" id="btn-drop">Move to Dropped</button>
        <span class="toast" id="toast">Saved!</span>
      </div>
    </div>
  </div>
</main>

<script>
let allRecords = [];
let filtered = [];
let currentTab = "accepted";
let currentFile = null;
let imgCacheBust = Date.now();

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 1800);
}

async function fetchRecords() {
  const res = await fetch("/api/records");
  allRecords = await res.json();
  updateCounts();
  populateStatusFilter();
  applyFilters();
}

function updateCounts() {
  const acc = allRecords.filter(r => r._bucket === "accepted").length;
  const drp = allRecords.filter(r => r._bucket === "dropped").length;
  const cTr = allRecords.filter(r => r._bucket === "combined_train").length;
  const cVa = allRecords.filter(r => r._bucket === "combined_val").length;
  const cTe = allRecords.filter(r => r._bucket === "combined_test").length;
  $("tab-accepted").textContent = `Accepted (${acc})`;
  $("tab-dropped").textContent = `Dropped (${drp})`;
  $("tab-combined-train").textContent = `Combined Train (${cTr})`;
  $("tab-combined-val").textContent = `Combined Val (${cVa})`;
  $("tab-combined-test").textContent = `Combined Test (${cTe})`;
}

function populateStatusFilter() {
  const sel = $("filter-status");
  const prev = sel.value;
  const statuses = [...new Set(allRecords.map(r => r.status))].sort();
  sel.innerHTML = `<option value="all">Status: All</option>` +
    statuses.map(s => `<option value="${s}">${s}</option>`).join("");
  if (statuses.includes(prev)) sel.value = prev;
}

function applyFilters() {
  const src = $("filter-source").value;
  const dom = $("filter-domain").value;
  const st = $("filter-status").value;
  const q = $("search").value.trim().toLowerCase();
  const sort = $("sort-by").value;

  filtered = allRecords.filter(r => {
    if (r._bucket !== currentTab) return false;
    if (src !== "all") {
      const rSrc = r.source === "drive" ? "student_sheets" : (r.source || "student_sheets");
      if (rSrc !== src) return false;
    }
    if (dom !== "all" && r.domain !== dom) return false;
    if (st !== "all" && r.status !== st) return false;
    if (q) {
      const hay = `${r.file_name} ${r.orig_file || ""} ${r.writer_id || ""} ${r.source || ""} ${(r.matched_ids || []).join(" ")} ${r.drop_reason || ""} ${r.notes || ""} ${r.prompt || ""} ${r.text || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sort === "cer-desc") filtered.sort((a, b) => (b.cer_vs_prompt ?? -1) - (a.cer_vs_prompt ?? -1));
  else if (sort === "cer-asc") filtered.sort((a, b) => (a.cer_vs_prompt ?? 99) - (b.cer_vs_prompt ?? 99));
  else if (sort === "writer") filtered.sort((a, b) => (a.writer_id || "").localeCompare(b.writer_id || ""));

  $("list-count").textContent = `${filtered.length} items`;
  renderList();

  if (filtered.length > 0) {
    const existing = filtered.find(r => r._uid === currentFile);
    selectRecord(existing ? existing._uid : filtered[0]._uid);
  } else {
    currentFile = null;
    $("preview-img").src = "";
    $("meta-box").innerHTML = "";
    $("text-editor").value = "";
  }
}

function badgeClass(status) {
  if (status === "DROPPED") return "b-drop";
  if (status === "ACCEPTED" || status === "clean") return "b-acc";
  return "b-warn";
}

function renderList() {
  const list = $("list");
  list.innerHTML = filtered.map(r => `
    <div class="item ${r._uid === currentFile ? "active" : ""}" data-uid="${r._uid}">
      <div class="item-top">
        <span class="item-name" title="${r.orig_file || r.file_name}">${r.writer_id || r.file_name}</span>
        <span class="badge ${badgeClass(r.status)}">${r.status.replace("ACCEPTED_", "")}</span>
      </div>
      <div class="item-sub">
        <span class="badge b-dom">${r.source || "drive"}:${r.domain}</span>
        ${r.cer_vs_prompt != null ? `<span>CER: ${r.cer_vs_prompt}</span>` : ""}
        ${(r.matched_ids || []).length ? `<span>${r.matched_ids.join(",")}</span>` : ""}
        ${r.drop_reason ? `<span style="color:#f87171">${r.drop_reason}</span>` : ""}
      </div>
    </div>
  `).join("");

  list.querySelectorAll(".item").forEach(el => {
    el.addEventListener("click", () => selectRecord(el.dataset.uid));
  });
}

function selectRecord(uid) {
  currentFile = uid;
  const r = allRecords.find(x => x._uid === uid);
  if (!r) return;
  const isCombined = r._bucket.startsWith("combined_");

  document.querySelectorAll(".item").forEach(el => {
    const active = el.dataset.uid === uid;
    el.classList.toggle("active", active);
    if (active) el.scrollIntoView({ block: "nearest" });
  });

  $("img-wrap").classList.remove("zoomed");
  if (isCombined) {
    const split = r._bucket === "combined_train" ? "train" : (r._bucket === "combined_val" ? "validation" : "test");
    $("preview-img").src = `/combined_img/${split}/${r._idx}`;
  } else {
    $("preview-img").src = `/img/${r._bucket}/${encodeURIComponent(r.file_name)}?t=${imgCacheBust}`;
  }

  $("meta-box").innerHTML = isCombined ? `
    <span class="meta-k">File / Split:</span><span class="meta-v">${r.file_name} &nbsp;|&nbsp; <b>${r._bucket.replace("combined_", "")}</b> (#${r._idx})</span>
    <span class="meta-k">Source / Domain:</span><span class="meta-v"><span class="badge b-dom">${r.source}</span> <span class="badge b-dom">${r.domain}</span></span>
    <span class="meta-k">Writer ID:</span><span class="meta-v"><b>${r.writer_id}</b></span>
  ` : `
    <span class="meta-k">File:</span><span class="meta-v">${r.file_name} <span style="color:var(--muted)">(${r.orig_file || ""})</span></span>
    <span class="meta-k">Status:</span><span class="meta-v"><span class="badge ${badgeClass(r.status)}">${r.status}</span> ${r.drop_reason ? `<span style="color:#f87171;margin-left:6px">${r.drop_reason}</span>` : ""}</span>
    <span class="meta-k">Domain / IDs:</span><span class="meta-v">${r.domain} &nbsp;|&nbsp; ${(r.matched_ids || []).join(", ") || "none"} &nbsp;|&nbsp; Writer: <b>${r.writer_id}</b></span>
    <span class="meta-k">Metrics:</span><span class="meta-v">CER vs prompt: <b>${r.cer_vs_prompt}</b> &nbsp;|&nbsp; Consensus CER: <b>${r.consensus_cer ?? "—"}</b></span>
    <span class="meta-k">Notes:</span><span class="meta-v" style="color:var(--muted)">${r.notes || "—"}</span>
  `;

  $("text-editor").value = r.text || "";
  $("text-editor").readOnly = isCombined;
  $("char-count").textContent = `${(r.text || "").length} chars${isCombined ? " (read-only preview)" : ""}`;
  $("btn-save").style.display = isCombined ? "none" : "inline-block";
  $("btn-accept").style.display = (!isCombined && r._bucket === "dropped") ? "inline-block" : "none";
  $("btn-drop").style.display = (!isCombined && r._bucket === "accepted") ? "inline-block" : "none";
}

function step(delta) {
  if (!filtered.length) return;
  const idx = filtered.findIndex(r => r._uid === currentFile);
  const next = Math.max(0, Math.min(filtered.length - 1, idx + delta));
  selectRecord(filtered[next]._uid);
}

async function saveCurrent(newBucket = null) {
  if (!currentFile) return;
  const r = allRecords.find(x => x._uid === currentFile);
  if (!r || r._bucket.startsWith("combined_")) return;
  const payload = {
    file_name: r.file_name,
    bucket: r._bucket,
    new_bucket: newBucket || r._bucket,
    text: $("text-editor").value,
  };
  const res = await fetch("/api/save", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (res.ok) {
    const data = await res.json();
    showToast(newBucket && newBucket !== r._bucket ? `Moved to ${newBucket} (CER ${data.cer_vs_prompt})` : `Saved (CER ${data.cer_vs_prompt})`);
    await fetchRecords();
  }
}

async function rotateCurrent(degCw) {
  if (!currentFile) return;
  const r = allRecords.find(x => x._uid === currentFile);
  if (!r || r._bucket.startsWith("combined_")) return;
  const res = await fetch("/api/rotate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ file_name: r.file_name, bucket: r._bucket, deg_cw: degCw }),
  });
  if (res.ok) {
    imgCacheBust = Date.now();
    $("preview-img").src = `/img/${r._bucket}/${encodeURIComponent(r.file_name)}?t=${imgCacheBust}`;
    showToast(`Rotated ${degCw}° CW`);
  }
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentTab = btn.dataset.tab;
    applyFilters();
  });
});

["filter-source", "filter-domain", "filter-status", "sort-by"].forEach(id => $(id).addEventListener("change", applyFilters));
$("search").addEventListener("input", applyFilters);
$("btn-prev").addEventListener("click", () => step(-1));
$("btn-next").addEventListener("click", () => step(1));
$("btn-zoom").addEventListener("click", () => $("img-wrap").classList.toggle("zoomed"));
$("preview-img").addEventListener("click", () => $("img-wrap").classList.toggle("zoomed"));
$("btn-save").addEventListener("click", () => saveCurrent());
$("btn-accept").addEventListener("click", () => saveCurrent("accepted"));
$("btn-drop").addEventListener("click", () => saveCurrent("dropped"));
$("text-editor").addEventListener("input", () => {
  $("char-count").textContent = `${$("text-editor").value.length} chars`;
});

document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    saveCurrent();
    return;
  }
  if (document.activeElement.tagName === "TEXTAREA" || document.activeElement.tagName === "INPUT") return;
  if (e.key === "ArrowRight" || e.key === "j") step(1);
  if (e.key === "ArrowLeft" || e.key === "k") step(-1);
});

fetchRecords();
</script>
</body>
</html>
"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Keep terminal clean

    def _send_json(self, data, code=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/records":
            with LOCK:
                acc = [{**r, "_bucket": "accepted", "_uid": f"accepted:{r['file_name']}"} for r in load_jsonl(ACCEPTED_JSONL)]
                drp = [{**r, "_bucket": "dropped", "_uid": f"dropped:{r['file_name']}"} for r in load_jsonl(DROPPED_JSONL)]
                combined_rows = []
                cds = get_combined_ds()
                if cds is not None:
                    for split, bucket in (("train", "combined_train"), ("validation", "combined_val"), ("test", "combined_test")):
                        if split not in cds:
                            continue
                        ds_split = cds[split]
                        cols = [c for c in ds_split.column_names if c != "image"]
                        data = ds_split.select_columns(cols).to_dict()
                        n = len(data["file_name"])
                        for i in range(n):
                            combined_rows.append({
                                "_bucket": bucket,
                                "_idx": i,
                                "_uid": f"{bucket}:{i}",
                                "file_name": data["file_name"][i],
                                "text": data["text"][i],
                                "source": data["source"][i],
                                "domain": data["domain"][i],
                                "writer_id": data["writer_id"][i],
                                "status": data["source"][i],
                            })
            self._send_json(acc + drp + combined_rows)
            return

        if parsed.path.startswith("/combined_img/"):
            parts = parsed.path.split("/")
            if len(parts) == 4:
                split, idx_str = parts[2], parts[3]
                cds = get_combined_ds()
                if cds is not None and split in cds and idx_str.isdigit():
                    idx = int(idx_str)
                    if 0 <= idx < len(cds[split]):
                        img_obj = cds[split][idx]["image"]
                        data = img_obj["bytes"]
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return

        if parsed.path.startswith("/img/"):
            parts = parsed.path.split("/", 3)
            if len(parts) == 4:
                bucket, fn = parts[2], unquote(parts[3])
                base = IMAGES_DIR if bucket == "accepted" else DROPPED_DIR
                img_path = (base / fn).resolve()
                if img_path.parent == base.resolve() and img_path.exists():
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(data)
                    return

        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path == "/api/save":
            fn = payload["file_name"]
            old_bucket = payload["bucket"]
            new_bucket = payload["new_bucket"]
            new_text = payload["text"]

            with LOCK:
                acc = load_jsonl(ACCEPTED_JSONL)
                drp = load_jsonl(DROPPED_JSONL)
                src_list = acc if old_bucket == "accepted" else drp
                rec = next((r for r in src_list if r["file_name"] == fn), None)
                if rec is None:
                    self._send_json({"error": "not found"}, 404)
                    return

                rec["text"] = new_text
                ids, cer = prep_drive.verify_against_prompts(new_text, PROMPTS, rec.get("matched_ids", []), rec["domain"])
                rec["matched_ids"] = ids
                rec["cer_vs_prompt"] = cer

                if old_bucket != new_bucket:
                    src_list.remove(rec)
                    if new_bucket == "accepted":
                        rec["status"] = "ACCEPTED_MANUAL"
                        rec["drop_reason"] = ""
                        rec["clipped"] = False
                        acc.append(rec)
                        if (DROPPED_DIR / fn).exists():
                            shutil.move(str(DROPPED_DIR / fn), str(IMAGES_DIR / fn))
                    else:
                        rec["status"] = "DROPPED"
                        rec["drop_reason"] = rec.get("drop_reason") or "manual_drop"
                        drp.append(rec)
                        if (IMAGES_DIR / fn).exists():
                            shutil.move(str(IMAGES_DIR / fn), str(DROPPED_DIR / fn))

                save_jsonl(ACCEPTED_JSONL, acc)
                save_jsonl(DROPPED_JSONL, drp)
                self._send_json({"ok": True, "cer_vs_prompt": cer, "matched_ids": ids})
            return

        if self.path == "/api/rotate":
            fn = payload["file_name"]
            bucket = payload["bucket"]
            deg_cw = int(payload["deg_cw"])
            base = IMAGES_DIR if bucket == "accepted" else DROPPED_DIR
            img_path = (base / fn).resolve()
            if img_path.parent != base.resolve() or not img_path.exists():
                self._send_json({"error": "not found"}, 404)
                return
            with LOCK:
                with Image.open(img_path) as im:
                    im.rotate(-deg_cw, expand=True).save(img_path, format="PNG", compress_level=1)
            self._send_json({"ok": True})
            return

        self.send_error(404)


def main():
    parser = argparse.ArgumentParser(description="Local web UI to review staged_drive images and labels")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ReviewHandler)
    print(f"OCR Review UI running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
