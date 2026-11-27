"use strict";
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "text") n.textContent = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else n.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) n.append(k.nodeType ? k : document.createTextNode(String(k)));
  return n;
};

let DATA = null, FPS = 24, TOTAL = 1, pollTimer = null, chosenFile = null;

/* ---------- helpers ---------- */
const fmtT = (s) => `${s.toFixed(1)} s`;
const frameToTime = (f) => (f - 1) / FPS;
const timeToFrame = (t) => Math.max(1, Math.min(TOTAL, Math.floor(t * FPS) + 1));
const pct = (f) => `${(Math.max(0, Math.min(TOTAL, f)) / TOTAL) * 100}%`;
function showError(msg) { const e = $("#error"); e.textContent = msg; e.hidden = !msg; }

async function getJSON(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} -> HTTP ${r.status}`);
  return r.json();
}

/* ---------- choose / run ---------- */
const drop = $("#drop"), fileInput = $("#file");
function setFile(f) {
  chosenFile = f || null;
  $("#dropTitle").textContent = f ? `${f.name}  (${(f.size / 1048576).toFixed(1)} MB)` : "Drop a video here or click to browse";
  if (f) $("#path").value = "";
}
fileInput.addEventListener("change", () => setFile(fileInput.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); });
$("#path").addEventListener("input", () => { if ($("#path").value) { chosenFile = null; fileInput.value = ""; setFile(null); } });

function upload(file) {                                   // XHR for upload progress
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", "/api/upload");
    x.setRequestHeader("X-Filename", encodeURIComponent(file.name));
    x.upload.onprogress = (e) => { if (e.lengthComputable) setProgress("Uploading video", 0, e.loaded / e.total); };
    x.onload = () => {
      let j = {}; try { j = JSON.parse(x.responseText); } catch (_) {}
      x.status === 200 ? resolve(j.path) : reject(new Error(j.error || `Upload failed (HTTP ${x.status})`));
    };
    x.onerror = () => reject(new Error("Upload failed (network error)"));
    x.send(file);
  });
}

function setProgress(stage, frac, uploadFrac) {
  $("#progress").hidden = false;
  $("#progStage").textContent = stage;
  const v = uploadFrac != null ? uploadFrac : frac;
  $("#progPct").textContent = `${Math.round(v * 100)}%`;
  $("#barFill").style.width = `${Math.round(v * 100)}%`;
}

$("#runBtn").addEventListener("click", async () => {
  showError("");
  const typed = $("#path").value.trim();
  if (!chosenFile && !typed) return showError("Choose a video file or enter a file path first.");
  $("#runBtn").disabled = true;
  $("#results").hidden = true;
  try {
    let path = typed;
    if (chosenFile) { setProgress("Uploading video", 0, 0); path = await upload(chosenFile); }
    const r = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ video: path }) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    setProgress("Starting", 0);
    startPolling();
  } catch (e) { showError(e.message); $("#runBtn").disabled = false; $("#progress").hidden = true; }
});

function startPolling() { clearInterval(pollTimer); pollTimer = setInterval(poll, 700); poll(); }
async function poll() {
  try {
    const s = await getJSON("/api/status");
    if (s.state === "running") { $("#runBtn").disabled = true; setProgress(s.stage || "Working", s.progress); return; }
    clearInterval(pollTimer); $("#runBtn").disabled = false;
    if (s.state === "error") { $("#progress").hidden = true; showError(s.error || "The analysis failed. See the console running the server."); return; }
    if (s.state === "done") { setProgress("Done", 1); setTimeout(() => ($("#progress").hidden = true), 600); }
    await loadResult();
  } catch (e) { clearInterval(pollTimer); $("#runBtn").disabled = false; showError(e.message); }
}

/* ---------- results ---------- */
async function loadResult() {
  const d = await getJSON("/api/result");
  if (!d.available) { $("#results").hidden = true; return; }
  DATA = d; FPS = d.summary.fps_video || 24; TOTAL = Math.max(1, d.summary.frames);
  render();
}

function render() {
  const { summary: s, events } = DATA;
  $("#results").hidden = false;
  renderVerdict(); renderTiles(); renderVideo(); renderTimeline(); renderWorkers(); renderTracks(); renderEvents();
  $("#reportLink").href = DATA.report;
  syncUI();
}

function renderVerdict() {
  const { summary: s, events } = DATA;
  const re = events.filter((e) => e.event === "REIDENTIFIED");
  const prob = Object.entries(s.track_status).filter(([, v]) => v.status === "PROBABLE");
  const v = $("#verdict");
  if (re.length) {
    const e = re[0];
    v.className = "verdict good";
    v.innerHTML = "";
    v.append(el("b", { text: "Re-identified. " }),
      `${e.worker_id} came back after ${fmtT((e.absence_frames || 0) / FPS)} as a new track (T${e.track_id}) and kept the same ID `,
      `(face similarity ${e.similarity}). ${s.distinct_workers} worker${s.distinct_workers === 1 ? "" : "s"} found in total.`);
  } else if (prob.length) {
    v.className = "verdict warn"; v.innerHTML = "";
    v.append(el("b", { text: "Probable match, not confirmed. " }),
      `Track${prob.length > 1 ? "s" : ""} ${prob.map(([t]) => "T" + t).join(", ")} look${prob.length > 1 ? "" : "s"} like ${prob[0][1].worker_id}, `,
      "but the face evidence was not strong enough to confirm it. No new worker was created.");
  } else {
    v.className = "verdict info"; v.innerHTML = "";
    v.append(el("b", { text: "Analysis complete. " }), `${s.distinct_workers} worker${s.distinct_workers === 1 ? "" : "s"} found. No worker returned after an absence in this video.`);
  }
}

function renderTiles() {
  const s = DATA.summary, re = DATA.events.filter((e) => e.event === "REIDENTIFIED").length;
  const items = [[s.frames, "Frames"], [`${s.fps_processing} fps`, "Processing speed"], [s.distinct_workers, "Workers found"],
    [Object.keys(s.tracks).length, "Tracks"], [re, "Re-identifications"]];
  const t = $("#tiles"); t.innerHTML = "";
  items.forEach(([v, l]) => t.append(el("div", { class: "tile" }, el("div", { class: "v", text: v }), el("div", { class: "l", text: l }))));
}

function renderVideo() {
  const v = $("#video");
  const src = `${DATA.video}?v=${DATA.version}`;
  if (!v.src.endsWith(src)) v.src = src;
}

function renderTimeline() {
  const tl = $("#timeline"); tl.innerHTML = "";
  const s = DATA.summary;
  Object.entries(s.workers).forEach(([wid, w]) => {
    const row = el("div", { class: "tl-row" }, el("div", { class: "tl-label", text: wid }), el("div", { class: "tl-track" }));
    const track = row.querySelector(".tl-track");
    w.presence_runs.forEach(([a, b]) => {
      track.append(el("div", { class: "tl-run confirmed", style: `left:${pct(a - 1)};width:${((b - a + 1) / TOTAL) * 100}%`, title: `${wid}: frames ${a}-${b}` }));
    });
    w.absences.forEach(([a, b]) => track.append(el("div", { class: "tl-gap", style: `left:${pct(a - 1)};width:${((b - a + 1) / TOTAL) * 100}%`, text: "absent" })));
    tl.append(row);
  });
  // mark probable segments in amber
  Object.entries(s.track_status).forEach(([tid, st]) => {
    if (st.status !== "PROBABLE") return;
    const [a, b] = s.tracks[tid]; const w = Object.keys(s.workers).indexOf(st.worker_id);
    const tracks = tl.querySelectorAll(".tl-track"); if (w < 0 || !tracks[w]) return;
    tracks[w].querySelectorAll(".tl-run").forEach((r) => { const m = r.title.match(/frames (\d+)-(\d+)/); if (m && +m[1] >= a - 1 && +m[2] <= b + 1) { r.classList.remove("confirmed"); r.classList.add("probable"); } });
  });
  const ev = el("div", { class: "tl-row" }, el("div", { class: "tl-label", text: "Events" }), el("div", { class: "tl-track" }));
  DATA.events.forEach((e) => ev.querySelector(".tl-track").append(el("div", { class: `tl-mark ${e.event}`, style: `left:${pct(e.frame - 1)}`, title: `${e.event} (T${e.track_id}) @ frame ${e.frame}` })));
  tl.append(ev);
  tl.append(el("div", { class: "axis" }, el("span", { text: "0 s" }), el("span", { text: fmtT(frameToTime(TOTAL)) })));
  tl.append(el("div", { class: "playhead", id: "playhead" }));
  tl.onclick = (e) => {
    const r = tl.getBoundingClientRect(), left = r.left + 74, width = r.width - 74 - 12;
    const x = Math.max(0, Math.min(1, (e.clientX - left) / width));
    const v = $("#video"); v.currentTime = x * (TOTAL / FPS);
  };
}

function renderWorkers() {
  const box = $("#workers"); box.innerHTML = "";
  const ws = Object.entries(DATA.summary.workers);
  if (!ws.length) return box.append(el("div", { class: "empty", text: "No confirmed or probable workers." }));
  ws.forEach(([wid, w]) => {
    const badge = el("span", { class: "badge b-active", id: `bd-${wid}`, text: "ACTIVE" });
    const meta = el("div", { class: "worker-meta", id: `mt-${wid}` });
    const runs = w.presence_runs.map(([a, b]) => `${fmtT(frameToTime(a))}–${fmtT(frameToTime(b + 1))}`).join("  ·  ");
    box.append(el("div", { class: "worker" },
      el("div", { class: "worker-top" }, el("span", { class: "worker-id", text: wid }), badge), meta,
      el("div", { class: "worker-meta", text: `On screen: ${runs} · tracks ${w.track_ids.map((t) => "T" + t).join(", ")}` })));
  });
}

function renderTracks() {
  const t = $("#tracks"); t.innerHTML = "";
  t.append(el("thead", {}, el("tr", {}, ...["Track", "Frames", "Status", "Worker", "Similarity"].map((h) => el("th", { text: h })))));
  const body = el("tbody");
  Object.entries(DATA.summary.tracks).forEach(([tid, [a, b]]) => {
    const st = DATA.summary.track_status[tid] || {};
    body.append(el("tr", {}, el("td", { text: `T${tid}` }), el("td", { text: `${a}–${b}` }),
      el("td", {}, el("span", { class: `badge b-${st.status || "UNKNOWN"}`, text: st.status || "UNKNOWN" })),
      el("td", { text: st.worker_id || "—" }), el("td", { text: st.score != null ? Number(st.score).toFixed(2) : "—" })));
  });
  t.append(body);
}

function renderEvents() {
  const t = $("#events"); t.innerHTML = "";
  t.append(el("thead", {}, el("tr", {}, ...["Frame", "Time", "Event", "Track", "Worker", "Details"].map((h) => el("th", { text: h })))));
  const body = el("tbody");
  DATA.events.forEach((e, i) => {
    const bits = [];
    if (e.absence_frames != null) bits.push(`absent ${e.absence_frames} frames (${fmtT(e.absence_frames / FPS)})`);
    if (e.similarity != null) bits.push(`similarity ${e.similarity}`);
    const tr = el("tr", { "data-i": i, onclick: () => { const v = $("#video"); v.currentTime = frameToTime(e.frame); v.scrollIntoView({ behavior: "smooth", block: "center" }); } },
      el("td", { text: e.frame }), el("td", { text: fmtT(frameToTime(e.frame)) }),
      el("td", {}, el("span", { class: `badge b-${e.event}`, text: e.event })),
      el("td", { text: `T${e.track_id}` }), el("td", { text: e.worker_id || "—" }), el("td", { text: bits.join(" · ") || "—" }));
    body.append(tr);
  });
  t.append(body);
}

/* ---------- live sync with the video ---------- */
function syncUI() {
  if (!DATA) return;
  const v = $("#video"), f = timeToFrame(v.currentTime || 0);
  const ph = $("#playhead"), tl = $("#timeline");
  if (ph && tl) { const w = tl.clientWidth - 74 - 12; ph.style.left = `${74 + (Math.max(0, f - 1) / TOTAL) * w}px`; }
  Object.entries(DATA.summary.workers).forEach(([wid, w]) => {
    const on = w.presence_runs.some(([a, b]) => f >= a && f <= b);
    const bd = $(`#bd-${CSS.escape(wid)}`), mt = $(`#mt-${CSS.escape(wid)}`); if (!bd) return;
    bd.className = `badge ${on ? "b-active" : "b-absent"}`; bd.textContent = on ? "ACTIVE" : "ABSENT";
    const lastEnd = Math.max(0, ...w.presence_runs.filter(([a, b]) => b < f).map(([a, b]) => b));
    mt.textContent = on ? "On screen now" : lastEnd ? `Off screen for ${fmtT((f - lastEnd) / FPS)}` : "Not yet seen";
  });
  let cur = -1; DATA.events.forEach((e, i) => { if (e.frame <= f) cur = i; });
  document.querySelectorAll("#events tbody tr").forEach((tr) => tr.classList.toggle("now", +tr.dataset.i === cur));
}
const vid = $("#video");
["timeupdate", "seeked", "loadedmetadata"].forEach((ev) => vid.addEventListener(ev, syncUI));
(function loop() { if (!vid.paused && !vid.ended) syncUI(); requestAnimationFrame(loop); })();
window.addEventListener("resize", syncUI);

/* ---------- start ---------- */
(async function init() {
  try {
    const s = await getJSON("/api/status");
    if (s.state === "running") { $("#runBtn").disabled = true; startPolling(); return; }
    await loadResult();
  } catch (e) { showError("Cannot reach the local server: " + e.message); }
})();
