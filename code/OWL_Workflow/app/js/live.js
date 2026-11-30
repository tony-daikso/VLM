// 即時推論（live inference）client for the OWL backend (server/owl_live). Plain ES module, no deps.
// The simulated mode does not import this; nothing here runs unless a caller uses it.
//
// Interface (for the UI):
//   await isAvailable()                         -> health JSON, or null when the page is served by plain http.server
//   await uploadCT(files, {dataset, onProgress}) -> job (job.id is the job / case id)
//   subscribe(jobId, {onUpdate, onStage, onResultsReady, onDone, onError}) -> unsubscribe()
//   await listJobs() / await getJob(id) / await deleteJob(id) / await cancelJob(id)  (stop; then deletable)
//   caseUrl(id) = "/live/<id>/"  (same contract as cases/<id>/)   viewerUrl(id) = app URL with ?data=live&case=<id>
//   reportState(job) -> {state, text}   e.g. {state:"PENDING", text:"報告生成中（排隊中，Slurm 1234）"}
//
// Job lifecycle (job.status): queued -> running -> results_ready (findings + attention viewable; report still
// queued/running on the report host) -> done | partial (report failed, e.g. 「報告伺服器未連線」) | error
// | cancelled (stopped by the user, 「已停止」; from any non-terminal state; then only deletable).
// Stages (job.stages[i], same order as the 6-step progress bar): preprocess, segmentation, features,
// classification, attention, report. Each: {name, name_zh, status, started, ended, elapsed_s, detail, error,
// mock, kind, host, remote:{scheduler, state, slurm_job_id}}. status: pending|queued|running|done|
// failed_nonfatal|error|skipped.

export const LIVE_DATASET = "live";
export const STAGES = ["preprocess", "segmentation", "features", "classification", "attention", "report"];
export const TERMINAL = new Set(["done", "partial", "error", "cancelled"]);
export const READY = new Set(["results_ready", "done", "partial"]);
export const STATUS_ZH = { queued: "排隊中", running: "推論中", results_ready: "結果已出・報告生成中", done: "完成", partial: "完成（報告未產生）", error: "失敗", cancelled: "已停止" };

const API = "/api";

export async function isAvailable(timeoutMs = 1500) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const r = await fetch(`${API}/health`, { cache: "no-store", signal: ac.signal });
    if (!r.ok) return null;
    const j = await r.json();
    return j && j.service === "owl-live" ? j : null;
  } catch (e) { return null; } finally { clearTimeout(t); }
}

async function jget(url, opt) {
  const r = await fetch(url, { cache: "no-store", ...opt });
  let j = null; try { j = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) throw new Error((j && (j.detail || j.message)) || `HTTP ${r.status}`);
  return j;
}
export const listJobs = async () => (await jget(`${API}/jobs`)).jobs;
export const getJob = (id) => jget(`${API}/jobs/${encodeURIComponent(id)}`);
export const deleteJob = (id) => jget(`${API}/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
export const cancelJob = (id) => jget(`${API}/jobs/${encodeURIComponent(id)}/cancel`, { method: "POST" });
export const caseUrl = (id) => `/live/${encodeURIComponent(id)}/`;
export const viewerUrl = (id) => `/app/index.html?data=${LIVE_DATASET}&case=${encodeURIComponent(id)}`;

// files: File | FileList | File[] — one .nii/.nii.gz, one or more .zip, or the files of a DICOM folder
// (picked with <input webkitdirectory> or dropped; webkitRelativePath is sent so sub-folders survive).
export function uploadCT(files, { dataset = "cases", studyDesc = null, onProgress = null } = {}) {
  const list = files instanceof File ? [files] : Array.from(files || []);
  if (!list.length) return Promise.reject(new Error("沒有選擇檔案"));
  const fd = new FormData();
  fd.append("dataset", dataset);
  if (studyDesc) fd.append("study_desc", studyDesc);
  for (const f of list) {
    fd.append("files", f, f.name);
    fd.append("paths", f.webkitRelativePath || f._relPath || f.name);
  }
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", `${API}/jobs`);
    x.responseType = "json";
    if (onProgress) x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total, e.loaded, e.total);
    x.onload = () => {
      const j = x.response;
      if (x.status >= 200 && x.status < 300 && j && j.id) resolve(j);
      else reject(new Error((j && (j.detail || j.message)) || `上傳失敗（HTTP ${x.status}）`));
    };
    x.onerror = () => reject(new Error("無法連線到推論伺服器"));
    x.send(fd);
  });
}

// SSE subscription. Callbacks:
//   onUpdate(job)                       every change
//   onStage(stage, index, job)          a stage changed status/detail/remote state
//   onResultsReady(job)                 once, when findings + attention are viewable (report may still run)
//   onDone(job)                         once, terminal done/partial
//   onError(Error, job|null)            terminal error, or connection lost (falls back to polling first)
//   onCancelled(job)                    once, the job was stopped (status cancelled)
export function subscribe(jobId, cb = {}) {
  let closed = false, es = null, pollT = null, readyFired = false, prev = {};
  const fire = (job) => {
    if (closed || !job) return;
    cb.onUpdate?.(job);
    job.stages.forEach((s, i) => {
      const sig = `${s.status}|${s.detail}|${s.remote?.state || ""}`;
      if (prev[s.name] !== sig) { prev[s.name] = sig; cb.onStage?.(s, i, job); }
    });
    if (!readyFired && READY.has(job.status)) { readyFired = true; cb.onResultsReady?.(job); }
    if (TERMINAL.has(job.status)) {
      stop();
      if (job.status === "cancelled") cb.onCancelled?.(job);
      else if (job.status === "error") {
        const e = job.error || {};
        cb.onError?.(Object.assign(new Error(e.message || "推論失敗"), { detail: e.detail, stage: e.stage }), job);
      } else cb.onDone?.(job);
    }
  };
  const poll = async () => {
    if (closed) return;
    try { fire(await getJob(jobId)); } catch (e) { if (!closed) { stop(); cb.onError?.(e, null); } return; }
    if (!closed) pollT = setTimeout(poll, 1500);
  };
  function stop() { closed = true; try { es?.close(); } catch (e) { /* ignore */ } clearTimeout(pollT); }
  if (typeof EventSource === "function") {
    let fails = 0;
    es = new EventSource(`${API}/jobs/${encodeURIComponent(jobId)}/events`);
    es.addEventListener("job", (ev) => { fails = 0; try { fire(JSON.parse(ev.data)); } catch (e) { console.error(e); } });
    es.addEventListener("end", () => { try { es.close(); } catch (e) { /* ignore */ } });
    es.onerror = () => { if (closed) return; if (++fails >= 3) { try { es.close(); } catch (e) { /* ignore */ } es = null; poll(); } };
  } else poll();
  return stop;
}

const SLURM_ZH = { PENDING: "排隊中", CONFIGURING: "配置中", RUNNING: "執行中", COMPLETING: "收尾中", COMPLETED: "完成", SUBMITTED: "已送出" };
export function reportState(job) {
  const s = (job?.stages || []).find((x) => x.name === "report");
  if (!s) return { state: "none", text: "" };
  if (s.status === "done") return { state: "done", text: "報告草稿完成" };
  if (s.status === "failed_nonfatal" || s.status === "error") return { state: "failed", text: s.error?.message || "報告伺服器未連線" };
  if (s.status === "skipped" || s.status === "cancelled") return { state: "skipped", text: job?.status === "cancelled" ? "已停止，報告未產生" : "報告未執行" };
  const r = s.remote || {};
  if (s.status === "running" && r.state) {
    const z = SLURM_ZH[r.state] || r.state;
    return { state: r.state, text: `報告生成中（${z}${r.slurm_job_id ? `，Slurm ${r.slurm_job_id}` : ""}）` };
  }
  return { state: s.status === "running" ? "RUNNING" : "QUEUED", text: s.status === "running" ? "報告生成中（連線中）" : "報告生成中（等待中）" };
}

// convenience: per-stage one-line status for a progress row
export function stageLine(s) {
  const t = s.elapsed_s != null ? `${Number(s.elapsed_s).toFixed(1)} s` : "";
  const mock = s.mock ? "（MOCK）" : "";
  if (s.status === "error" || s.status === "failed_nonfatal") return { cls: "err", text: s.error?.message || "失敗", t };
  if (s.status === "skipped") return { cls: "skip", text: "未執行", t: "" };
  if (s.status === "cancelled") return { cls: "skip", text: "已停止", t: s.elapsed_s != null ? `${Number(s.elapsed_s).toFixed(1)} s` : "" };
  return { cls: s.status, text: (s.detail || "") + (s.detail?.includes("MOCK") ? "" : mock), t };
}

// ---------- per-stage progress + time estimate (live mode) ----------
// job.stage_stats (from the backend): {expected_s: {stage: s}, substeps_s: {stage: {step: s}}, n, source}
// expected = median elapsed of finished real (non-mock) stages, else the defaults below.
export const DEFAULT_EXPECTED_S = { preprocess: 2, segmentation: 50, features: 300, classification: 70, attention: 60, report: 40 };
export const OVERRUN = 1.5;            // elapsed > 1.5 × expected -> 「比預期久（伺服器忙碌中）」 instead of an ETA

export function expectedS(job, name) {
  const v = Number(job?.stage_stats?.expected_s?.[name]);
  return v > 0 ? v : (DEFAULT_EXPECTED_S[name] || 60);
}

// 「X 分 Y 秒」 / 「Y 秒」 (rounded up to 5 s above a minute)
export function fmtDur(sec) {
  sec = Math.max(0, Math.round(Number(sec) || 0));
  if (sec < 60) return `${Math.max(1, sec)} 秒`;
  sec = Math.ceil(sec / 5) * 5;
  const m = Math.floor(sec / 60), s = sec % 60;
  return s ? `${m} 分 ${s} 秒` : `${m} 分`;
}

// running stage -> {fill 0..0.95, remaining s | null, over bool, elapsed, expected, label}
// fill = max(sub-step fraction, elapsed / expected), capped at 95 % until the stage is done.
// Sub-step fraction: (k-1)/n, or (when every finished sub-step has a historical median) the median-weighted share
// of the expected stage time, including the time already spent in the current sub-step.
export function stageProgress(s, job, nowS = Date.now() / 1000) {
  const expected = expectedS(job, s.name);
  const elapsed = s.started ? Math.max(0, nowS - s.started) : 0;
  const p = s.progress || null;
  let sub = 0;
  if (p && p.n > 0) {
    sub = Math.max(0, (p.k - 1) / p.n);
    const med = job?.stage_stats?.substeps_s?.[s.name] || {};
    const done = (p.steps || []).slice(0, -1);
    if (med[p.step] != null && done.every((x) => med[x.step] != null)) {
      const inStep = p.step_started ? Math.max(0, nowS - p.step_started) : 0;
      const w = (done.reduce((a, x) => a + Number(med[x.step]), 0) + Math.min(inStep, 0.95 * Number(med[p.step]))) / expected;
      if (Number.isFinite(w)) sub = Math.max(sub, Math.min(w, 1));
    }
  }
  const fill = Math.min(0.95, Math.max(sub, elapsed / expected));
  const over = elapsed > OVERRUN * expected;
  return { fill, remaining: over ? null : Math.max(0, expected * (1 - fill)), over, elapsed, expected, label: p?.label || "" };
}

// whole-job remaining seconds (running stage estimate + expected time of the stages still waiting)
export function jobRemaining(job, nowS = Date.now() / 1000) {
  let rem = 0;
  for (const s of job?.stages || []) {
    if (s.status === "running") { const e = stageProgress(s, job, nowS); rem += e.over ? 0 : e.remaining; }
    else if (s.status === "pending" || s.status === "queued") rem += expectedS(job, s.name);
  }
  return rem;
}
