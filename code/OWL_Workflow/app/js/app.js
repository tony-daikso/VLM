// OWL 腹部 CT AI 判讀工作站 — single-page app, plain ES modules, no build step, offline.
// Data: ../<dataset>/index.json and ../<dataset>/<case_id>/{case.json, ct.nii.gz, units_label.nii.gz, labels.json, att_<key>.nii.gz}
// Live inference (optional): js/live.js talks to server/owl_live (/api, /live/<id>/); when absent the simulated mode is used.
import * as VW from "./viewer.js?v=20261129-heat3d2";
import { aiStatus, present, draftText, auditLines, measurementRows, sentenceOf, zhName, fmtAgeSex, fmtSex, STATUS_ZH, translationState, coverageReason } from "./report.js?v=20261129-cov";
import { ORGANS, ORGAN_OF, organById, enName, CONF_ZH, restyleLabels, PERF, ZH, EN, aucBand, phaseZh, ageBand, ICON, LOGO, initTheme, currentTheme, toggleTheme } from "./ui.js?v=20261129-cov";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const q = new URLSearchParams(location.search);

// ---------- storage (per-browser demo state; never required for rendering) ----------
const store = {
  get(k, d = null) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* private mode etc. */ } },
  del(k) { try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
  keys(prefix) { try { return Object.keys(localStorage).filter((k) => k.startsWith(prefix)); } catch (e) { return []; } },
};
initTheme(store);

const DATASETS = { cases: "Merlin（驗證集）", cases_cg: "CG 10k" };
const DS_SHORT = { cases: "Merlin 驗證集", cases_cg: "CG 10k", live: "即時上傳" };
function pickDataset() {
  const v = q.get("data") || store.get("owlwf:data") || "cases";
  return /^[A-Za-z0-9_-]+$/.test(v) ? v : "cases";
}

const S = {
  data: pickDataset(), index: [], entry: null, cs: null, findings: [], decisions: {}, phase: "new",
  draft: "", edited: false, signed: null, sel: null, runTok: 0, skip: false, stepDone: 0,
  viewerReady: null, importName: null, research: !!store.get("owlwf:research", false),
  organ: "", tab: "find", negOpen: false, selUnits: [], selInfo: "", hot: null, lastLoc: null, screen: "worklist",
  labMode: "outline", labLastOn: "outline", ruler: false, win: [400, 40], tiles: [],
};
const caseKey = (id) => `owlwf:v1:${S.data}:${id}`;
const caseState = (id) => store.get(caseKey(id), {}) || {};
const dataUrl = (...parts) => "../" + [S.data, ...parts].map((p) => String(p).split("/").map(encodeURIComponent).join("/")).join("/");

function toast(msg, ms = 3600) {
  const t = $("toast");
  t.innerHTML = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
function setUrl() {
  const u = new URLSearchParams();
  u.set("data", S.data);
  if (S.entry && !S.entry.pending) u.set("case", S.entry.case_id);
  history.replaceState(null, "", location.pathname + "?" + u.toString());
}
function fillIcons(root = document) {
  for (const el of root.querySelectorAll(".ic[data-ic]")) if (!el.firstChild) el.innerHTML = ICON[el.dataset.ic] || "";
}

// ================= live backend (optional) =================
let LIVE = null, LIVE_OK = false;
async function initLive() {
  try { LIVE = await import("./live.js?v=20261129-stop"); } catch (e) { LIVE = null; }
  if (LIVE && typeof LIVE.isAvailable === "function") { try { LIVE_OK = !!(await LIVE.isAvailable()); } catch (e) { LIVE_OK = false; } }
  if (LIVE_OK) DATASETS.live = "即時上傳";
  renderSys();
}
function renderSys() {
  $("sysState").classList.toggle("live", LIVE_OK);
  $("sysText").textContent = LIVE_OK ? "系統就緒" : "示範模式";
  $("sysState").title = LIVE_OK ? "即時推論伺服器已連線：上傳的 CT 會實際送去分析" : "未連線即時推論伺服器：以驗證集預先計算的 AI 結果模擬即時分析（播放）";
  $("footMode").textContent = LIVE_OK ? "即時推論" : "示範模式：以預先計算的 AI 結果模擬分析，非臨床用途";
  $("dzMode").textContent = LIVE_OK ? "即時" : "模擬";
  $("dzMode").classList.toggle("live", LIVE_OK);
  $("dzNote").textContent = LIVE_OK ? "檔案會上傳到院內推論伺服器分析；完成後自動開啟結果。"
    : "示範模式：任何檔案都會對應到下一個「待判讀」的示範病例；檔案內容不會被讀取或上傳。";
}

// ================= screens / nav =================
function showScreen(name) {
  S.screen = name;
  $("scrWorklist").hidden = name !== "worklist";
  $("scrStudy").hidden = name !== "study";
  $("scrModel").hidden = name !== "model";
  for (const b of $("nav").querySelectorAll("button")) b.classList.toggle("on", b.dataset.nav === name);
  $("nav").querySelector('[data-nav="study"]').disabled = !S.entry;
  if (name === "study") requestAnimationFrame(() => { try { VW.nv.resizeListener(); } catch (e) { /* ignore */ } });
  if (name === "model") renderModel();
}

// ================= ① worklist =================
async function loadIndex() {
  const sel = $("selData");
  for (const [k, v] of Object.entries(DATASETS)) if (![...sel.options].some((o) => o.value === k)) { const o = document.createElement("option"); o.value = k; o.textContent = v; sel.appendChild(o); }
  if (![...sel.options].some((o) => o.value === S.data)) { const o = document.createElement("option"); o.value = S.data; o.textContent = S.data; sel.appendChild(o); }
  sel.value = S.data;
  $("wlMsg").textContent = "讀取中…";
  try {
    {
      const r = await fetch(dataUrl("index.json") + "?t=" + Date.now(), { cache: "no-store" });
      if (!r.ok) throw new Error(`讀不到 ${S.data}/index.json（HTTP ${r.status}）`);
      const j = await r.json();
      S.index = (Array.isArray(j) ? j : j.cases || []).filter((e) => e && e.case_id != null).map((e) => ({ ...e, case_id: String(e.case_id) }));
      $("wlMsg").textContent = S.index.length ? `${DATASETS[S.data] || S.data}：${S.index.length} 例${j.generated ? `（清單更新於 ${j.generated}）` : ""}` : "此資料集尚無病例";
    }
  } catch (e) {
    S.index = [];
    $("wlMsg").innerHTML = `<span style="color:var(--danger)">${esc(e.message)}</span>　請用「開啟工作站.command」啟動，或確認資料已產生。`;
  }
  renderWorklist();
}

const PHASE_ZH = { new: ["待判讀", "new"], review: ["判讀中・待簽核", "review"], signed: ["已完成", "signed"] };
function titleFromNames(names) {
  const a = (names || []).filter(Boolean);
  if (!a.length) return "";
  return a.slice(0, 2).join("、") + (a.length > 2 ? ` 等 ${a.length} 項` : "");
}
const LIVE_TERMINAL = new Set(["done", "partial", "error", "cancelled"]);
// stop a live job (queued / running / report still generating; also an orphaned one whose backend died)
function stopConfirmText(status) {
  return status === "results_ready"
    ? "確定停止報告生成？已出的判讀結果會保留，但不會產生報告草稿。"
    : "確定停止這個分析？已完成的步驟不會產生報告，停止後只能刪除。";
}
async function stopLiveJob(jid, status) {
  if (!confirm(stopConfirmText(status))) return null;
  try {
    const j = await LIVE.cancelJob(jid);
    toast(`已停止「${esc(jid)}」`);
    return j;
  } catch (err) { toast(`停止失敗：${esc(err.message || err)}`, 8000); return null; }
}
function renderWorklist() {
  const tb = $("wlTable").querySelector("tbody");
  tb.innerHTML = "";
  for (const e of S.index) {
    const st = caseState(e.case_id), ph = st.phase || "new";
    const nPos = num(e.n_pred_positive) ?? num(e.n_positive), nSus = num(e.n_suspicious), nNc = num(e.n_not_covered);
    const tr = document.createElement("tr");
    if (e.missing) tr.className = "missing";
    const [pz, pc] = PHASE_ZH[ph] || PHASE_ZH.new;
    const ttl = ph !== "new" ? (titleFromNames(e.pred_positive_zh) || (nPos === 0 ? "未見高信心異常" : "")) : "";
    const res = ph === "new" ? '<span class="muted">—</span>'
      : nPos != null ? `<span class="wl-res"><span><span class="cnt-hi">${nPos}</span><small>高信心</small></span>${nSus != null ? `<span><span class="cnt-mid">${nSus}</span><small>可能</small></span>` : ""}` +
        `${nNc ? `<span class="nc-chip" title="${esc(e.not_covered_zh || "")}">${nNc} 項未涵蓋</span>` : ""}</span>` : "完成";
    const isLive = e.live_status != null;
    const liveChip = isLive ? `<span class="chip ${e.live_status === "cancelled" ? "" : e.missing ? "review" : "signed"}"${e.host_wait ? ` title="${esc(e.host_wait)}"` : ""}>${esc(e.live_status_zh || e.live_status)}${e.live_stage_zh ? `・${esc(e.live_stage_zh)}` : e.host_wait ? "・等待影像主機" : ""}</span>`
      + (e.vision_host_zh ? ` <span class="chip host-chip" title="影像推論（分割、特徵、判讀、注意力）執行的主機">${esc(e.vision_host_zh)}</span>` : "") : null;
    const mockTag = isLive && e.is_mock ? '<span class="tag-sim" title="分割、判讀、注意力圖與報告使用示範病例的預先計算結果，並非本次上傳影像的推論">模擬</span>'
      : (e.is_mock || String(e.case_id).startsWith("_") ? '<span class="tag-mock">測試資料</span>' : "");
    tr.innerHTML =
      `<td class="id"><div class="cid">${esc(e.case_id)}${mockTag}</div>${ttl ? `<div class="ctitle">${esc(ttl)}</div>` : ""}</td>` +
      `<td>${esc(fmtAgeSex(e.age, e.sex))}</td>` +
      `<td>${esc(e.study_desc || "腹部電腦斷層")}</td>` +
      `<td>${res}</td>` +
      `<td>${liveChip || (e.missing ? '<span class="chip">資料準備中</span>' : `<span class="chip ${pc}">${pz}</span>`)}</td>` +
      `<td class="wl-act"><button class="btn sm${ph === "new" ? " primary" : ""}" ${e.missing ? "disabled" : ""}>${ph === "new" ? "開始判讀" : "開啟"}</button>` +
      (isLive && LIVE && LIVE.deleteJob ? (LIVE_TERMINAL.has(e.live_status)
        ? `<button class="btn sm del" title="刪除這筆上傳的病例（含影像與結果）">刪除</button>`
        : (LIVE.cancelJob ? `<button class="btn sm stop" title="停止這個分析（含遠端伺服器上的運算）；停止後即可刪除">停止</button>` : "") +
          `<button class="btn sm del" disabled title="分析進行中，請先停止再刪除">刪除</button>`) : "") + `</td>`;
    const go = () => { if (!e.missing) openCase(e); };
    tr.querySelector("button").onclick = (ev) => { ev.stopPropagation(); go(); };
    const stop = tr.querySelector("button.stop");
    if (stop) stop.onclick = async (ev) => {
      ev.stopPropagation();
      if (stop.disabled) return;
      stop.disabled = true;
      const j = await stopLiveJob(e.case_id, e.live_status);
      if (j) await loadIndex(); else stop.disabled = false;
    };
    const del = tr.querySelector("button.del");
    if (del) del.onclick = async (ev) => {
      ev.stopPropagation();
      if (del.disabled) return;
      if (!confirm(`確定刪除上傳的病例「${e.case_id}」？影像與推論結果都會刪除，無法復原。`)) return;
      del.disabled = true;
      try {
        await LIVE.deleteJob(e.case_id);
        try { localStorage.removeItem(caseKey(e.case_id)); } catch (_) {}
        toast(`已刪除「${esc(e.case_id)}」`);
        await loadIndex();
      } catch (err) { del.disabled = false; toast(`刪除失敗：${esc(err.message || err)}`); }
    };
    tr.onclick = go;
    tb.appendChild(tr);
  }
}

function showWorklist() {
  S.runTok++;                                     // stop any running pipeline
  stopLive();
  S.entry = null;
  showScreen("worklist");
  setUrl();
  renderWorklist();
}

function handleFiles(files) {
  if (!files || !files.length) return;
  if (LIVE_OK) liveUpload(files); else simulateImport(files);
}
// simulated import: any file -> next unread demo case
function simulateImport(files) {
  const name = files && files.length ? (files.length > 1 ? `${files[0].name} 等 ${files.length} 個檔案` : files[0].name) : "CT 影像";
  const avail = S.index.filter((e) => !e.missing && (caseState(e.case_id).phase || "new") === "new");
  const pick = avail.find((e) => !e.is_mock && !String(e.case_id).startsWith("_")) || avail[0];
  if (!pick) { toast("沒有「待判讀」的示範病例了。可在工作清單按「重設示範狀態」重新開始。"); return; }
  S.importName = name;
  toast(`已接收「${esc(name)}」<span class="tag-sim">模擬</span>　→ 對應示範病例 <b>${esc(pick.case_id)}</b>`);
  openCase(pick, { imported: true });
}

// ================= ② study / AI pipeline =================
const STEPS = [
  { id: "load", name: "讀取影像", dur: 2200 },
  { id: "seg", name: "器官分割（TotalSegmentator）", dur: 3800 },
  { id: "owl", name: "器官視窗特徵（OWL）", dur: 3000 },
  { id: "cls", name: "14 項疾病判讀", dur: 2000 },
  { id: "att", name: "注意力定位", dur: 2400 },
  { id: "rep", name: "報告草稿生成", dur: 3000 },
];
const LIVE_STEP_ZH = { preprocess: "讀取與前處理", segmentation: "器官分割（TotalSegmentator）", features: "器官視窗特徵（OWL）", classification: "14 項疾病判讀", attention: "注意力定位", report: "報告草稿生成" };

async function ensureViewer() {
  if (!S.viewerReady) S.viewerReady = VW.initViewer($("gl")).then(() => {
    VW.VS.onLocation = onLocation;
    VW.VS.onDraw = onTiles;
    VW.setLayout("quad");
  });
  await S.viewerReady;
  requestAnimationFrame(() => { try { VW.nv.resizeListener(); } catch (e) { /* ignore */ } });
}

// ---------- mock (live backend stages that are not yet real inference) ----------
const MOCK_ZH = { segmentation: "分割", features: "器官特徵", classification: "判讀", attention: "注意力圖", report: "報告" };
function liveStages() { const st = S.cs?.live?.stages; return Array.isArray(st) ? st : null; }
function stageMock(name) {
  const st = liveStages();
  const s = st && st.find((x) => x.name === name);
  if (s) return s.mock === true;
  return S.cs?.mock === true;                  // no per-stage info: whole case flag
}
const isMockCase = () => S.cs?.mock === true || (liveStages() || []).some((s) => s.mock === true);
const MOCK_TAG = '<span class="tag-sim mock-tag" title="模擬結果：使用示範病例的預先計算結果，並非本次上傳影像的推論">模擬</span>';
function renderMock() {
  const on = isMockCase();
  const st = liveStages();
  let parts = st ? ["segmentation", "classification", "attention", "report"].filter((n) => stageMock(n)).map((n) => MOCK_ZH[n]) : ["分割", "判讀", "注意力圖", "報告"];
  if (!parts.length && st) parts = st.filter((x) => x.mock).map((x) => MOCK_ZH[x.name] || x.name_zh || x.name);
  const src = S.cs?.mock_source || S.cs?.live?.mock_source || "（未知）";
  const joined = parts.length > 1 ? `${parts.slice(0, -1).join("、")}與${parts[parts.length - 1]}` : parts.join("");
  const txt = `模擬結果：${joined}目前使用示範病例 ${src} 的預先計算結果，並非本次上傳影像的推論（模型串接中）`;
  for (const id of ["mockBanner", "mockNote"]) { const el = $(id); el.hidden = !on; el.querySelector(".mtxt").textContent = txt; }
  $("caseMock").hidden = !on;
  $("draftMock").hidden = !(on && stageMock("report"));
  $("footMode").textContent = on ? "模擬結果：AI 判讀非本影像推論（模型串接中）" : (LIVE_OK ? "即時推論" : "示範模式：以預先計算的 AI 結果模擬分析，非臨床用途");
}
// progress-card row for a live stage: real stages keep their real timing; mock stages are tagged 模擬 without timing
function decorateStage(li, s) {
  if (!li || !s) return;
  const clean = String(s.detail || "").replace(/（?\(?MOCK[^）)]*[）)]?/g, "").trim();
  if (s.detail != null) li.querySelector(".det").textContent = clean;
  li.querySelector(".t").innerHTML = s.mock ? MOCK_TAG : (s.elapsed_s != null ? `${Number(s.elapsed_s).toFixed(1)} s` : "");
  li.classList.toggle("mock", !!s.mock);
}

function renderCaseHeader() {
  const e = S.entry || {}, cs = S.cs || {};
  const pos = S.findings.filter((f) => aiStatus(f) === "positive").map(zhName);
  let title;
  if (e.pending) title = "上傳中…";
  else if (S.stepDone < 4) title = "AI 分析中…";
  else title = titleFromNames(pos) || (S.findings.some((f) => aiStatus(f) === "suspicious") ? "未見高信心異常（有「可能」項目）" : "未見明顯異常");
  $("caseTitle").textContent = title;
  const sex = fmtSex(e.sex ?? cs.sex), ab = ageBand(e.age ?? cs.age);
  $("caseSub").textContent = [e.case_id, DS_SHORT[S.data] || DATASETS[S.data] || S.data, sex, ab].filter(Boolean).join(" · ");
  const ph = phaseZh(e.study_desc || cs.study_desc);
  $("phaseChip").textContent = ph; $("phaseChip").hidden = !ph;
  const rows = [
    ["病例編號", e.case_id], ["資料集", DATASETS[S.data] || S.data], ["年齡／性別", fmtAgeSex(e.age ?? cs.age, e.sex ?? cs.sex)],
    ["檢查", e.study_desc || cs.study_desc], ["掃描儀", cs.scanner], ["檢查日期", cs.exam_date],
    ["影像網格", S.volInfo ? `${S.volInfo.dims.join("×")} 體素，${S.volInfo.pix.map((v) => (+v).toFixed(1)).join("×")} mm` : ""],
    ["資料分割", typeof cs.split === "string" ? cs.split : ""],
  ].filter(([, v]) => v);
  $("caseInfo").innerHTML = `<dl>${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("")}</dl>`;
}

async function openCase(entry, { imported = false, fast = null } = {}) {
  const tok = ++S.runTok;
  S.entry = entry; S.cs = null; S.findings = []; S.sel = null; S.stepDone = 0; S.selUnits = []; S.hot = null;
  S.organ = ""; S.negOpen = false; S.volInfo = null;
  if (!imported) S.importName = null;
  const st = caseState(entry.case_id);
  S.phase = st.phase || "new"; S.decisions = st.decisions || {}; S.draft = st.draft || ""; S.edited = !!st.edited; S.signed = st.signed || null;
  showScreen("study");
  setUrl();
  resetStudyUi();
  renderCaseHeader();
  await ensureViewer();
  if (tok !== S.runTok) return;
  try {
    const r = await fetch(dataUrl(entry.case_id, "case.json") + "?t=" + Date.now(), { cache: "no-store" });
    if (!r.ok) throw new Error(`讀不到 case.json（HTTP ${r.status}）`);
    S.cs = await r.json();
  } catch (e) {
    vMsg(`<span style="color:var(--danger)">載入失敗：${esc(e.message)}</span>`);
    return;
  }
  if (tok !== S.runTok) return;
  S.findings = sortFindings(Array.isArray(S.cs.findings) ? S.cs.findings.filter((f) => f && f.key) : []);
  renderMock();
  renderGt();
  renderOrganSelect();
  renderCaseHeader();
  const isFast = fast ?? (S.phase !== "new" || q.get("skip") === "1");
  await runPipeline(tok, isFast);
  if (tok === S.runTok && S.data === "live" && translationState(S.cs?.report) === "pending") watchTranslation(entry.case_id, tok);
}

function resetStudyUi(steps = STEPS.map((s) => s.name)) {
  $("fList").innerHTML = '<div class="placeholder">等待 AI 判讀…</div>';
  $("fCount").innerHTML = ""; $("fOrgan").textContent = "";
  $("measTable").querySelector("tbody").innerHTML = '<tr><td class="muted">等待 AI 量測…</td></tr>';
  $("attNote").hidden = true; $("locHint").hidden = true;
  $("draft").value = ""; $("draft").readOnly = true;
  $("regenNote").hidden = true; $("saveState").textContent = "";
  $("btnSign").disabled = true;
  $("rDraftWrap").hidden = false; $("rFinal").hidden = true;
  $("rState").textContent = ""; $("rState").className = "tab-badge";
  $("pipeline").classList.remove("compact", "finished", "stopped");
  $("btnSkip").hidden = false; $("btnReplay").hidden = true; $("plMini").hidden = true;
  showStopBtn(null);
  $("plTitle").textContent = "AI 分析中"; $("plTime").textContent = "";
  $("plSteps").classList.remove("live");
  $("plSteps").innerHTML = steps.map((s, i) =>
    `<li data-i="${i}"><span class="ic"></span><span class="nm">${esc(s)}</span><span class="t"></span><span class="bar"><i></i></span><span class="det"></span></li>`).join("");
  $("selOrgan").value = "";
  $("caseInfo").hidden = true;
  for (const id of ["mockBanner", "mockNote", "caseMock", "draftMock"]) $(id).hidden = true;
  showTab(S.tab === "meas" ? "find" : S.tab);
  vMsg("");
  applyResearch();
}

function vMsg(html) { $("vMsg").innerHTML = html; $("vMsg").hidden = !html; }
const stepLi = (i) => $("plSteps").children[i];
function stepDetail(i, txt) { const li = stepLi(i); if (li) li.querySelector(".det").textContent = txt || ""; }

async function runPipeline(tok, fast) {
  S.skip = fast;
  const t0 = performance.now();
  const alive = () => tok === S.runTok;
  for (let i = 0; i < STEPS.length; i++) {
    const s = STEPS[i], li = stepLi(i);
    li.className = "run";
    const ts = performance.now();
    let work = null;
    try { work = stepWork(s.id, i); } catch (e) { console.error(e); }
    const anim = animateBar(li, s.dur, alive);
    try { await Promise.all([work, anim]); } catch (e) { console.error(e); stepDetail(i, "錯誤：" + (e.message || e)); }
    if (!alive()) return;
    li.className = "done";
    li.querySelector(".t").textContent = `${((performance.now() - ts) / 1000).toFixed(1)} s`;
    if (liveStages()) decorateStage(li, liveStages()[i]);
    S.stepDone = i + 1;
    try { await stepAfter(s.id, i, tok); } catch (e) { console.error(e); }
    if (!alive()) return;
  }
  const total = (performance.now() - t0) / 1000;
  $("plTitle").textContent = "AI 分析完成";
  $("pipeline").classList.add("finished");
  const vh = S.cs?.live?.vision_host_zh;
  const how = S.entry?.live || S.data === "live" ? `即時推論${vh ? `・影像主機 ${vh}` : ""}` : "模擬播放";
  $("plTime").textContent = `耗時 ${total.toFixed(1)} 秒（${how}）`;
  $("plMiniText").textContent = `AI 分析完成 · ${total.toFixed(1)} 秒（${how}）`;
  const lst = liveStages();
  if (lst && isMockCase()) {
    const real = lst.filter((x) => !x.mock && x.elapsed_s != null);
    const rt = real.reduce((a, x) => a + Number(x.elapsed_s), 0);
    const t = `${real.length ? `實際執行：${real.map((x) => x.name_zh || x.name).join("、")} ${rt.toFixed(1)} 秒` : "沒有實際執行的步驟"}・其餘為模擬`;
    $("plTime").textContent = t; $("plMiniText").textContent = `AI 分析完成（部分模擬）・${t}`;
  }
  $("btnSkip").hidden = true; $("btnReplay").hidden = false; $("plMini").hidden = false;
  setTimeout(() => { if (alive()) $("pipeline").classList.add("compact"); }, fast ? 0 : 1500);
  if (S.phase === "new") { S.phase = "review"; save(); }
  renderReportState();
  renderCaseHeader();
  if (q.get("finding") && S.findings.some((f) => f.key === q.get("finding"))) selectFinding(q.get("finding"));
}

function animateBar(li, dur, alive) {
  const bar = li.querySelector(".bar i"), t0 = performance.now();
  return new Promise((res) => {
    const tick = () => {
      if (!alive()) return res();
      const k = S.skip ? 1 : Math.min(1, (performance.now() - t0) / dur);
      bar.style.width = (k * 100).toFixed(1) + "%";
      if (k >= 1) res(); else requestAnimationFrame(tick);
    };
    tick();
  });
}

async function headOk(url) {
  try { const r = await fetch(url, { method: "HEAD", cache: "no-store" }); return r.ok; } catch (e) { return false; }
}

async function stepWork(id, i) {
  const id0 = S.entry.case_id;
  if (id === "load") {
    stepDetail(i, S.importName ? `接收「${S.importName}」${LIVE_OK ? "" : `（模擬：載入示範病例 ${id0}）`}` : "解壓縮影像、重新取樣至 3 mm 網格");
    vMsg("影像載入中…");
    const labUrl = dataUrl(id0, "units_label.nii.gz");
    const hasLab = await headOk(labUrl);
    S.hasLab = hasLab;
    if (hasLab) {                                  // labels.json, fallback labels.txt
      let labels = null;
      try { const r = await fetch(dataUrl(id0, "labels.json"), { cache: "no-store" }); if (r.ok) labels = await r.json(); } catch (e) { /* optional */ }
      if (!Array.isArray(labels)) {
        try { const r = await fetch(dataUrl(id0, "labels.txt"), { cache: "no-store" }); if (r.ok) labels = VW.parseLabelsTxt(await r.text()); } catch (e) { /* optional */ }
      }
      VW.setLabels(restyleLabels(labels || []));
    } else VW.setLabels([]);
    const info = await VW.loadCase(dataUrl(id0, "ct.nii.gz"), hasLab ? labUrl : null);
    vMsg("");
    S.volInfo = info;
    VW.setWindow(S.win[0], S.win[1]);
    stepDetail(i, `${info.dims.join("×")} 體素，${info.pix.map((v) => (+v).toFixed(1)).join("×")} mm`);
  } else if (id === "seg") {
    stepDetail(i, "腹部器官與骨骼分割中…");
  } else if (id === "owl") {
    const n = S.volInfo?.nUnits || 0;
    stepDetail(i, n ? `${n} 個器官單元 × 器官專屬 CT 視窗，萃取特徵` : "器官專屬 CT 視窗，萃取特徵");
  } else if (id === "cls") {
    stepDetail(i, "以器官特徵判讀 14 項腹部疾病…");
  } else if (id === "att") {
    const n = S.findings.filter((f) => f.attention?.file).length;
    stepDetail(i, n ? `計算各項判讀的注意力圖（${n} 項）` : "計算各項判讀的相關器官…");
  } else if (id === "rep") {
    stepDetail(i, "依判讀結果撰寫報告草稿…");
  }
}

async function stepAfter(id, i, tok) {
  if (id === "seg") {
    const n = S.volInfo?.nUnits || 0;
    stepDetail(i, S.hasLab ? `完成：${n} 個器官／結構單元` : "此病例無分割結果檔（略過疊圖）");
    VW.VS.labelMode = S.labMode;
    if (S.hasLab) { VW.setLabelMode(S.labMode); VW.fadeInLabels(S.skip ? 0 : 900); }
    updateMeshes();
  } else if (id === "cls") {
    const c = counts();
    stepDetail(i, `高信心 ${c.positive}・可能 ${c.suspicious}・未見異常 ${c.negative}${c.pending ? `・模型待上線 ${c.pending}` : ""}${c.not_covered ? `・未涵蓋（掃描範圍外）${c.not_covered}` : ""}`);
    renderFindings(!S.skip);
    renderMeasurements();
    renderCaseHeader();
  } else if (id === "att") {
    renderFindings(false);
    updateMeshes();
    const first = S.findings.find((f) => aiStatus(f) === "positive") || null;
    if (first && !q.get("finding")) await selectFinding(first.key, { hint: false });
  } else if (id === "rep") {
    stepDetail(i, "完成");
    if (!S.draft) {
      S.draft = draftText(S.cs, S.entry, S.findings, S.decisions);
      S.edited = false;
      await typewrite(S.draft, tok);
      save();
    } else $("draft").value = S.draft;
    if (tok !== S.runTok) return;
    $("draft").readOnly = false;
    $("btnSign").disabled = false;
    updateRegenNote();
  }
}

async function typewrite(text, tok) {
  const ta = $("draft");
  ta.classList.add("typing");
  if (S.skip) { ta.value = text; ta.classList.remove("typing"); return; }
  const step = Math.max(3, Math.ceil(text.length / 90));
  for (let k = 0; k <= text.length; k += step) {
    if (tok !== S.runTok) return;
    if (S.skip) break;
    ta.value = text.slice(0, k);
    ta.scrollTop = ta.scrollHeight;
    await sleep(16);
  }
  ta.value = text;
  ta.classList.remove("typing");
}

// ---------- live upload ----------
let liveUnsub = null, liveTick = null;
function stopLive() { try { liveUnsub?.(); } catch (e) { /* ignore */ } liveUnsub = null; clearInterval(liveTick); liveTick = null; showStopBtn(null); }
// 「停止分析」 in the pipeline card while a live job is not finished (jid = null hides it)
let stopJob = null;
function showStopBtn(jid, status = null) {
  stopJob = jid ? { jid, status } : null;
  const b = $("btnStopLive"); if (!b) return;
  b.hidden = !jid || !LIVE?.cancelJob; b.disabled = false;
  b.textContent = status === "results_ready" ? "停止報告生成" : "停止分析";
}
function liveStoppedUi(job) {
  showStopBtn(null);
  clearInterval(liveTick); liveTick = null;
  if (job) renderLiveProgress(job);
  $("pipeline").classList.add("stopped");
  $("plTitle").textContent = "已停止分析"; $("plTime").textContent = "可回到工作清單刪除這筆紀錄";
  $("caseTitle").textContent = "已停止分析";
}

// live mode only: per-stage bar + 「約剩 X 分 Y 秒」 + sub-step label; waiting stages show their expected duration
function renderLiveProgress(job) {
  if (!job || !LIVE?.stageProgress) return;
  const now = Date.now() / 1000;
  job.stages.forEach((s, i) => {
    const li = stepLi(i); if (!li) return;
    const ln = LIVE.stageLine(s);
    const run = s.status === "running" || (s.status === "queued" && job.status === "results_ready");
    li.className = s.status === "done" ? "done" : run ? "run" : ln.cls === "err" ? "err" : "";
    const det = li.querySelector(".det"), t = li.querySelector(".t"), bar = li.querySelector(".bar");
    bar.hidden = true;
    det.classList.remove("eta-over");
    if (s.name === "report" && (run || s.status === "queued")) {           // async on the report host (Slurm queue)
      det.textContent = LIVE.reportState(job).text || "報告生成中";
      t.textContent = "";
    } else if (s.status === "running") {
      const e = LIVE.stageProgress(s, job, now);
      bar.hidden = false;
      bar.querySelector("i").style.width = (e.fill * 100).toFixed(1) + "%";
      const clean = String(s.detail || "").replace(/（?\(?MOCK[^）)]*[）)]?/g, "").trim();
      det.textContent = e.label || clean;
      if (e.over) { t.textContent = "比預期久（伺服器忙碌中）"; det.classList.add("eta-over"); }
      else t.textContent = e.remaining < 3 ? "即將完成" : `約剩 ${LIVE.fmtDur(e.remaining)}`;
      if (s.mock) t.insertAdjacentHTML("beforeend", " " + MOCK_TAG);
    } else if (s.status === "pending" || s.status === "queued") {
      const exp = LIVE.fmtDur(LIVE.expectedS(job, s.name));
      det.textContent = s.name === "report" ? `預計約 ${exp}（結果出來後於報告伺服器生成）` : `預計約 ${exp}`;
      if (job.host_wait && s.name === "segmentation") { det.textContent = job.host_wait.message; li.className = "run"; }
      t.textContent = "";
    } else {
      det.textContent = ln.text || "";
      t.textContent = ln.t || "";
      if (s.mock) decorateStage(li, s);
    }
  });
  if (job.status === "queued") {
    $("plTitle").textContent = job.queue_position ? `排隊中（前面還有 ${job.queue_position} 件）` : "排隊中";
  } else if (job.status === "running") {
    $("plTitle").textContent = job.host_wait ? "等待影像推論主機"
      : `AI 分析中（即時推論${job.vision_host_zh ? `・影像主機 ${job.vision_host_zh}` : ""}）`;
  }
  if (job.status === "cancelled") $("plTitle").textContent = "已停止分析";
  if (stopJob && stopJob.jid === job.id && stopJob.status !== job.status && !LIVE.TERMINAL.has(job.status)) showStopBtn(job.id, job.status);
  if (!LIVE.TERMINAL.has(job.status)) {
    const rem = LIVE.jobRemaining(job, now);
    const over = job.stages.some((s) => s.status === "running" && LIVE.stageProgress(s, job, now).over);
    const withRep = job.stages.some((s) => s.name === "report" && (s.status === "pending" || s.status === "queued"));
    $("plTime").textContent = over ? `其餘步驟約 ${LIVE.fmtDur(rem)}` : `整體約剩 ${LIVE.fmtDur(rem)}${withRep ? "（含報告）" : ""}`;
  }
}
async function liveUpload(files) {
  const list = Array.from(files || []);
  const name = list.length > 1 ? `${list[0].name} 等 ${list.length} 個檔案` : (list[0]?.name || "CT 影像");
  const model = S.data === "cases" || S.data === "cases_cg" ? S.data : (store.get("owlwf:liveModel", "cases") || "cases");
  store.set("owlwf:liveModel", model);
  stopLive();
  const tok = ++S.runTok;
  S.data = "live"; store.set("owlwf:data", S.data);
  S.entry = { case_id: "", study_desc: name, pending: true }; S.cs = null; S.findings = []; S.stepDone = 0; S.sel = null; S.selUnits = [];
  S.phase = "new"; S.decisions = {}; S.draft = ""; S.edited = false; S.signed = null; S.importName = name;
  showScreen("study");
  resetStudyUi(STEPS.map((s, i) => LIVE_STEP_ZH[(LIVE.STAGES || [])[i]] || s.name));
  for (const li of $("plSteps").children) li.querySelector(".bar").hidden = true;
  $("plSteps").classList.add("live");
  renderCaseHeader();
  $("btnSkip").hidden = true;
  $("plTitle").textContent = "上傳中";
  const li0 = stepLi(0); li0.className = "run";
  let job;
  try {
    job = await LIVE.uploadCT(list, { dataset: model, onProgress: (k) => { if (tok === S.runTok) stepDetail(0, `上傳「${name}」${Math.round(k * 100)}%`); } });
  } catch (e) {
    if (tok !== S.runTok) return;
    li0.className = "err"; stepDetail(0, e.message || String(e));
    $("plTitle").textContent = "上傳失敗";
    return;
  }
  if (tok !== S.runTok) return;
  const jid = String(job.id);
  S.entry = { case_id: jid, study_desc: name, live: true };
  setUrl(); renderCaseHeader();
  $("plTitle").textContent = "AI 分析中（即時推論）";
  showStopBtn(jid, job.status);
  ensureViewer();
  let lastJob = null;
  clearInterval(liveTick);
  liveTick = setInterval(() => { if (tok !== S.runTok) { clearInterval(liveTick); return; } renderLiveProgress(lastJob); }, 1000);
  liveUnsub = LIVE.subscribe(jid, {
    onUpdate: (j) => {
      if (tok !== S.runTok) return;
      lastJob = j;
      renderLiveProgress(j);
    },
    onResultsReady: (j) => {
      if (tok !== S.runTok) return;
      stopLive();
      openCase({ case_id: jid, study_desc: j.study_desc || name, live: true }, { imported: true, fast: true }).then(() => watchLiveReport(jid));
    },
    onDone: () => { if (tok === S.runTok) openCase({ case_id: jid, study_desc: name, live: true }, { imported: true, fast: true }); },
    onCancelled: (j) => { if (tok === S.runTok) liveStoppedUi(j); },
    onError: (e) => {
      if (tok !== S.runTok) return;
      clearInterval(liveTick); liveTick = null; showStopBtn(null);
      $("plTitle").textContent = "分析失敗"; $("plTime").textContent = "";
      toast(`即時推論失敗：${esc(e.message || e)}`, 8000);
    },
  });
}
// after results_ready the report may still be generating on the report host: refresh the draft when it lands
function watchLiveReport(jid) {
  if (!LIVE || S.entry?.case_id !== jid) return;
  const tok = S.runTok;
  const rs = (job) => { try { return LIVE.reportState(job); } catch (e) { return { state: "none", text: "" }; } };
  liveUnsub = LIVE.subscribe(jid, {
    onUpdate: (job) => {
      if (tok !== S.runTok) return;
      if (!LIVE.TERMINAL.has(job.status)) showStopBtn(jid, job.status);
      const r = rs(job);
      if (r.text && r.state !== "done") { $("saveState").textContent = r.text; stepDetail(5, r.text); }
    },
    onDone: async () => {
      if (tok !== S.runTok) return;
      try {
        const r = await fetch(dataUrl(jid, "case.json") + "?t=" + Date.now(), { cache: "no-store" });
        if (r.ok) { applyLiveReport(await r.json()); renderGt(); }
      } catch (e) { /* keep current */ }
      $("saveState").textContent = "";
      if (!S.edited && S.phase !== "signed") { S.draft = draftText(S.cs, S.entry, S.findings, S.decisions); $("draft").value = S.draft; save(); flashDraft(); toast("報告草稿已更新（即時推論完成）"); }
      if (translationState(S.cs?.report) === "pending") watchTranslation(jid, tok);
    },
    onCancelled: () => {
      if (tok !== S.runTok) return;
      showStopBtn(null);
      $("saveState").textContent = ""; stepDetail(5, "已停止，報告未產生");
    },
    onError: () => { if (tok === S.runTok) showStopBtn(null); /* findings already shown; report failed */ },
  });
}

// live report: copy report + per-finding sentences of a fresh case.json into the open case
function applyLiveReport(cs) {
  S.cs.report = cs.report;
  const by = Object.fromEntries((cs.findings || []).filter((f) => f && f.key).map((f) => [f.key, f]));
  for (const f of S.findings) {
    const g = by[f.key]; if (!g) continue;
    for (const k of ["sentence", "sentence_zh", "sentences_all", "sentences_all_zh"]) { if (k in g) f[k] = g[k]; else delete f[k]; }
  }
}
// English report shown first; the Chinese translation lands later in case.json (report.translation.status)
function watchTranslation(jid, tok) {
  const t0 = Date.now();
  $("saveState").textContent = "中文翻譯中…";
  const tick = async () => {
    if (tok !== S.runTok || S.entry?.case_id !== jid) return;
    let cs = null;
    try { const r = await fetch(dataUrl(jid, "case.json") + "?t=" + Date.now(), { cache: "no-store" }); if (r.ok) cs = await r.json(); } catch (e) { /* retry */ }
    const st = translationState(cs?.report);
    if (st === "pending" || !cs) { if (Date.now() - t0 < 45 * 60e3) setTimeout(tick, 5000); else $("saveState").textContent = ""; return; }
    applyLiveReport(cs);
    $("saveState").textContent = "";
    if (st === "done") {
      if (!S.edited && S.phase !== "signed") { S.draft = draftText(S.cs, S.entry, S.findings, S.decisions); $("draft").value = S.draft; save(); flashDraft(); }
      renderFindings();
      toast(S.edited ? "中文翻譯完成（草稿已手動編輯，未自動替換）" : "中文翻譯完成，報告草稿已更新");
    } else toast(cs.report?.translation?.error || "中文翻譯失敗，顯示英文原文", 6000);
  };
  setTimeout(tick, 5000);
}

// ================= ③ findings =================
const ORDER = { positive: 0, suspicious: 1, negative: 2, pending: 3, not_covered: 4 };
const UNSCORED = new Set(["pending", "not_covered"]);              // no model call: not selectable, not decidable
function sortFindings(fs) {
  return [...fs].sort((a, b) => (ORDER[aiStatus(a)] - ORDER[aiStatus(b)]) || ((num(b.prob) ?? -1) - (num(a.prob) ?? -1)));
}
const inOrgan = (f) => !S.organ || ORGAN_OF[f.key]?.id === S.organ;
function counts(onlyOrgan = false) {
  const c = { positive: 0, suspicious: 0, negative: 0, pending: 0, not_covered: 0 };
  for (const f of S.findings) if (!onlyOrgan || inOrgan(f)) c[aiStatus(f)]++;
  return c;
}
const attReady = () => S.stepDone >= 5;

function renderOrganSelect() {
  const sel = $("selOrgan");
  const keys = new Set(S.findings.map((f) => f.key));
  sel.innerHTML = '<option value="">全部部位</option>' + ORGANS.filter((o) => o.keys.some((k) => keys.has(k)))
    .map((o) => `<option value="${o.id}">${esc(o.zh)}</option>`).join("");
  sel.value = S.organ;
}

function renderFindings(animate = false) {
  const box = $("fList");
  if (!S.findings.length) { box.innerHTML = '<div class="placeholder">此病例沒有判讀結果</div>'; $("fCount").innerHTML = ""; return; }
  const c = counts(true);
  $("fCount").innerHTML = `<span class="hi"><b>${c.positive}</b>高信心</span><span class="mid"><b>${c.suspicious}</b>可能</span>` +
    (c.pending ? `<span class="pend-chip" title="這些疾病的模型尚在訓練存檔中，本次未判讀">${c.pending} 項待上線</span>` : "") +
    (c.not_covered ? `<span class="pend-chip nc-chip" title="這些疾病需要的器官不在本次掃描範圍內，未判讀">${c.not_covered} 項未涵蓋</span>` : "");
  $("fOrgan").textContent = S.organ ? organById(S.organ)?.zh || "" : "";
  let html = "", n = 0;
  const vis = S.findings.filter(inOrgan);
  for (const o of ORGANS) {
    if (S.organ && o.id !== S.organ) continue;
    const list = vis.filter((f) => ORGAN_OF[f.key]?.id === o.id && ORDER[aiStatus(f)] < 2);
    if (!list.length) continue;
    html += `<div class="og-h"><span class="sq" style="background:${o.color}"></span>${esc(o.zh)}</div>`;
    for (const f of list) html += findingHtml(f, animate ? n++ : 0);
  }
  const other = vis.filter((f) => !ORGAN_OF[f.key] && ORDER[aiStatus(f)] < 2);
  if (other.length) { html += `<div class="og-h"><span class="sq" style="background:#64748B"></span>其他</div>`; for (const f of other) html += findingHtml(f, animate ? n++ : 0); }
  if (!html) html = `<div class="empty-org">${S.organ ? "此部位" : "本病例"}沒有「高信心」或「可能」的 AI 發現。</div>`;
  const neg = vis.filter((f) => aiStatus(f) === "negative");
  if (neg.length) {
    const open = S.negOpen || neg.some((f) => f.key === S.sel);
    html += `<div class="neg-h${open ? " open" : ""}" data-g="negative"><span>未見異常</span><b>${neg.length}</b><span>項</span><span class="spacer"></span>${ICON.chev}</div>`;
    if (open) for (const f of neg) html += findingHtml(f, 0);
  }
  const pend = vis.filter((f) => aiStatus(f) === "pending");
  if (pend.length) {
    const open = !!S.pendOpen;
    html += `<div class="neg-h pend${open ? " open" : ""}" data-g="pending"><span>模型待上線</span><b>${pend.length}</b><span>項・未判讀</span><span class="spacer"></span>${ICON.chev}</div>`;
    if (open) for (const f of pend) html += findingHtml(f, 0);
  }
  const ncv = vis.filter((f) => aiStatus(f) === "not_covered");
  if (ncv.length) {
    const open = !!S.ncOpen;
    html += `<div class="neg-h pend nc${open ? " open" : ""}" data-g="not_covered"><span>未涵蓋（掃描範圍外）</span><b>${ncv.length}</b><span>項・未判讀</span><span class="spacer"></span>${ICON.chev}</div>`;
    if (open) for (const f of ncv) html += findingHtml(f, 0);
  }
  box.innerHTML = html;
  for (const el of box.querySelectorAll(".fi")) {
    el.onclick = (e) => { if (e.target.closest("button, .urow") || el.classList.contains("pending") || el.classList.contains("not_covered")) return; selectFinding(el.dataset.key); };
    el.querySelector(".ok")?.addEventListener("click", () => decide(el.dataset.key, "confirm"));
    el.querySelector(".no")?.addEventListener("click", () => decide(el.dataset.key, "reject"));
    el.querySelector(".loc")?.addEventListener("click", () => jumpToHot(true));
  }
  for (const el of box.querySelectorAll(".urow")) el.onclick = () => {
    if (!VW.focusUnit(+el.dataset.id)) toast("此器官不在分割結果中"); else showHint(el.dataset.name);
  };
  const ph = box.querySelector('.neg-h[data-g="pending"]');
  if (ph) ph.onclick = () => { S.pendOpen = !S.pendOpen; renderFindings(false); };
  const pc = $("fCount").querySelector(".pend-chip:not(.nc-chip)");
  if (pc) pc.onclick = () => { S.pendOpen = true; renderFindings(false); box.querySelector('.neg-h[data-g="pending"]')?.scrollIntoView({ block: "nearest" }); };
  const nch = box.querySelector('.neg-h[data-g="not_covered"]');
  if (nch) nch.onclick = () => { S.ncOpen = !S.ncOpen; renderFindings(false); };
  const ncc = $("fCount").querySelector(".nc-chip");
  if (ncc) ncc.onclick = () => { S.ncOpen = true; renderFindings(false); box.querySelector('.neg-h[data-g="not_covered"]')?.scrollIntoView({ block: "nearest" }); };
  const nh = box.querySelector('.neg-h[data-g="negative"]');
  if (nh) nh.onclick = () => { S.negOpen = !nh.classList.contains("open"); if (!S.negOpen && S.findings.some((f) => f.key === S.sel && aiStatus(f) === "negative")) S.sel = null; renderFindings(false); };
}

function findingHtml(f, delayIdx) {
  const st = aiStatus(f), p = num(f.prob), d = S.decisions[f.key];
  if (st === "pending") {
    return `<div class="fi pending" data-key="${esc(f.key)}"><div class="top"><div class="names"><div class="nm">${esc(zhName(f))}</div><div class="en">${esc(enName(f))}</div></div>` +
      `<span class="pill pending">${CONF_ZH.pending}</span></div><div class="pend-txt">此項模型尚在訓練存檔中，暫無判讀</div></div>`;
  }
  if (st === "not_covered") {
    return `<div class="fi not_covered" data-key="${esc(f.key)}"><div class="top"><div class="names"><div class="nm">${esc(zhName(f))}</div><div class="en">${esc(enName(f))}</div></div>` +
      `<span class="pill not_covered" title="${esc(STATUS_ZH.not_covered)}">${CONF_ZH.not_covered}</span></div>` +
      `<div class="pend-txt">${esc(coverageReason(f))}，未判讀（不列入陽性／可能計數與報告）</div></div>`;
  }
  const thr = num(f.t_f1) ?? num(f.t_pos), tn = num(f.t_neg);
  const pct = (v) => Math.max(0, Math.min(100, v * 100)).toFixed(1);
  const fin = present(f, d);
  const decTxt = d ? (d === "confirm" ? `醫師確認：${fin ? "有" : "無"}` : `醫師否決：改為${fin ? "有" : "無"}`) : "";
  const hasAtt = !!f.attention?.file;
  const gt = S.research && f.gt_positive === true ? ' <span class="badge gt" title="研究模式：真實標註">GT 陽性</span>' : "";
  const isSel = S.sel === f.key;
  const decPill = d ? `<span class="pill ${d === "confirm" ? "dec-ok" : "dec-no"}">${d === "confirm" ? "已確認" : "已否決"}</span>` : "";
  let xp = "";
  if (isSel) {
    const sent = sentenceOf(f, S.cs?.report);
    const units = S.selUnits || [];
    const mx = Math.max(1e-9, ...units.map((u) => Math.abs(u.contrib ?? 0)));
    const unitsHtml = units.length ? `<h5>主要貢獻器官（注意力）</h5>` + units.slice(0, 5).map((u) => {
      const [r, g, b] = VW.unitColor(u.id);
      const w = u.contrib == null ? 0 : (100 * Math.abs(u.contrib) / mx);
      return `<div class="urow" data-id="${u.id}" data-name="${esc(u.name)}" title="點擊跳到此器官"><span class="sw" style="background:rgb(${r},${g},${b})"></span>` +
        `<span>${esc(u.name)}</span><span class="ub"><i class="${(u.contrib ?? 0) < 0 ? "negc" : ""}" style="width:${w.toFixed(0)}%"></i></span>` +
        `<span class="uv">${u.contrib == null ? "—" : (u.contrib >= 0 ? "+" : "") + u.contrib.toFixed(2)}</span></div>`;
    }).join("") : "";
    xp = `<div class="xp">` +
      `<div class="row"><span class="lbl">模型機率</span><b>${p != null ? (p * 100).toFixed(1) + "%" : "—"}</b>${thr != null ? `<span class="muted">· 判讀門檻 ${(thr * 100).toFixed(1)}%</span>` : ""}</div>` +
      `<div class="pbar">${p != null ? `<div class="fill" style="width:${pct(p)}%"></div>` : ""}` +
      `${thr != null ? `<div class="tick" style="left:${pct(thr)}%" title="判讀門檻 ${(thr * 100).toFixed(1)}%"></div>` : ""}` +
      `${tn != null ? `<div class="tick n" style="left:${pct(tn)}%" title="陰性門檻 ${(tn * 100).toFixed(1)}%"></div>` : ""}</div>` +
      `<div class="legend"><i></i>判讀門檻　<i class="n"></i>陰性門檻</div>` +
      (sent ? `<div class="sent">AI 描述：${esc(sent)}</div>` : "") +
      unitsHtml +
      `<div class="act"><button class="ok${d === "confirm" ? " on" : ""}" title="同意 AI 判讀（${CONF_ZH[st]}${st === "negative" ? "：無" : "：有"}）">${ICON.check}確認</button>` +
      `<button class="no${d === "reject" ? " on" : ""}" title="不同意 AI 判讀（改為${st === "negative" ? "有" : "無"}）">${ICON.x}否決</button>` +
      `<span class="dec${d === "reject" ? " rej" : ""}">${decTxt}</span>` +
      `${attReady() && !hasAtt ? `<span class="noatt">${esc(f.attention?.reason_zh || (f.attention?.units?.length ? "無注意力圖" : "相關器官未分割到，無注意力圖"))}</span>` : ""}` +
      `${S.hot || units.length ? `<button class="loc" id="btnAttnGo" title="十字線跳到注意力熱點">${ICON.target}定位</button>` : ""}</div></div>`;
  }
  return `<div class="fi ${st}${isSel ? " sel" : ""}${d ? " decided" : ""}" data-key="${esc(f.key)}" style="animation-delay:${delayIdx * 60}ms">` +
    `<div class="top"><div class="names"><div class="nm">${esc(zhName(f))}${gt}</div><div class="en">${esc(enName(f))}</div></div>` +
    `${stageMock("classification") ? MOCK_TAG : ""}${decPill}<span class="pill ${st}">${CONF_ZH[st]}</span></div>${xp}</div>`;
}

function renderMeasurements() {
  const rows = measurementRows(S.cs?.measurements);
  $("measTable").querySelector("tbody").innerHTML = rows.length ? rows.map((r) =>
    `<tr><td><div class="mlabel">${esc(r.label)}</div>${r.note ? `<div class="mnote">${esc(r.note)}</div>` : ""}</td><td class="v">${esc(r.value)}<small>${esc(r.unit)}</small></td></tr>`).join("")
    : '<tr><td class="muted">此病例沒有自動量測結果。</td></tr>';
}

function decide(key, d) {
  if (S.findings.some((f) => f.key === key && UNSCORED.has(aiStatus(f)))) return;
  if (S.phase === "signed") { toast("報告已簽核；如需修改請先在「報告草稿」撤回簽核。"); return; }
  if (S.stepDone < 4) return;
  S.decisions[key] = S.decisions[key] === d ? undefined : d;
  if (!S.decisions[key]) delete S.decisions[key];
  if (S.stepDone >= 6) {
    if (!S.edited) { S.draft = draftText(S.cs, S.entry, S.findings, S.decisions); $("draft").value = S.draft; flashDraft(); flashTab("draft"); }
  }
  save();
  renderFindings(false);
  updateRegenNote();
  updateMeshes();
}
function flashDraft() { const t = $("draft"); t.classList.add("typing"); setTimeout(() => t.classList.remove("typing"), 500); }
function flashTab(name) {
  const b = $("sideTabs").querySelector(`[data-tab="${name}"]`);
  if (!b || b.classList.contains("on")) return;
  b.classList.add("flash"); setTimeout(() => b.classList.remove("flash"), 900);
}
function updateRegenNote() {
  if (!S.cs) return;
  const fresh = draftText(S.cs, S.entry, S.findings, S.decisions);
  $("regenNote").hidden = !(S.edited && S.stepDone >= 6 && S.phase !== "signed" && fresh !== S.draft);
}

// ================= ④ attention / localisation =================
async function selectFinding(key, { hint = true } = {}) {
  if (!attReady()) return;
  const f = S.findings.find((x) => x.key === key);
  if (!f || UNSCORED.has(aiStatus(f))) return;
  S.sel = key;
  if (aiStatus(f) === "negative") S.negOpen = true;
  if (S.organ && !inOrgan(f)) { S.organ = ""; $("selOrgan").value = ""; }
  const att = f.attention && typeof f.attention === "object" ? f.attention : {};
  S.selUnits = (Array.isArray(att.units) ? att.units : []).filter((u) => u && u.id != null)
    .map((u) => ({ id: +u.id, name: u.name_zh || VW.unitName(+u.id), contrib: num(u.contrib) }))
    .sort((a, b) => Math.abs(b.contrib ?? 0) - Math.abs(a.contrib ?? 0));
  S.hot = Array.isArray(att.hotspot_ras) && att.hotspot_ras.length === 3 && att.hotspot_ras.every((v) => num(+v) != null) ? att.hotspot_ras.map(Number) : null;
  renderFindings(false);
  document.querySelector(`.fi[data-key="${CSS.escape(key)}"]`)?.scrollIntoView({ block: "nearest" });
  VW.setHighlight(S.selUnits.map((u) => u.id));
  updateMeshes();
  if (att.file) {
    $("attNote").hidden = false; $("attNote").textContent = `載入注意力圖：${zhName(f)}…`;
    const res = await VW.showAttention(dataUrl(S.entry.case_id, att.file));
    if (S.sel !== key) return;
    if (res.ok) {
      if (!S.hot) S.hot = res.peakMM;
      $("attNote").innerHTML = `注意力熱圖：${esc(zhName(f))}<span class="hot-lg"><small>低</small><i></i><small>高</small></span><span class="muted small" title="熱圖由另一個輔助模型（E3_late）計算，僅供定位參考，與判讀分數的正式模型不同">（輔助模型）</span>`;
    } else if (!res.stale) $("attNote").textContent = "此項無注意力圖（檔案無法載入）";
  } else {
    VW.clearAttention();
    $("attNote").hidden = false;
    const why = typeof att.reason_zh === "string" && att.reason_zh.trim() ? att.reason_zh.trim() : "";
    $("attNote").textContent = why ? (S.selUnits.length ? `${why}（顯示相關器官：${S.selUnits.slice(0, 3).map((u) => u.name).join("、")}）` : why)
      : S.selUnits.length ? `此項無注意力圖（顯示相關器官：${S.selUnits.slice(0, 3).map((u) => u.name).join("、")}）` : "本例未分割到此項相關器官，無法產生注意力圖";
  }
  if (S.sel !== key) return;
  renderFindings(false);
  jumpToHot(hint);
}

// 定位: crosshair to the attention hotspot (or the top contributing unit) + bottom hint line
function jumpToHot(hint = true) {
  const topUnit = (S.selUnits || []).find((u) => VW.unitStats(u.id));
  if (S.hot) VW.focusPoint(S.hot, 115, topUnit ? VW.unitStats(topUnit.id).bbox : null);
  else if (topUnit) VW.focusUnit(topUnit.id);
  else return;
  if (hint) showHint(topUnit?.name);
}
function showHint(fallbackName) {
  const m = S.lastLoc || {};
  const organ = m.lab ? m.labName : (fallbackName ? `${fallbackName}附近` : "");
  const hu = m.hu != null && Number.isFinite(+m.hu) ? `${Math.round(m.hu)} HU` : "";
  const parts = [organ ? `十字線落在${organ}` : "十字線已移到熱點", hu].filter(Boolean);
  const el = $("locHint");
  el.innerHTML = `${ICON.target}<span>${esc(parts[0])}</span>${parts[1] ? `<span class="sepdot">·</span><span>${esc(parts[1])}</span>` : ""}`;
  el.hidden = false;
  el.style.animation = "none"; void el.offsetWidth; el.style.animation = "";
  clearTimeout(showHint._t); showHint._t = setTimeout(() => (el.hidden = true), 4500);
}

// 3D meshes: organ filter -> that organ; otherwise units of AI-positive / confirmed findings faint, selected finding's units solid
function updateMeshes() {
  const want = new Map();
  if (S.stepDone >= 2 && VW.hasLabels()) {
    const org = organById(S.organ);
    if (org && org.units.length) {
      for (const id of org.units) if (VW.unitStats(id)) want.set(id, 1);
    } else {
      for (const f of S.findings) {
        if (present(f, S.decisions[f.key]) !== true) continue;
        for (const u of f.attention?.units || []) if (u && u.id != null && VW.unitStats(u.id)) want.set(+u.id, 0.3);
      }
      const sf = S.findings.find((f) => f.key === S.sel);
      for (const u of (sf?.attention?.units || []).slice(0, 6)) if (u && u.id != null && VW.unitStats(u.id)) want.set(+u.id, 1);
    }
  }
  VW.setMeshUnits(want);
}

function selectOrgan(id) {
  S.organ = id || "";
  $("selOrgan").value = S.organ;
  const sf = S.findings.find((f) => f.key === S.sel);
  if (sf && !inOrgan(sf)) { S.sel = null; S.selUnits = []; S.hot = null; VW.clearAttention(); $("attNote").hidden = true; }
  const org = organById(S.organ);
  if (org && org.units.length && VW.focusUnits(org.units)) VW.setHighlight(org.units);
  else { VW.setHighlight(S.sel ? S.selUnits.map((u) => u.id) : []); if (!S.organ) VW.resetView(); else VW.resetView(); }
  renderFindings(false);
  updateMeshes();
}

// ---------- viewer overlays ----------
const TILE_ZH = { axial: "軸狀", coronal: "冠狀", sagittal: "矢狀", render: "3D" };
const ORIENT = { axial: ["A", "R"], coronal: ["S", "R"], sagittal: ["S", "P"] };   // [top, left] (radiological, NiiVue sagittal nose right)
function onTiles(tiles) {
  S.tiles = tiles;
  const ov = $("tileOv");
  ov.innerHTML = tiles.map((t) =>
    `<div class="tile ${t.x > 1 ? "bl" : ""} ${t.y > 1 ? "bt" : ""}" data-k="${t.kind}" style="left:${t.x}px;top:${t.y}px;width:${t.w}px;height:${t.h}px">` +
    `<span class="tl">${TILE_ZH[t.kind]}</span>` +
    (ORIENT[t.kind] ? `<span class="or-t">${ORIENT[t.kind][0]}</span><span class="or-l">${ORIENT[t.kind][1]}</span>` : "") +
    (t.kind === "axial" ? `<span class="tr" id="ovWL"></span><span class="bl2" id="ovAx"></span>` : "") +
    (t.kind === "render" ? `<button class="exp" title="${VW.VS.layout === "render" ? "回到四格" : "放大 3D"}">${ICON.expand}</button>` : "") +
    `</div>`).join("");
  ov.querySelector(".exp")?.addEventListener("click", () => setLayout(VW.VS.layout === "render" ? "quad" : "render"));
  const r = tiles.find((t) => t.kind === "render");
  const bar = $("bar3d");
  bar.hidden = !r;
  if (r) { bar.style.left = `${r.x + r.w / 2}px`; bar.style.top = `${r.y + r.h - 46}px`; }
  // attention legend sits in the 3D tile (quad) or the top-right corner (single view)
  const an = $("attNote");
  if (r && tiles.length > 1) { an.style.left = `${r.x + 12}px`; an.style.top = `${r.y + 34}px`; an.style.right = "auto"; }
  else { an.style.left = "auto"; an.style.right = "14px"; an.style.top = "40px"; }
  renderOverlayText();
}
function renderOverlayText() {
  const wl = $("ovWL"); if (wl) wl.textContent = `W ${S.win[0]}　L ${S.win[1]}`;
  const ax = $("ovAx"); if (!ax) return;
  const m = S.lastLoc, sl = VW.axialSlice();
  const parts = [];
  if (sl) parts.push(`第 ${sl.i}/${sl.n} 張`);
  if (m && m.hu != null && Number.isFinite(+m.hu)) parts.push(`${Math.round(m.hu)} HU`);
  if (m && m.lab && VW.VS.labelShown) parts.push(m.labName);
  ax.innerHTML = parts.map((p) => `<span>${esc(p)}</span>`).join("");
}
function onLocation(m) {
  S.lastLoc = m;
  renderOverlayText();
}

function setLayout(name) {
  for (const x of $("layoutBtns").querySelectorAll("button")) x.classList.toggle("on", x.dataset.layout === name);
  VW.setLayout(name);
}
function setWin(b) {
  for (const x of $("winBtns").querySelectorAll("button")) x.classList.toggle("on", x === b);
  S.win = [+b.dataset.w, +b.dataset.l];
  $("winName").textContent = b.dataset.name;
  VW.setWindow(S.win[0], S.win[1]);
  renderOverlayText();
}
const LAB_ZH = { outline: "輪廓", fill: "填色", off: "關" };
function setLabMode(mode) {
  S.labMode = mode;
  if (mode !== "off") S.labLastOn = mode;
  for (const x of $("labBtns").querySelectorAll("button")) x.classList.toggle("on", x.dataset.mode === mode);
  $("labName").textContent = LAB_ZH[mode];
  $("btnLab").classList.toggle("on", mode !== "off");
  VW.setLabelMode(mode);
  renderOverlayText();
}
function setRuler(on) {
  S.ruler = on;
  VW.setRuler(on);
  $("btnRuler").classList.toggle("on", on);
  $("gl").style.cursor = on ? "crosshair" : "";
  if (on) toast("量尺：在 2D 切面上按住左鍵拖曳量測距離（Ctrl＋拖曳仍可移動十字線）", 3000);
}

// ================= ⑤ report =================
function save() {
  if (!S.entry || S.entry.pending) return;
  store.set(caseKey(S.entry.case_id), { phase: S.phase, decisions: S.decisions, draft: S.draft, edited: S.edited, signed: S.signed });
}

function renderReportState() {
  const signed = S.phase === "signed" && S.signed;
  $("rDraftWrap").hidden = !!signed; $("rFinal").hidden = !signed;
  const chip = $("rState");
  if (signed) {
    chip.textContent = "已簽核"; chip.className = "tab-badge signed"; $("finalText").textContent = S.signed.text;
    $("signedBy").textContent = `已簽核 · ${S.signed.by || "放射科醫師"} · ${S.signed.at || ""}`;
  } else if (S.stepDone >= 6) { chip.textContent = S.edited ? "已修改" : "AI 草稿"; chip.className = "tab-badge review"; }
  else { chip.textContent = "產生中"; chip.className = "tab-badge new"; }
}

function finalReport() {
  const e = S.entry, now = new Date();
  const at = now.toLocaleString("zh-TW", { hour12: false });
  return {
    at,
    text: [
      "腹部電腦斷層影像報告",
      isMockCase() ? `（模擬結果：AI 判讀與草稿使用示範病例 ${S.cs?.mock_source || ""} 的預先計算結果，並非本影像的推論；非臨床用途）`
        : LIVE_OK && S.data === "live" ? "（研究用輔助工具輸出：AI 即時推論草稿經醫師確認）" : "（示範系統輸出：以驗證集預先計算的 AI 結果模擬，非臨床用途）",
      "────────────────────────",
      S.draft.trim(),
      "────────────────────────",
      `簽核醫師：${$("signer").value.trim() || "放射科醫師"}　簽核時間：${at}`,
      `資料集：${DATASETS[S.data] || S.data}　病例：${e.case_id}`,
      "AI 輔助：OWL 器官視窗學習（14 項腹部疾病篩檢）",
      "",
      "AI 判讀與醫師判定紀錄：",
      ...auditLines(S.findings, S.decisions),
    ].join("\n"),
  };
}

function sign() {
  const und = S.findings.filter((f) => aiStatus(f) === "suspicious" && !S.decisions[f.key]);
  if (und.length && !confirm(`仍有 ${und.length} 項「可能」未判定（${und.map(zhName).join("、")}）。\n未判定的項目將不列入報告。確定簽核？`)) return;
  S.draft = $("draft").value;
  const fr = finalReport();
  S.signed = { by: $("signer").value.trim(), at: fr.at, text: fr.text };
  S.phase = "signed";
  save();
  renderReportState();
  toast("報告已簽核");
}

function downloadTxt() {
  const blob = new Blob(["﻿" + (S.signed?.text || "")], { type: "text/plain;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${S.entry.case_id}_腹部CT報告.txt`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function printReport() {
  const t = S.signed?.text || "";
  const [h, ...rest] = t.split("\n");
  $("printArea").innerHTML = `<h1>${esc(h)}</h1>${esc(rest.join("\n"))}`;
  window.print();
}
async function copyDraft() {
  const t = $("draft").value;
  let ok = false;
  try { await navigator.clipboard.writeText(t); ok = true; } catch (e) {
    const ta = $("draft"); ta.focus(); ta.select();
    try { ok = document.execCommand("copy"); } catch (e2) { ok = false; }
  }
  toast(ok ? "已複製報告草稿，可直接貼到報告系統" : "無法存取剪貼簿，請手動選取複製");
}
function restoreDraft() {
  if (!S.cs || S.stepDone < 6 || S.phase === "signed") return;
  if (S.edited && !confirm("還原為 AI 原始草稿（保留目前的確認／否決），並捨棄手動修改？")) return;
  S.draft = draftText(S.cs, S.entry, S.findings, S.decisions); S.edited = false;
  $("draft").value = S.draft; save(); renderReportState(); updateRegenNote(); flashDraft();
  $("saveState").textContent = "已還原原始草稿";
}

function renderGt() {
  const r = S.cs?.report || {};
  const t = typeof r.gt_text === "string" && r.gt_text.trim() ? r.gt_text.trim() : [r.gt_findings, r.gt_impression].filter((x) => typeof x === "string" && x.trim()).join("\n\n");
  $("gtText").textContent = t || "此病例沒有真實報告。";
}
function applyResearch() {
  $("chkResearch").checked = S.research;
  $("gtCol").hidden = !S.research;
  $("right").classList.toggle("research", S.research);
  if (S.findings.length && S.stepDone >= 4) renderFindings(false);
  requestAnimationFrame(() => { try { VW.nv.resizeListener(); } catch (e) { /* not attached */ } });
}

function showTab(name) {
  S.tab = name;
  for (const b of $("sideTabs").querySelectorAll("button")) b.classList.toggle("on", b.dataset.tab === name);
  $("tabFind").hidden = name !== "find"; $("tabDraft").hidden = name !== "draft"; $("tabMeas").hidden = name !== "meas";
}

// ================= ⑥ model page =================
function renderModel() {
  $("mdlLead").textContent = `AUROC：區分「有／無」該發現的能力，0.5 為隨機、1.0 為完美。下列數值為 ${PERF.source}。`;
  $("mdlGrid").innerHTML = ORGANS.map((o) => {
    const rows = o.keys.map((k) => ({ k, v: PERF.auroc[k] })).filter((r) => r.v).sort((a, b) => b.v[0] - a.v[0]);
    if (!rows.length) return "";
    return `<div class="mcard"><h3><span class="sq" style="background:${o.color}"></span>${esc(o.zh)}</h3>` + rows.map(({ k, v }) => {
      const [auc, n, pos] = v, band = aucBand(auc), w = Math.max(0, Math.min(1, (auc - 0.5) / 0.5)) * 100;
      return `<div class="mrow" title="n=${n.toLocaleString()}，陽性 ${pos.toLocaleString()}"><span>${esc(ZH[k])}<span class="en">${esc(EN[k])}</span></span>` +
        `<span class="bar"><span class="bar-in ${band}" style="display:block;width:${w.toFixed(0)}%"></span></span><span class="v ${band}">${auc.toFixed(2)}</span></div>`;
    }).join("") + `</div>`;
  }).join("");
  $("mdlFoot").innerHTML = [
    `資料來源：${esc(PERF.detail)} 長條長度＝(AUROC − 0.5) ÷ 0.5。`,
    "CG 10k：目前沒有可對外列出的逐項驗證 AUROC，本頁不顯示該資料集數值。",
    "判讀等級：「高信心」＝模型機率 ≥ 判讀門檻（驗證集 F1 最佳）；「可能」＝介於陰性門檻與判讀門檻之間；其餘列為「未見異常」。",
    "尚未提供：側別推估、病灶大小／座標、外部院區驗證。",
  ].map((s) => `<div>${s}</div>`).join("");
}

// ================= events =================
$("logoMark").innerHTML = LOGO;
$("btnBack").innerHTML = ICON.back;
$("btnInfo").innerHTML = ICON.info;
$("icNew").innerHTML = ICON.upload;
$("dzIcon").innerHTML = ICON.upload;
$("btnHelpClose").innerHTML = ICON.x;
const paintTheme = () => { $("btnTheme").innerHTML = currentTheme() === "dark" ? ICON.sun : ICON.moon; };
paintTheme();
fillIcons();

$("btnTheme").onclick = () => { toggleTheme(store); paintTheme(); };
for (const b of $("nav").querySelectorAll("button")) b.onclick = () => {
  const n = b.dataset.nav;
  if (n === "worklist") { if (S.screen === "study" || S.screen === "model") { showScreen("worklist"); renderWorklist(); } else showWorklist(); }
  else if (n === "study" && S.entry) showScreen("study");
  else if (n === "model") showScreen("model");
};
$("btnBack").onclick = showWorklist;
$("btnReload").onclick = loadIndex;
$("selData").onchange = () => { S.data = $("selData").value; store.set("owlwf:data", S.data); S.entry = null; setUrl(); loadIndex(); showScreen("worklist"); };
$("btnResetDemo").onclick = () => {
  if (!confirm(`清除「${DATASETS[S.data] || S.data}」所有病例的判讀、草稿與簽核紀錄？`)) return;
  for (const k of store.keys(`owlwf:v1:${S.data}:`)) store.del(k);
  renderWorklist(); toast("已重設示範狀態");
};
const dz = $("dropZone");
$("btnPick").onclick = (e) => { e.stopPropagation(); $("fileInput").click(); };
dz.onclick = () => $("fileInput").click();
dz.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("fileInput").click(); } };
$("fileInput").onchange = (e) => { const fs = Array.from(e.target.files || []); e.target.value = ""; handleFiles(fs); };
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("over"); });
dz.addEventListener("dragleave", () => dz.classList.remove("over"));
dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("over"); handleFiles(Array.from(e.dataTransfer?.files || [])); });
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
$("btnNew").onclick = () => $("fileInput").click();
$("btnInfo").onclick = (e) => { e.stopPropagation(); $("caseInfo").hidden = !$("caseInfo").hidden; };

$("btnSkip").onclick = () => { S.skip = true; };
$("btnStopLive").onclick = async () => {
  if (!stopJob || !LIVE?.cancelJob) return;
  const b = $("btnStopLive"); b.disabled = true;
  const j = await stopLiveJob(stopJob.jid, stopJob.status);
  if (!j) { b.disabled = false; return; }
  showStopBtn(null);
  if (j.status === "cancelled" && S.entry?.case_id === j.id && !S.cs) liveStoppedUi(j);   // still in the progress view
};
$("btnReplay").onclick = () => {
  if (!S.entry) return;
  if (S.phase === "signed") { toast("已簽核的報告不會被重播覆蓋；只重播分析動畫。"); }
  const keep = { draft: S.draft };
  S.runTok++;
  const tok = S.runTok;
  resetStudyUi(); S.stepDone = 0; S.sel = null; S.selUnits = []; S.organ = "";
  S.draft = S.phase === "new" ? "" : keep.draft;
  renderCaseHeader();
  runPipeline(tok, false);
};
$("chkResearch").onchange = (e) => { S.research = e.target.checked; store.set("owlwf:research", S.research); applyResearch(); };
$("draft").addEventListener("input", () => {
  S.draft = $("draft").value; S.edited = true; save(); renderReportState(); updateRegenNote();
  $("saveState").textContent = `已自動儲存 ${new Date().toLocaleTimeString("zh-TW", { hour12: false, hour: "2-digit", minute: "2-digit" })}`;
});
$("btnRegen").onclick = () => {
  S.draft = draftText(S.cs, S.entry, S.findings, S.decisions); S.edited = false;
  $("draft").value = S.draft; save(); renderReportState(); updateRegenNote(); flashDraft();
};
$("btnCopy").onclick = copyDraft;
$("btnRestore").onclick = restoreDraft;
$("btnSign").onclick = sign;
$("btnUnsign").onclick = () => { if (!confirm("撤回簽核並回到草稿編輯？")) return; S.phase = "review"; S.signed = null; save(); renderReportState(); $("draft").value = S.draft; };
$("btnTxt").onclick = downloadTxt;
$("btnPrint").onclick = printReport;
for (const b of $("sideTabs").querySelectorAll("button")) b.onclick = () => showTab(b.dataset.tab);
$("selOrgan").onchange = (e) => selectOrgan(e.target.value);

// toolbar
for (const dd of document.querySelectorAll(".dd")) dd.querySelector(".dd-btn").onclick = (e) => {
  e.stopPropagation();
  const was = dd.classList.contains("open");
  for (const x of document.querySelectorAll(".dd.open")) x.classList.remove("open");
  if (!was) dd.classList.add("open");
};
for (const m of document.querySelectorAll(".dd-menu")) m.addEventListener("click", (e) => e.stopPropagation());
document.addEventListener("click", () => {
  for (const x of document.querySelectorAll(".dd.open")) x.classList.remove("open");
  $("caseInfo").hidden = true;
});
for (const b of $("winBtns").querySelectorAll("button")) b.onclick = () => { setWin(b); b.closest(".dd").classList.remove("open"); };
for (const b of $("labBtns").querySelectorAll("button")) b.onclick = () => { setLabMode(b.dataset.mode); b.closest(".dd").classList.remove("open"); };
for (const b of $("layoutBtns").querySelectorAll("button")) b.onclick = () => setLayout(b.dataset.layout);
for (const b of $("m3dBtns").querySelectorAll("button[data-v]")) b.onclick = () => {
  for (const x of $("m3dBtns").querySelectorAll("button[data-v]")) x.classList.toggle("on", x === b);
  VW.setView3D(b.dataset.v);
};
$("btnBoneVol").onclick = () => {
  const on = !$("btnBoneVol").classList.contains("on");
  $("btnBoneVol").classList.toggle("on", on);
  VW.set3DMode(on ? "volume" : "mesh");
};
$("rngLab").oninput = (e) => VW.setLabelOpacity(+e.target.value);
$("rngHeat").oninput = (e) => VW.setHeat({ op: +e.target.value });
$("rngThr").oninput = (e) => VW.setHeat({ thr: +e.target.value });
$("btnLab").onclick = () => setLabMode(S.labMode === "off" ? S.labLastOn : "off");
$("btnRuler").onclick = () => setRuler(!S.ruler);
$("btnClear").onclick = () => VW.clearMeasure();
$("btnReset").onclick = () => VW.resetView();
const openHelp = (on) => { $("helpModal").hidden = !on; };
$("btnHelp").onclick = () => openHelp(true);
$("btnHelpClose").onclick = () => openHelp(false);
$("helpModal").onclick = (e) => { if (e.target === $("helpModal")) openHelp(false); };

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") { openHelp(false); for (const x of document.querySelectorAll(".dd.open")) x.classList.remove("open"); $("caseInfo").hidden = true; return; }
  if ((e.target.closest && e.target.closest("input, select, textarea")) || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === "?") { openHelp($("helpModal").hidden); e.preventDefault(); return; }
  if ($("scrStudy").hidden) return;
  const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
  if (k >= "1" && k <= "4") { const b = $("winBtns").querySelectorAll("button")[+k - 1]; if (b) setWin(b); e.preventDefault(); }
  else if (k === "o") { setLabMode(S.labMode === "off" ? S.labLastOn : "off"); e.preventDefault(); }
  else if (k === "m") { setRuler(!S.ruler); e.preventDefault(); }
  else if (k === "r" || k === "0") { VW.resetView(); e.preventDefault(); }
  else if (e.key === "+" || e.key === "=") { VW.zoomBy(1.25); e.preventDefault(); }
  else if (e.key === "-" || e.key === "_") { VW.zoomBy(0.8); e.preventDefault(); }
  else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    const keys = [...document.querySelectorAll("#fList .fi:not(.pending):not(.not_covered)")].map((el) => el.dataset.key);
    if (!keys.length) return;
    const i = keys.indexOf(S.sel), j = e.key === "ArrowDown" ? Math.min(keys.length - 1, i + 1) : Math.max(0, i - 1);
    selectFinding(keys[i < 0 ? 0 : j]); e.preventDefault();
  }
});
$("gl").addEventListener("webglcontextlost", (e) => { e.preventDefault(); vMsg('<span style="color:var(--danger)">WebGL 內容遺失，請重新整理頁面</span>'); });

// ================= start =================
(async () => {
  window.OWLWF = { S, VW };                        // debugging hook
  applyResearch();
  await initLive();
  await loadIndex();
  const cid = q.get("case");
  if (cid) {
    const e = S.index.find((x) => x.case_id === cid) || { case_id: cid };
    openCase(e);
  } else if (q.get("view") === "model") showScreen("model");
})();
