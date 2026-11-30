// UI vocabulary for the redesigned workstation: organ groups, English names, confidence wording,
// model-performance numbers, icons, theme. No DOM state beyond theme; imported by app.js.

// 14 disease keys -> organ group. Order of ORGANS = display order of finding groups.
export const ORGANS = [
  { id: "liver", zh: "肝臟", color: "#B15648", units: [1], keys: ["hepatic_steatosis"] },
  { id: "biliary", zh: "膽道／膽囊", color: "#58A05C", units: [6], keys: ["surgically_absent_gallbladder", "gallstones", "biliary_ductal_dilation"] },
  { id: "spleen", zh: "脾臟", color: "#7D4B95", units: [2], keys: ["splenomegaly"] },
  { id: "kidney", zh: "腎臟", color: "#DB7E38", units: [4, 5], keys: ["hydronephrosis"] },
  { id: "vessel", zh: "血管", color: "#DC3B3B", units: [9], keys: ["abdominal_aortic_aneurysm", "atherosclerosis"] },
  { id: "bone", zh: "骨骼", color: "#D8CFBC", units: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27], keys: ["osteopenia", "fracture"] },
  { id: "bowel", zh: "腸道", color: "#C49A6C", units: [10, 11], keys: ["bowel_obstruction", "appendicitis"] },
  { id: "peritoneum", zh: "腹膜", color: "#64748B", units: [], keys: ["ascites", "free_air"] },
];
export const ORGAN_OF = Object.fromEntries(ORGANS.flatMap((o) => o.keys.map((k) => [k, o])));
export const organById = (id) => ORGANS.find((o) => o.id === id) || null;

export const EN = {
  hepatic_steatosis: "hepatic steatosis",
  surgically_absent_gallbladder: "status post cholecystectomy",
  gallstones: "cholelithiasis",
  biliary_ductal_dilation: "biliary ductal dilatation",
  splenomegaly: "splenomegaly",
  hydronephrosis: "hydronephrosis",
  abdominal_aortic_aneurysm: "abdominal aortic aneurysm",
  atherosclerosis: "atherosclerotic calcification",
  osteopenia: "osteopenia",
  fracture: "fracture",
  bowel_obstruction: "bowel obstruction",
  appendicitis: "appendicitis",
  ascites: "ascites",
  free_air: "pneumoperitoneum (free air)",
};
export const enName = (f) => EN[f.key] || String(f.key || "").replace(/_/g, " ");

// AI status -> reference wording (高信心 = positive, 可能 = suspicious)
export const CONF_ZH = { positive: "高信心", suspicious: "可能", negative: "未見異常", pending: "模型待上線", not_covered: "未涵蓋" };

// Unit colours used in the viewer (labels.json key -> RGB), matching the reference palette.
export const UNIT_RGB = {
  liver: [177, 86, 72], spleen: [125, 75, 149], pancreas: [226, 195, 96], kidney_left: [219, 126, 56], kidney_right: [219, 126, 56],
  gallbladder: [88, 160, 92], stomach: [196, 150, 120], adrenal: [230, 170, 90], aorta: [220, 59, 59],
  small_bowel: [201, 162, 122], colon: [184, 140, 98],
};
const BONE_RGB = [216, 207, 188];
export function restyleLabels(list) {
  return (list || []).map((l) => {
    const k = String(l.key || "");
    const rgb = UNIT_RGB[k] || (/^(T\d+|L\d|lumbar|unit_12|ribs|sacrum|hip|femur)/i.test(k) ? BONE_RGB : null);
    return rgb ? { ...l, color: rgb } : l;
  });
}

// Model performance shown on 模型說明. Source: Merlin production OWL model, per-disease AUROC on the
// Merlin validation split (report_gen/oof/out/check.csv, split=val). Test split is locked and not shown.
export const PERF = {
  source: "Merlin 驗證集（val）",
  detail: "Merlin 驗證集 5,055 例（每項 n_scored 4,941–5,052）；OWL 生產模型。測試集鎖定，未列出。",
  auroc: {
    hepatic_steatosis: [0.832, 5009, 715],
    surgically_absent_gallbladder: [0.984, 5039, 1058],
    gallstones: [0.881, 4989, 465],
    biliary_ductal_dilation: [0.911, 5005, 575],
    splenomegaly: [0.981, 5018, 362],
    hydronephrosis: [0.957, 5024, 344],
    abdominal_aortic_aneurysm: [0.990, 5052, 32],
    atherosclerosis: [0.921, 5037, 1571],
    osteopenia: [0.890, 5034, 235],
    fracture: [0.897, 4941, 556],
    bowel_obstruction: [0.956, 4960, 386],
    appendicitis: [0.920, 5020, 118],
    ascites: [0.915, 4978, 949],
    free_air: [0.912, 5012, 245],
  },
};
export const ZH = {
  hepatic_steatosis: "脂肪肝", surgically_absent_gallbladder: "膽囊切除術後", gallstones: "膽結石", biliary_ductal_dilation: "膽管擴張",
  splenomegaly: "脾腫大", hydronephrosis: "腎水腫", abdominal_aortic_aneurysm: "腹主動脈瘤", atherosclerosis: "動脈粥狀硬化",
  osteopenia: "骨質減少", fracture: "骨折", bowel_obstruction: "腸阻塞", appendicitis: "闌尾炎", ascites: "腹水", free_air: "腹腔游離氣體",
};
export const aucBand = (v) => (v >= 0.9 ? "hi" : v >= 0.8 ? "mid" : "lo");

// contrast phase chip from study description
export function phaseZh(desc) {
  const d = String(desc || "").toLowerCase();
  if (/portal|門脈/.test(d)) return "門脈期";
  if (/arterial|動脈期/.test(d)) return "動脈期";
  if (/delay|延遲/.test(d)) return "延遲期";
  if (/non-?contrast|無顯影|without contrast|c-\s/.test(d)) return "非顯影";
  return "";
}
export function ageBand(age) {
  const a = Number(age);
  if (!Number.isFinite(a) || age === null || age === "") return "";
  const lo = Math.floor(a / 10) * 10;
  return `${lo}–${lo + 9} 歲`;
}

// inline icons (stroke = currentColor), 16px
const I = (d, extra = "") => `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"${extra}>${d}</svg>`;
export const ICON = {
  grid: I('<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>'),
  cube: I('<path d="M12 3 20 7.5v9L12 21l-8-4.5v-9z"/><path d="M12 12l8-4.5M12 12v9M12 12 4 7.5"/>'),
  layers: I('<path d="M12 3 2 8.5l10 5.5 10-5.5z"/><path d="m2 15.5 10 5.5 10-5.5"/>'),
  ruler: I('<path d="M4 20 20 4"/><path d="m7 17 1.5 1.5M10 14l1.5 1.5M13 11l1.5 1.5M16 8l1.5 1.5"/>'),
  trash: I('<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13"/>'),
  reset: I('<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>'),
  info: I('<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 7.5v.5"/>'),
  sun: I('<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>'),
  moon: I('<path d="M20 14.5A8 8 0 1 1 9.5 4a6.5 6.5 0 0 0 10.5 10.5z"/>'),
  upload: I('<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>'),
  back: I('<path d="M19 12H5M11 18l-6-6 6-6"/>'),
  target: I('<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>'),
  copy: I('<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>'),
  expand: I('<path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/>'),
  check: I('<path d="m5 12.5 4.5 4.5L19 7"/>'),
  x: I('<path d="M6 6l12 12M18 6 6 18"/>'),
  heat: I('<path d="M12 3c1 3 5 5 5 10a5 5 0 0 1-10 0c0-2 1-3.5 2-4.5.5 2 1.5 3 3 3-1-3 0-6 0-8.5z"/>'),
  chev: I('<path d="m6 9 6 6 6-6"/>', ' class="chev"'),
  print: I('<path d="M7 9V3h10v6M7 18H4v-7h16v7h-3"/><rect x="7" y="14" width="10" height="7"/>'),
  doc: I('<path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>'),
  sign: I('<path d="M4 20h16"/><path d="m14.5 4.5 3 3L8 17H5v-3z"/>'),
};

// our own logo mark: rounded tile, teal->sky gradient, white "owl eyes over slice" line icon
export const LOGO = `<svg viewBox="0 0 32 32" width="28" height="28" aria-hidden="true"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2DD4BF"/><stop offset="1" stop-color="#38BDF8"/></linearGradient></defs>
<rect width="32" height="32" rx="8" fill="url(#lg)"/><g fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"><circle cx="11.5" cy="13.5" r="3.6"/><circle cx="20.5" cy="13.5" r="3.6"/><path d="M15 9.2 16 11l1-1.8"/><path d="M8 22.5c2.5 1.6 5.2 2.4 8 2.4s5.5-.8 8-2.4"/></g><circle cx="11.5" cy="13.5" r="1.1" fill="#fff"/><circle cx="20.5" cy="13.5" r="1.1" fill="#fff"/></svg>`;

// ---------- theme ----------
export function initTheme(store) {
  const t = store.get("owlwf:theme", null);
  document.documentElement.dataset.theme = t === "light" ? "light" : "dark";   // dark by default (reading room)
}
export function currentTheme() {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}
export function toggleTheme(store) {
  const t = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  store.set("owlwf:theme", t);
  return t;
}
