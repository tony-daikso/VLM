// Report draft composition from case.json + radiologist decisions. Pure functions, no DOM.

export const STATUS_ZH = { positive: "陽性", suspicious: "可疑", negative: "陰性", pending: "模型待上線", not_covered: "未涵蓋（掃描範圍外）" };

const num = (v) => (typeof v === "number" && Number.isFinite(v) ? v : null);

// AI call: use case.json "status" as given; derive only when missing (t_f1 = decision threshold).
// "pending" = the model for this disease is not deployed yet (live: prob null, status "pending") — never read as negative.
// "not_covered" = the organs this disease needs are outside the scanned volume (live scan-coverage check; prob null,
// coverage_reason_zh) — not read, never negative; excluded from counts and the draft like "pending".
export function aiStatus(f) {
  if (f.status === "positive" || f.status === "suspicious" || f.status === "negative" || f.status === "pending" || f.status === "not_covered") return f.status;
  const p = num(f.prob);
  if (p == null) return f.pending_reason ? "pending" : "negative";
  const tf = num(f.t_f1) ?? num(f.t_pos) ?? 0.5, tn = num(f.t_neg);
  if (p >= tf) return "positive";
  if (tn != null && p >= tn) return "suspicious";
  return "negative";
}

// final presence after the radiologist's decision: true / false / null (suspicious, undecided)
export const isPending = (f) => aiStatus(f) === "pending";
export const isNotCovered = (f) => aiStatus(f) === "not_covered";
export const isUnscored = (f) => isPending(f) || isNotCovered(f);
export const coverageReason = (f) => f.coverage_reason_zh || f.attention?.reason_zh || "掃描範圍外";
export function present(f, dec) {
  const s = aiStatus(f);
  if (s === "pending" || s === "not_covered") return null;
  if (dec === "confirm") return s !== "negative";
  if (dec === "reject") return s === "negative";
  return s === "positive" ? true : s === "negative" ? false : null;
}
export const aiPresent = (f) => aiStatus(f) === "positive";
export const changed = (f, dec) => !isUnscored(f) && (present(f, dec) === true) !== aiPresent(f);

const asObj = (v) => (v && typeof v === "object" && !Array.isArray(v) ? v : {});

export function sentenceOf(f, rep) {
  const r = asObj(rep);
  return f.sentence_zh || asObj(r.generated_findings_zh)[f.key] || f.sentence || asObj(r.generated_findings)[f.key] || "";
}

export const zhName = (f) => f.name_zh || f.key;

// every sentence (zh + en) the report may carry for a finding — used to drop lines of not-deployed (pending) diseases
function sentencesOf(f, rep) {
  const r = asObj(rep), out = [];
  const add = (v) => { for (const x of Array.isArray(v) ? v : [v]) if (typeof x === "string" && x.trim().length > 3) out.push(x.trim()); };
  add(f.sentence_zh); add(f.sentence); add(f.sentence_en); add(f.sentences_all); add(f.sentences_all_zh);
  for (const k of ["generated_findings", "generated_findings_zh", "generated_findings_en"]) add(asObj(r[k])[f.key]);
  return [...new Set(out)];
}
const dropLines = (text, sents) => !sents.length ? text : text.split("\n").filter((ln) => !sents.some((s) => ln.includes(s))).join("\n");
const renumber = (text) => { let i = 0; return text.replace(/^(\s*)\d+\.\s/gm, (m, sp) => `${sp}${++i}. `); };

// live report: Chinese translation state ("pending" | "done" | "failed" | null when not a live report)
export const translationState = (rep) => asObj(asObj(rep).translation).status || null;

function fmtSex(s) {
  const t = String(s ?? "").trim().toUpperCase();
  return { M: "男", MALE: "男", F: "女", FEMALE: "女", "男": "男", "女": "女" }[t] || (s ? String(s) : "");
}
export function fmtAgeSex(age, sex) {
  const a = age == null || age === "" ? "" : (/^\d+(\.\d+)?$/.test(String(age)) ? `${age} 歲` : String(age));
  return [a, fmtSex(sex)].filter(Boolean).join("／") || "—";
}
export { fmtSex };

// body (findings section) + impression, given decisions {key: "confirm"|"reject"}
export function composeDraft(cs, allFindings, decisions) {
  const rep = asObj(cs.report);
  const pending = allFindings.filter(isPending);
  const notCovered = allFindings.filter(isNotCovered);
  const findings = allFindings.filter((f) => !isUnscored(f));
  const hasZh = typeof rep.generated_text === "string" && rep.generated_text.trim();
  // live report while the Chinese translation is pending / failed: the English original is used as-is
  const enOnly = !hasZh && typeof rep.generated_text_en === "string" && rep.generated_text_en.trim();
  let body = hasZh ? rep.generated_text.trim() : enOnly ? rep.generated_text_en.trim()
    : findings.filter((f) => present(f, decisions[f.key]) !== false || aiStatus(f) === "negative")
        .map((f) => sentenceOf(f, rep)).filter(Boolean).filter((s, i, a) => a.indexOf(s) === i).join("\n");
  const anyChange = findings.some((f) => changed(f, decisions[f.key]));
  const appended = [];
  for (const f of findings) {
    if (!changed(f, decisions[f.key])) continue;
    const s = sentenceOf(f, rep);
    const nowPresent = present(f, decisions[f.key]) === true;
    const repl = nowPresent ? `【醫師判讀】${zhName(f)}：陽性（請補充描述）。` : `【醫師判讀】未見${zhName(f)}（否決 AI 陽性判讀）。`;
    if (s && body.includes(s)) body = body.split(s).join(repl);
    else appended.push(repl);
  }
  if (appended.length) body += (body ? "\n" : "") + appended.join("\n");
  // pending (model not deployed) / not_covered (outside the scan): drop any line carrying its sentence; listed once at
  // the end of the draft instead
  const keepSents = new Set(findings.flatMap((f) => sentencesOf(f, rep)));      // shared sentences stay
  const pendSents = [...pending, ...notCovered].flatMap((f) => sentencesOf(f, rep)).filter((x) => !keepSents.has(x));
  body = dropLines(body, pendSents);

  let impression;
  const aiImp = dropLines(typeof rep.impression === "string" && rep.impression.trim() ? rep.impression.trim()
    : enOnly && typeof rep.impression_en === "string" ? rep.impression_en.trim() : "", pendSents).trim();
  if (!anyChange && aiImp) {
    // 「可能」(suspicious, undecided) items are flagged for verification even when the AI impression is used verbatim
    const sus = findings.filter((f) => present(f, decisions[f.key]) === null && !aiImp.includes(zhName(f)));
    const n0 = (aiImp.match(/^\s*\d+\./gm) || []).length;
    impression = aiImp + sus.map((f, i) => `\n${n0 ? `${n0 + i + 1}. ` : ""}${zhName(f)}（可能，請確認）。`).join("");
  }
  else {
    const items = [];
    for (const f of findings) {
      const pv = present(f, decisions[f.key]);
      if (pv === null) { items.push(`${zhName(f)}（請確認）`); continue; }
      if (!pv) continue;
      if (aiPresent(f)) { const s = sentenceOf(f, rep); items.push(s && !/正常|未見|無/.test(s.slice(0, 6)) ? s : `${zhName(f)}。`); }
      else items.push(`${zhName(f)}（醫師判讀為陽性）。`);
    }
    const uniq = items.filter((s, i, a) => a.indexOf(s) === i).sort((a, b) => (a.endsWith("（請確認）") ? 1 : 0) - (b.endsWith("（請確認）") ? 1 : 0));
    impression = uniq.length ? uniq.map((s, i) => `${i + 1}. ${s}`).join("\n") : `${findings.length} 項 AI 篩檢項目皆未見明顯異常。`;
  }
  impression = renumber(impression);
  return { body, impression, anyChange, pending, notCovered };
}

export function draftText(cs, idx, findings, decisions) {
  const { body, impression, pending, notCovered } = composeDraft(cs, findings, decisions);
  const e = idx || {};
  return [
    `檢查：${e.study_desc || cs.study_desc || "腹部電腦斷層"}`,
    `病例：${cs.case_id || e.case_id || ""}　年齡／性別：${fmtAgeSex(e.age ?? cs.age, e.sex ?? cs.sex)}`,
    "",
    "【發現】",
    body || "（無）",
    "",
    "【印象】",
    impression,
    ...(pending.length ? ["", `下列項目模型待上線，未判讀：${pending.map(zhName).join("、")}`] : []),
    ...(notCovered.length ? [...(pending.length ? [] : [""]), `下列項目不在掃描範圍內，未判讀：${notCovered.map(zhName).join("、")}`] : []),
  ].join("\n");
}

// audit section for the signed report
export function auditLines(findings, decisions) {
  const D = { confirm: "確認", reject: "否決" };
  return findings.map((f) => {
    const p = num(f.prob);
    const d = decisions[f.key];
    const fin = present(f, d);
    if (isPending(f)) return `- ${zhName(f)}：模型待上線，未判讀`;
    if (isNotCovered(f)) return `- ${zhName(f)}：未涵蓋（${coverageReason(f)}），未判讀`;
    return `- ${zhName(f)}：AI ${STATUS_ZH[aiStatus(f)]}${p != null ? `（${(p * 100).toFixed(1)}%）` : ""}；醫師 ${d ? D[d] : "未表示"} → 最終 ${fin === true ? "有" : fin === false ? "無" : "未定"}`;
  });
}

const MEAS = {
  aorta_max_diameter_cm: ["主動脈最大徑", "cm"],
  spleen_length_cm: ["脾臟長徑", "cm"],
  spleen_volume_ml: ["脾臟體積", "mL"],
  liver_volume_ml: ["肝臟體積", "mL"],
  liver_hu_mean: ["肝臟平均 CT 值", "HU"],
  spleen_hu_mean: ["脾臟平均 CT 值", "HU"],
  liver_minus_spleen_hu: ["肝脾 CT 值差", "HU"],
  L1_trabecular_hu: ["L1 椎體海綿骨 CT 值", "HU"],
  aorta_max_diameter_mm: ["主動脈最大徑", "mm"],
  bone_hu: ["椎體骨小樑 CT 值", "HU"],
  l1_trabecular_hu: ["L1 椎體海綿骨 CT 值", "HU"],
};
// -> [{label, value, unit, note}]
export function measurementRows(m) {
  const o = asObj(m), notes = asObj(o._notes), rows = [];
  for (const [k, v] of Object.entries(o)) {
    if (k.startsWith("_") || /raw|_level$|note|source/i.test(k)) continue;
    if (v == null || (typeof v === "object")) continue;
    let [label, unit] = MEAS[k] || [k.replace(/_/g, " "), ""];
    if (k === "bone_hu" && typeof o.bone_hu_level === "string") label = `${o.bone_hu_level} 椎體骨小樑 CT 值`;
    rows.push({ key: k, label, value: typeof v === "number" ? (Math.abs(v) >= 100 ? v.toFixed(0) : String(+v.toFixed(2))) : String(v), unit, note: notes[k] || "" });
  }
  const order = Object.keys(MEAS);
  rows.sort((a, b) => ((order.indexOf(a.key) + 1 || 99) - (order.indexOf(b.key) + 1 || 99)));
  return rows;
}
