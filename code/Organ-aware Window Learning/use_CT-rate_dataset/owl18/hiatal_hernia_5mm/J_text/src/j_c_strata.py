"""J_text part C (2/2): odds ratios of related v6 fields / text features, negative-credibility strata, age strata and
rough missed-label estimate for 食道裂孔疝氣.  Statistics only: no label change, no label file, no model score anywhere.
Input: J_text/work_c/master_c.pkl (j_c_build.py).  Optional: J_text/a_hits.csv (other agent's text clues).
Writes c_or.csv, c_strata.csv, c_missing_estimate.txt, c_report.txt"""
import os, re
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

O = "/media/daikso/Tony/CT-rate/owl18"
J = O + "/hiatal_hernia_5mm/J_text"
M = pd.read_pickle(J + "/work_c/master_c.pkl")
M = M[M.y.notna()].copy()
M["y"] = M.y.astype(int)
M["female"] = (M.sex == "F").astype(int)
AB = [0, 40, 50, 60, 70, 80, 200]; AL = ["<40", "40–49", "50–59", "60–69", "70–79", "≥80"]
M["ab"] = pd.cut(M.age, AB, right=False, labels=AL).astype(str)
M.loc[M.age.isna(), "ab"] = "NA"
q = M.n_words_clean.quantile([1 / 3, 2 / 3]).values
M["len3"] = np.select([M.n_words_clean < q[0], M.n_words_clean < q[1]], ["短", "中"], "長")
qa = M.n_absent17.quantile([1 / 3, 2 / 3]).values
M["thr3"] = np.select([M.n_absent17 < qa[0], M.n_absent17 < qa[1]], ["低", "中"], "高")
M["eso_abd"] = np.select([M.m_eso & M.abd_any, M.m_eso & ~M.abd_any, ~M.m_eso & M.abd_any],
                         ["A 食道＋上腹部都有寫", "B 只寫食道", "C 只寫上腹部"], "D 兩者都沒寫")
s3 = pd.read_csv(O + "/hiatal_hernia_5mm/A_baseline/tables/s3_report_style_clusters.csv")
oe = dict(zip(s3["文字風格群"], s3["觀察／預期"]))
M["style_grp"] = M.rstyle.map(lambda c: "高通報群（A s3 觀察／預期≥1）" if oe.get(c, 0) >= 1 else ("低通報群（<0.7）" if oe.get(c, 0) < 0.7 else "中間群"))
ZH = {"medical_material": "醫療器材", "arterial_wall_calcification": "動脈壁鈣化", "cardiomegaly": "心臟肥大",
      "pericardial_effusion": "心包膜積液", "coronary_artery_wall_calcification": "冠狀動脈鈣化", "lymphadenopathy": "淋巴結腫大",
      "emphysema": "肺氣腫", "atelectasis": "肺塌陷", "lung_nodule": "肺結節", "lung_opacity": "肺浸潤",
      "pulmonary_fibrotic_sequela": "纖維化後遺症", "pleural_effusion": "肋膜積液", "mosaic_attenuation_pattern": "馬賽克衰減",
      "peribronchial_thickening": "支氣管周圍增厚", "consolidation": "實質化", "bronchiectasis": "支氣管擴張",
      "interlobular_septal_thickening": "小葉間隔增厚"}

# optional text clues from agent A (per-case flags; a_hits.csv is the per-sentence long form of the same rules)
HITS = J + "/a_case_flags.csv"
hits_ok = os.path.exists(HITS)
if hits_ok:
    H = pd.read_csv(HITS).drop_duplicates("case_id").set_index("case_id")
    M["hit_any"] = H.any_hiatal_cue.reindex(M.index).fillna(0).astype(bool)          # 1a∪2∪3a∪3b∪3c∪4a∪5a (unnegated)
    M["hit_ctx"] = H.any_hiatal_or_context.reindex(M.index).fillna(0).astype(bool)   # + other diaphragm hernia / post-op context
    M["hit_cov"] = H.any_hiatal_cue.reindex(M.index).notna()
    print("a_case_flags joined, coverage", M.hit_cov.mean(), "neg cue", int((M.hit_any & (M.y == 0)).sum()),
          "neg ctx", int((M.hit_ctx & (M.y == 0)).sum()), flush=True)


# ---------------- 1. odds ratios (crude + Mantel–Haenszel over 10-yr age bins)
def mh_or(x, y, strata):
    R = S = PR = PSQR = QS = 0.0
    for _, g in pd.DataFrame({"x": x, "y": y, "s": strata}).groupby("s"):
        a = ((g.x == 1) & (g.y == 1)).sum(); b = ((g.x == 1) & (g.y == 0)).sum()
        c = ((g.x == 0) & (g.y == 1)).sum(); d = ((g.x == 0) & (g.y == 0)).sum(); n = a + b + c + d
        if n == 0:
            continue
        r, s_ = a * d / n, b * c / n; P, Q = (a + d) / n, (b + c) / n
        R += r; S += s_; PR += P * r; PSQR += P * s_ + Q * r; QS += Q * s_
    if R == 0 or S == 0:
        return np.nan, np.nan, np.nan
    orr = R / S; v = PR / (2 * R * R) + PSQR / (2 * R * S) + QS / (2 * S * S)
    return orr, np.exp(np.log(orr) - 1.96 * np.sqrt(v)), np.exp(np.log(orr) + 1.96 * np.sqrt(v))


IND = [("其他標籤", "lab_" + f, ZH[f] + "（v6 陽性）") for f in ZH]
IND += [("v6 器材 types", "mm_" + t, t) for t in ["tube_or_drain", "stent_or_stent_graft", "clip_suture_staple_mesh", "other", "cardiac_device",
                                                 "sternal_wire", "vascular_catheter_port", "orthopedic_hardware_cement", "valve_prosthesis", "breast_implant", "embolisation_coil"]]
IND += [("v6 器材 quotes 關鍵字", "q_" + k, z) for k, z in [("ng_tube", "鼻胃管／餵食管"), ("eso_stent", "食道支架"), ("gastrostomy", "胃造口"),
                                                       ("chole_clip", "膽囊切除夾"), ("gastric_surg", "胃食道手術"), ("sternotomy", "胸骨切開／CABG"),
                                                       ("postop_any", "任何術後字眼")]]
IND += [("原文（去疝氣句）", "t_" + k, z) for k, z in [("ng_tube", "鼻胃管／餵食管"), ("eso_stent", "食道支架"), ("gastrostomy", "胃造口"),
                                                   ("chole_clip", "膽囊切除夾"), ("gastric_surg", "胃食道手術"), ("postop_any", "任何術後字眼"),
                                                   ("gallstone", "膽結石"), ("cholecystectomy", "膽囊切除／未見膽囊"), ("hepatosteatosis", "脂肪肝"),
                                                   ("kyphosis", "脊柱後凸／側彎"), ("osteophyte", "脊椎退化／骨刺"), ("vert_fx", "脊椎壓迫性骨折"),
                                                   ("obes", "肥胖")]]
IND += [("寫法（去疝氣句）", "m_" + k, z) for k, z in [("eso", "提到食道"), ("liver", "提到肝"), ("gb", "提到膽囊／膽道"), ("spleen", "提到脾"),
                                                   ("adrenal", "提到腎上腺"), ("kidney", "提到腎"), ("pancreas", "提到胰"), ("stomach", "提到胃"),
                                                   ("upper_abd", "提到上腹部（統稱）"), ("diaphragm", "提到橫膈")]]
IND += [("寫法（去疝氣句）", "abd_any", "有任何上腹部描述"), ("寫法（去疝氣句）", "eso_normal_tpl", "食道正常套語"),
        ("寫法（去疝氣句）", "eso_abn", "食道異常描述（擴張／增厚等）")]
rows = []
P = M[M.y == 1]; N = M[M.y == 0]
for grp, col, zh in IND:
    x = M[col].fillna(0).astype(int)
    a = int(x[M.y == 1].sum()); b = int(x[M.y == 0].sum())
    c = len(P) - a; d = len(N) - b
    cor = (a + .5) * (d + .5) / ((b + .5) * (c + .5))
    mo, lo, hi = mh_or(x.values, M.y.values, M.ab.values)
    rows.append({"類別": grp, "欄位": col, "說明": zh, "陽性中有": a, "陽性比例": a / len(P), "陰性中有": b, "陰性比例": b / len(N),
                 "有此項者陽性率": a / max(a + b, 1), "粗 OR": cor, "年齡 MH OR": mo, "MH 95% 下限": lo, "MH 95% 上限": hi})
OR = pd.DataFrame(rows)
OR.to_csv(J + "/c_or.csv", index=False, float_format="%.4f")


# ---------------- 2. strata (negatives' credibility) and age
W = M.ab.value_counts(normalize=True)  # standard population = all train+dev


def std_rate(D):
    r = D.groupby("ab").y.mean(); w = W.reindex(r.index)
    return float((r * w).sum() / w.sum()) if len(r) else np.nan


def srow(table, name, D):
    n = len(D); p = int(D.y.sum())
    r = {"表": table, "分層": name, "n": n, "陽性": p, "陰性": n - p, "陽性率": p / n if n else np.nan,
         "年齡標準化陽性率": std_rate(D), "年齡中位數": D.age.median(), "佔全部陰性": (n - p) / len(N),
         "陰性中_年齡≥60": int(((D.y == 0) & (D.age >= 60)).sum())}
    if hits_ok:
        Dn = D[(D.y == 0) & D.hit_cov]; Dp = D[(D.y == 1) & D.hit_cov]
        r["陰性文字線索命中率"] = Dn.hit_any.mean() if len(Dn) else np.nan
        r["陰性文字線索命中數"] = int(Dn.hit_any.sum())
        r["陽性文字線索命中率"] = Dp.hit_any.mean() if len(Dp) else np.nan
        r["陰性含背景線索命中數"] = int(Dn.hit_ctx.sum())
    return r


rows = []
rows.append(srow("全部", "train＋dev 全部", M))
rows.append(srow("全部", "只 train（對照 A_baseline）", M[M.split == "train"]))
for col, tab in [("eso_abd", "食道×上腹部"), ("len3", "報告長度三分位（去疝氣句字數）"), ("thr3", "v6 完整度三分位（其他 17 類明確否認數）"),
                 ("style_grp", "A_baseline 寫法群"), ("ab", "年齡層")]:
    for k in sorted(M[col].unique()):
        rows.append(srow(tab, str(k), M[M[col] == k]))
for k in sorted(M.eso_abd.unique()):
    for l in ["短", "中", "長"]:
        D = M[(M.eso_abd == k) & (M.len3 == l)]
        if len(D):
            rows.append(srow("食道×上腹部×長度", f"{k}｜{l}", D))
for k in sorted(M.eso_abd.unique()):
    for a in AL:
        D = M[(M.eso_abd == k) & (M.ab == a)]
        if len(D):
            rows.append(srow("食道×上腹部×年齡", f"{k}｜{a}", D))
for a in AL:
    for l in ["短", "中", "長"]:
        D = M[(M.ab == a) & (M.len3 == l)]
        rows.append(srow("年齡×長度", f"{a}｜{l}", D))
for k in ["m_liver", "m_gb", "m_spleen", "m_adrenal", "m_kidney", "m_pancreas", "m_stomach", "m_upper_abd"]:
    rows.append(srow("單一上腹部器官（去疝氣句）", k + "=有", M[M[k]]))
for nm, mk in [("急性病況（肋膜積液／引流管／鼻胃管）", (M.lab_pleural_effusion == 1) | M.mm_tube_or_drain | M.t_ng_tube),
               ("無急性病況", ~((M.lab_pleural_effusion == 1) | M.mm_tube_or_drain | M.t_ng_tube)),
               ("脊柱後凸／退化／壓迫骨折", M.t_kyphosis | M.t_osteophyte | M.t_vert_fx)]:
    rows.append(srow("臨床背景", nm, M[mk]))
rows.append(srow("食道寫法", "食道正常套語", M[M.eso_normal_tpl]))
rows.append(srow("食道寫法", "提食道但非正常套語", M[M.m_eso & ~M.eso_normal_tpl]))
rows.append(srow("食道寫法", "完全沒提食道", M[~M.m_eso]))
ST = pd.DataFrame(rows)


# ---------------- 3. missed-label estimate
def cell_missing(D, ref_mask, cells, by_sex=False):
    """expected = n_cell x p_ref(age bin [, sex]); missing = sum max(0, expected - observed) over cells."""
    keys = ["ab"] + (["female"] if by_sex else [])
    R = D[ref_mask].groupby(keys).y.mean()
    E = D.groupby(keys + cells).agg(n=("y", "size"), obs=("y", "sum")).reset_index()
    E["pref"] = E.set_index(keys).index.map(lambda k: R.get(k, np.nan))
    E = E[E.ab != "NA"]
    E["exp"] = E.n * E.pref
    E["miss"] = (E.exp - E.obs).clip(lower=0)
    return E


def lr_counterfactual(D, rep_cols, set_to):
    """y ~ age bins + sex + disease burden + reporting variables; set reporting variables to the best level, sum (p_cf - p_fit)."""
    X = pd.get_dummies(D[["ab"] + rep_cols].astype(str), drop_first=False).astype(float)
    X["female"] = D.female.values; X["n_pos17"] = np.log1p(D.n_pos17.values)
    m = LogisticRegression(C=1.0, max_iter=3000).fit(X.values, D.y.values)
    Xc = X.copy()
    for c, v in set_to.items():
        for col in [k for k in X.columns if k.startswith(c + "_")]:
            Xc[col] = 1.0 if col == f"{c}_{v}" else 0.0
    pf = m.predict_proba(X.values)[:, 1]; pc = m.predict_proba(Xc.values)[:, 1]
    return float((pc - pf).sum()), float(pf.sum()), pc, pf


EST = []
outs = {}
for scope, D in [("train＋dev（volume）", M), ("train only（volume，對照 A_baseline）", M[M.split == "train"]),
                 ("train＋dev（不重複報告）", M.drop_duplicates("text_id"))]:
    for rname, rmask, cells in [
        ("R1 參考＝A 食道＋上腹部都有寫", D.eso_abd == "A 食道＋上腹部都有寫", ["eso_abd"]),
        ("R2 參考＝A 且報告長度上三分位", (D.eso_abd == "A 食道＋上腹部都有寫") & (D.len3 == "長"), ["eso_abd", "len3"]),
        ("R3 參考＝A_baseline 高通報寫法群", D.style_grp.str.startswith("高通報"), ["style_grp"]),
        ("R4 參考＝A＋長＋高通報群", (D.eso_abd == "A 食道＋上腹部都有寫") & (D.len3 == "長") & D.style_grp.str.startswith("高通報"),
         ["eso_abd", "len3", "style_grp"])]:
        E = cell_missing(D, rmask, cells)
        Es = cell_missing(D, rmask, cells, by_sex=True)
        EST.append({"範圍": scope, "參考層": rname, "參考層 n": int(rmask.sum()), "參考層陽性率": D[rmask].y.mean(),
                    "全體觀察陽性": int(D.y.sum()), "預期陽性（年齡）": E.exp.sum(), "粗估漏標（年齡，各格≥0）": E.miss.sum(),
                    "粗估漏標（年齡×性別）": Es.miss.sum(), "陰性數": int((D.y == 0).sum())})
        outs[(scope, rname)] = E
    for lname, cols, best in [("L1 LR：eso_abd", ["eso_abd"], {"eso_abd": "A 食道＋上腹部都有寫"}),
                              ("L2 LR：eso_abd＋長度", ["eso_abd", "len3"], {"eso_abd": "A 食道＋上腹部都有寫", "len3": "長"}),
                              ("L3 LR：eso_abd＋長度＋寫法群（12 群）", ["eso_abd", "len3", "rstyle"], None)]:
        if best is None:
            b = D.groupby("rstyle").y.mean().idxmax()
            best = {"eso_abd": "A 食道＋上腹部都有寫", "len3": "長", "rstyle": str(b)}
        miss, fit, pc, pf = lr_counterfactual(D, cols, best)
        EST.append({"範圍": scope, "參考層": lname + "（調整年齡、性別、其他 17 類陽性數；反事實設為最佳寫法）",
                    "全體觀察陽性": int(D.y.sum()), "預期陽性（年齡）": fit + miss, "粗估漏標（年齡，各格≥0）": miss, "陰性數": int((D.y == 0).sum())})
        if scope.startswith("train＋dev（volume"):
            M["p_cf_" + lname[:2]] = pc; M["p_fit_" + lname[:2]] = pf
EST = pd.DataFrame(EST)

# per-cell missing (R1, train+dev volume) for strata file
E1 = outs[("train＋dev（volume）", "R1 參考＝A 食道＋上腹部都有寫")]
for _, r in E1.iterrows():
    ST.loc[len(ST)] = {"表": "漏標粗估 R1 各格", "分層": f"{r.eso_abd}｜{r.ab}", "n": r.n, "陽性": r.obs, "陰性": r.n - r.obs,
                       "陽性率": r.obs / r.n, "年齡標準化陽性率": np.nan, "佔全部陰性": (r.n - r.obs) / len(N),
                       "預期陽性": r.exp, "粗估漏標": r.miss}
ST.to_csv(J + "/c_strata.csv", index=False, float_format="%.4f")

# ---------------- 4. candidate "probable" definitions (counts only; nothing written as labels)
M["acute"] = (M.lab_pleural_effusion == 1) | M.mm_tube_or_drain | M.t_ng_tube
M["spine"] = M.t_kyphosis | M.t_osteophyte | M.t_vert_fx
Nn = M[M.y == 0]
pref = M[M.eso_abd == "A 食道＋上腹部都有寫"].groupby("ab").y.mean()
Nn = Nn.assign(pref=Nn.ab.map(pref))
CAND = []


def cand(name, mask, note):
    D = Nn[mask]
    # expected hidden among them: excess of reference rate over the observed rate of the same age bin / stratum cell
    cellobs = M.groupby(["eso_abd", "ab"]).y.mean()
    obs = D.apply(lambda r: cellobs.get((r.eso_abd, r.ab), np.nan), axis=1) if len(D) else pd.Series(dtype=float)
    # P(true | negative in cell) ≈ (pref - pobs) / (1 - pobs)
    ppv = ((D.pref - obs).clip(lower=0) / (1 - obs)).mean() if len(D) else np.nan
    # LR counterfactual: P(true | reported negative) ≈ (p_cf - p_fit) / (1 - p_fit)
    l2 = ((D.p_cf_L2 - D.p_fit_L2).clip(lower=0) / (1 - D.p_fit_L2)).mean() if len(D) else np.nan
    l3 = ((D.p_cf_L3 - D.p_fit_L3).clip(lower=0) / (1 - D.p_fit_L3)).mean() if len(D) else np.nan
    CAND.append({"候選定義": name, "陰性中人數": len(D), "不重複報告": D.text_id.nunique(), "不重複病人": D.patient_id.nunique(),
                 "年齡中位數": D.age.median(), "真疝氣比例 R1": ppv, "真疝氣比例 L2": l2, "真疝氣比例 L3": l3,
                 "估計真疝氣數 L2": l2 * len(D) if len(D) else 0, "說明": note})


low = M.eso_abd.loc[Nn.index].isin(["D 兩者都沒寫", "B 只寫食道"])
cand("P1 年齡≥60＋報告沒描述上腹部（B 或 D）", (Nn.age >= 60) & low, "醫師沒看／沒寫上腹部的高齡陰性；不需文字線索")
cand("P2 年齡≥60＋兩者都沒寫（D）", (Nn.age >= 60) & (Nn.eso_abd == "D 兩者都沒寫"), "最嚴：食道與上腹部都沒寫")
cand("P3 年齡≥60＋低通報寫法群（A s3 <0.7）＋短報告", (Nn.age >= 60) & Nn.style_grp.str.startswith("低通報") & (Nn.len3 == "短"),
     "寫法群＋長度，和 P1 部分重疊")
cand("P7 年齡≥60＋短報告（長度下三分位）", (Nn.age >= 60) & (Nn.len3 == "短"), "只靠報告長度")
cand("P8 年齡≥60＋短報告＋低通報寫法群", (Nn.age >= 60) & (Nn.len3 == "短") & Nn.style_grp.str.startswith("低通報"), "長度＋寫法群")
cand("P9 年齡≥60＋急性病況（肋膜積液／引流管／鼻胃管）", (Nn.age >= 60) & Nn.acute, "急重症報告常略過疝氣（MH OR 0.2–0.6）")
cand("P10 年齡≥60＋脊柱後凸／退化／壓迫骨折", (Nn.age >= 60) & Nn.spine, "臨床危險因子（MH OR 1.3–1.7），不是寫法")
cand("P11 年齡≥60＋沒提食道（不論上腹部）", (Nn.age >= 60) & ~Nn.m_eso, "疝氣句常取代食道套語，見報告說明")
if hits_ok:
    cand("P4 文字間接線索命中（A 部分 any_hiatal_cue，任何年齡）", Nn.hit_any.fillna(False).astype(bool), "另一 agent 的原文線索")
    cand("P4b 含背景線索（any_hiatal_or_context）", Nn.hit_ctx.fillna(False).astype(bool), "加其他橫膈疝氣／術後背景")
    cand("P5 文字線索命中＋年齡≥60", Nn.hit_any.fillna(False).astype(bool) & (Nn.age >= 60), "線索＋年齡")
    cand("P6 文字線索命中＋沒描述上腹部", Nn.hit_any.fillna(False).astype(bool) & low, "線索＋可信度低")
CAND = pd.DataFrame(CAND)


# ---------------- write text outputs
def f3(x):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.3f}" if abs(x) < 10 else f"{x:,.0f}")


def tbl(df, cols):
    L = [" | ".join(cols)]
    for _, r in df.iterrows():
        L.append(" | ".join(f3(r[c]) if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols))
    return "\n".join(L)


L = ["J_text C：漏標粗估（食道裂孔疝氣；只做統計，不改標籤、不寫標籤檔、不用模型分數）", ""]
L.append("方法：")
L.append("  1. 『格』＝年齡 10 歲層 × 報告寫法層。各格的預期陽性＝格內人數 × 參考層在同年齡層的陽性率。")
L.append("     漏標＝Σ max(0, 預期 − 觀察)。參考層陽性率高於某格時，差額視為『該格醫師沒寫』。")
L.append("  2. LR 反事實：y ~ 年齡層＋性別＋log(1＋其他 17 類陽性數)＋寫法變數；把每人的寫法變數改成最佳層，Σ(p_反事實 − p_擬合)。")
L.append("     加入『其他 17 類陽性數』是為了扣掉『報告長＝病人病多＝真的較常有疝氣』的混淆。")
L.append("假設（都未經影像驗證）：")
L.append("  (a) 同年齡層的真盛行率在各寫法層相同；寫法層之間的陽性率差全部來自『醫師寫不寫』。")
L.append("      若長報告的病人本來就較病（真盛行率較高），會高估漏標；LR 版有調整疾病負擔，可視為較保守的上限修正。")
L.append("  (b) 參考層本身沒有漏標。實際上參考層也會漏（小型滑動型常不寫），所以這是『相對於最好的寫法層』的下限。")
L.append("  (c) 年齡缺值者不計入格（少數）。同一報告的多個重建 volume 各算一次（volume 版）；不重複報告版另列。")
L.append("")
L.append(tbl(EST, ["範圍", "參考層", "參考層 n", "參考層陽性率", "全體觀察陽性", "預期陽性（年齡）", "粗估漏標（年齡，各格≥0）",
                  "粗估漏標（年齡×性別）", "陰性數"]))
L.append("")
L.append("各年齡層：A 層（食道＋上腹部都有寫）陽性率 vs 全體陽性率（train＋dev volume）")
for a in AL:
    D = M[M.ab == a]; A_ = D[D.eso_abd == "A 食道＋上腹部都有寫"]
    e = E1[E1.ab == a]
    L.append(f"  {a}: n {len(D)}, 全體 {D.y.mean():.3f}, A 層 {A_.y.mean():.3f}（n {len(A_)}）, R1 預期 {e.exp.sum():.0f}, 觀察 {int(D.y.sum())}, 粗估漏標 {e.miss.sum():.0f}")
L.append("")
L.append("對照 A_baseline 的 630–1,890：那是用 12 個 TF-IDF 寫法群 ×（年齡＋性別 LR 預期 × 1 或 × 1.57），只在 train。")
L.append("hidden_hi 在 s3_summary.csv 其實是 5,196（× 最高群 2.73 倍）；report.md 寫的 1,890 是 × 高通報群合併 1.57 倍。")
open(J + "/c_missing_estimate.txt", "w").write("\n".join(L) + "\n")
miss_txt = "\n".join(L)

R = ["J_text C 報告：v6 結構化欄位與報告寫法特徵（食道裂孔疝氣，只做統計）", ""]
R.append(f"範圍：split.csv train＋dev 共 {len(M)} 個 volume（{M.text_id.nunique()} 份報告、{M.patient_id.nunique()} 位病人）；陽性 {len(P)}、陰性 {len(N)}。")
R.append("陰性＝v6 status absent／unmentioned。test_locked 與官方 valid 沒讀。沒有用任何模型分數。")
R.append("寫法特徵一律在『刪掉含 hiat／hernia 的句子之後』的原文上算，避免陽性句子本身製造特徵。")
R.append("")
R.append("一、與疝氣相關的其他標籤／器材／術後／上腹部字眼（OR；MH＝10 歲年齡層 Mantel–Haenszel）")
R.append(tbl(OR, ["類別", "說明", "陽性中有", "陰性中有", "有此項者陽性率", "粗 OR", "年齡 MH OR", "MH 95% 下限", "MH 95% 上限"]))
R.append("")
R.append("二、陰性的『可信度』分層（陽性率高的層＝醫師常寫疝氣的層）")
for t in ["全部", "食道×上腹部", "報告長度三分位（去疝氣句字數）", "v6 完整度三分位（其他 17 類明確否認數）", "A_baseline 寫法群",
          "食道寫法", "臨床背景", "單一上腹部器官（去疝氣句）", "食道×上腹部×長度", "年齡層", "年齡×長度", "食道×上腹部×年齡"]:
    R.append(f"[{t}]")
    cols = ["分層", "n", "陽性", "陰性", "陽性率", "年齡標準化陽性率", "年齡中位數", "佔全部陰性", "陰性中_年齡≥60"]
    if hits_ok:
        cols += ["陰性文字線索命中率", "陰性文字線索命中數", "陰性含背景線索命中數"]
    R.append(tbl(ST[ST["表"] == t], cols))
    R.append("")
R.append(f"長度三分位切點（去疝氣句字數）：{q[0]:.0f}、{q[1]:.0f}；完整度三分位切點（其他 17 類 absent 數）：{qa[0]:.0f}、{qa[1]:.0f}")
R.append("")
R.append("三、年齡與漏標粗估")
R.append(miss_txt)
R.append("")
R.append("四、文字線索（J_text/a_case_flags.csv 的 any_hiatal_cue／any_hiatal_or_context；陽性命中率幾乎全來自 5a 疝氣字樣本身）")
R.append("已併入，各層命中率見第二節。" if hits_ok else "完成時 a_hits.csv 尚未出現；j_c_strata.py 已寫好合併程式，檔案出現後重跑即可。")
R.append("")
R.append("五、『可能』類候選定義（只算人數；沒有寫成標籤）")
R.append("真疝氣比例 R1＝(A 層同年齡陽性率 − 該格觀察陽性率)／(1 − 該格觀察陽性率)；L2／L3＝每人 (p_反事實 − p_擬合)／(1 − p_擬合) 的平均。")
R.append("都是『相對於最好寫法層』的推估，不是影像確認；L3 以最高通報群為參考，是上限。")
R.append(tbl(CAND, ["候選定義", "陰性中人數", "不重複報告", "不重複病人", "年齡中位數", "真疝氣比例 R1", "真疝氣比例 L2", "真疝氣比例 L3", "估計真疝氣數 L2", "說明"]))
open(J + "/c_report.txt", "w").write("\n".join(R) + "\n")
print("\n".join(R))
print("DONE strata")
