"""纖維化後遺症 — are 'unmentioned' negatives truly silent?  Text-clue analysis (CPU only, no training).
Inputs (read-only):
  fibrosis_3class/labels_fib3_v1.csv                (fib3 / neg_type / grey_atel)
  fibrosis_analysis/work/master.pkl                 (train/dev rows only: official TRAIN report Findings+Impression,
                                                     v6 status of the other 17 findings)  -- official valid / test_locked never opened
  fibrosis_mil/runs/full_c1/stack_{oof,dev}.npz     (P = p0 陰性, p1 輕微, p2 明顯) ; M1 score = log(p2/p0)
Writes only to owl18/fibrosis_unmentioned_clues/{tables,work}."""
import re, sys, time
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
OUT = O + "/fibrosis_unmentioned_clues"
TB, WK = OUT + "/tables", OUT + "/work"
sys.path.insert(0, O + "/fibrosis_analysis/src")
from fa_common import auroc, ZH, LUNG10  # noqa: E402
T0 = time.time()
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
L = pd.read_csv(O + "/fibrosis_3class/labels_fib3_v1.csv", index_col="volume")
M = pd.read_pickle(O + "/fibrosis_analysis/work/master.pkl").reindex(L.index)
assert set(L.split) == {"train", "dev"}
S = {}
for sp, f in [("train", "stack_oof"), ("dev", "stack_dev")]:
    z = np.load(O + f"/fibrosis_mil/runs/full_c1/{f}.npz", allow_pickle=True)
    P = np.clip(z["P"], 1e-12, 1)
    S[sp] = pd.Series(np.log(P[:, 2]) - np.log(P[:, 0]), index=z["vol"])
L["score"] = pd.concat(S.values()).reindex(L.index)
L["cls"] = np.select([L.fib3 == 2, L.fib3 == 1, L.grey_atel, L.status_v6 == "uncertain",
                      (L.fib3 == 0) & L.neg_type.str.startswith("absent", na=False), (L.fib3 == 0) & (L.neg_type == "unmentioned")],
                     ["明顯纖維化", "輕微疤痕或條帶", "灰區（遮罩）", "v6 uncertain（遮罩）", "陰性：absent", "陰性：unmentioned"], "其他")
TXT = (M.findings.fillna("") + " " + M.impression.fillna("")).str.replace(r"\s+", " ", regex=True)

# M1 reproduction + 80%-sensitivity threshold (train OOF)
chk = {}
for sp in ["train", "dev"]:
    x = L[(L.split == sp) & L.score.notna() & L.fib3.isin([0, 2])]
    chk[sp] = (auroc((x.fib3 == 2).values, x.score.values), int((x.fib3 == 2).sum()), int((x.fib3 == 0).sum()))
T80 = float(np.quantile(L.score[(L.split == "train") & (L.fib3 == 2) & L.score.notna()], 0.20))
print("M1 check", chk, "t80", T80, flush=True)

# ------------------------------------------------------------------ clause splitting & negation
NEG_PRE = re.compile(r"\b(no|not|without|neither|nor|free of|absence of|ruled out|rule out|negative for|none)\b", re.I)
NEG_POST = re.compile(r"\b(not|none|absent|disappeared|resolved|no longer)\b", re.I)
CONTRAST = re.compile(r"\b(but|however|except|apart from|whereas|although|while)\b", re.I)


def clauses(t):
    out = []
    for s in re.split(r"(?<=[.;:])\s+|\s(?=\bbut\b|\bhowever\b|\bapart from\b|\bexcept\b)", t):
        s = s.strip()
        if s:
            out.append(s)
    return out


def negated(cl, a, b):
    pre = cl[:a]
    m = list(CONTRAST.finditer(pre))
    if m:
        pre = pre[m[-1].end():]
    return bool(NEG_PRE.search(pre)) or bool(NEG_POST.search(cl[b:])) or bool(re.search(r"\bno\b", cl[a:b], re.I))


LUNGCTX = r"(lung|lobe|lobar|pulmon|parenchym|segment|basal|basis|bases|lingul|apex|apical|subpleural|hemithora|bronch|interstiti|pleura)"
# ------------------------------------------------------------------ dictionary
# (key, 中文名, tier, regex, extra-filter)  tier: U = user-specified term rows; F1 strong fibrosis-adjacent;
#   F2 moderate fibrosis-adjacent; W weak/non-specific lung; D dense-base / other explanation; C control
# (key, 中文名, tier, regex, exclude-regex-on-clause, split_atel)
#   split_atel=True: hits whose clause also has an atelectasis word go to key+"_atel" (tier G = 灰區規則漏網的線狀／帶狀肺塌陷)
TERMS = [
    # --- user term rows
    ("u1_subpl_retic", "胸膜下網狀（subpleural reticulation）", "U1", r"subpleural\W+(?:\w+\W+){0,4}?reticul|reticul\w*\W+(?:\w+\W+){0,5}?subpleural", None, False),
    ("u1_retic", "網狀（reticular／reticulation，非 reticulonodular）", "U1", r"reticul(?!o-?nodul|onodul|arly nodul)", None, False),
    ("u1_reticnod", "網狀結節（reticulonodular，感染型）", "U1", r"reticulo-?nodul|reticularly nodul", None, False),
    ("u2_int_change", "間質變化（interstitial changes/pattern/signs/densities…）", "U2",
     r"interstiti\w*\W+(?:\w+\W+){0,2}?(?:change|finding|involvement|pattern|densit|opacit|marking|prominen|process|abnormal|sign|infiltrat|element|tissue)", r"edema", False),
    ("u2_ild", "間質性肺病／UIP／NSIP／間質纖維化字眼（ILD suggestion）", "U2",
     r"interstitial lung disease|interstitial pneumon|interstitial fibros|\buip\b|\bnsip\b|\bild\b", None, False),
    ("u2_ila", "ILA（interstitial lung abnormality）", "U2", r"interstitial lung abnormal|\bila\b", None, False),
    ("u2_int_thick", "間質增厚（interstitial thickening）", "U2", r"interstiti\w*\W+(?:\w+\W+){0,2}?thicken|thicken\w*\W+(?:\w+\W+){0,3}?interstiti|interstitium", r"edema", False),
    ("u2_int_edema", "間質性水腫（interstitial edema）", "U2", r"interstiti\w*\W+(?:\w+\W+){0,1}?(?:pulmonary )?edema", None, False),
    ("u2_int_any", "interstitial（任何）", "U2", r"interstiti", None, False),
    ("u3_lin_opac", "線狀陰影（linear opacity/density）", "U3",
     r"linear\W+(?:\w+\W+){0,2}?(?:opacit|densit|shadow|infiltrat|areas?\b|lesion|appearance|images?\b|consolid|change)", None, True),
    ("u3_fib_strand", "纖維性條索（fibrotic/fibrous strands/bands）", "U3",
     r"fibr\w*\W+(?:\w+\W+){0,1}?(?:strand|band|stripe|streak|string|trace|line)", None, False),
    ("u3_scar", "疤痕（scar/scarring/cicatricial）", "U3", r"\bscar|cicatri", None, False),
    ("u4_traction", "牽引性支氣管擴張（traction bronchiectasis）", "U4", r"traction\W+(?:\w+\W+){0,1}?bronch", None, False),
    ("u4_honeycomb", "蜂巢（honeycomb/honeycombing）", "U4", r"honeycomb", None, False),
    # --- strong fibrosis-adjacent (not user rows)
    ("f_fibro", "fibrotic／fibrosis 泛稱（排除非肺 fibro-）", "F1", r"fibro|fibrot",
     r"fibroaden|fibrous dysplas|fibroid|fibrocyst|fibrolipom|fibroma\b|fibromatos|fibrocartil|fibroglandular|fibrous cortical|fibroelastom|"
     r"elastofibro|myelofibro|cystic fibrosis|fibrocalcific ather|fibrous capsul|fibrothorax", False),
    ("f_sequel", "後遺症字眼（sequela，非鈣化）", "F1", r"sequel", r"calcif|calcific", False),
    ("f_sequel_calc", "鈣化後遺症（sequela calcific nodule/plaque）", "W", r"sequel", r"^(?!.*calcif)", False),
    ("f_distort", "架構扭曲／容積減少（distortion / volume loss / retraction）", "F1",
     r"architect\w*\W+(?:\w+\W+){0,1}?distort|structural distort|distortion|volume loss|loss of volume|volume reduction|decrease in volume|reduced volume|retraction", None, True),
    # --- moderate fibrosis-adjacent
    ("f_band", "條帶／條索（band/strand/stripe/streak）", "F2", r"\bbands?\b|band-like|band-shaped|strand|stripe|streak|striation", None, True),
    ("f_pleur_thick", "胸膜增厚／胸膜斑／肋膜實質", "F2",
     r"(?<!sub)pleura\w*\W+(?:\w+\W+){0,2}?thicken|thicken\w*\W+(?:\w+\W+){0,2}?(?<!sub)pleura|pleuroparenchym|pleuro-parenchym|parenchymal-pleural|apical cap|"
     r"pleural (?:plaque|retraction|recession)|plaque-like thicken", r"pericard", False),
    ("f_subpl_line", "胸膜下線／條帶／增厚（subpleural line/band/thickening）", "F2",
     r"subpleural\W+(?:\w+\W+){0,2}?(?:lines?\b|band|stria|streak|thicken|curvilinear|linear)|curvilinear", None, True),
    ("f_septal", "小葉間隔增厚（septal/interlobular）", "F2", r"septal|septa\b|interlobular",
     r"paraseptal|atrial septal|interatrial|ventricular septal|nasal sept|septum", False),
    # --- weak / non-specific lung
    ("w_ggo", "毛玻璃（ground glass）", "W", r"ground[- ]?glass|frosted glass|icy dens", None, False),
    ("w_bronchiect", "支氣管擴張（非牽引性）", "W", r"bronchiect", r"traction", False),
    ("w_emph", "肺氣腫／肺大泡（emphysema/bulla）", "W", r"emphysem|bulla|bullous|\bblebs?\b", None, False),
    ("w_chronic", "慢性肺部變化（chronic …）", "W", r"chronic\W+(?:\w+\W+){0,2}?(?:change|inflam|process|infect|finding|lung|pulmon|obstruct|parenchym|bronchit)", None, False),
    ("w_granul", "鈣化肉芽腫／鈣化結節（舊感染）", "W", r"granulom|calci\w*\W+(?:\w+\W+){0,1}?nodul", None, False),
    ("w_peribr", "支氣管壁增厚（peribronchial）", "W", r"peribronch|peribroch|bronchial wall\w*\W+(?:\w+\W+){0,1}?thicken|thicken\w*\W+(?:\w+\W+){0,3}?bronchial wall", None, False),
    ("w_mosaic", "馬賽克衰減", "W", r"mosaic", None, False),
    # --- dense-base / other explanations
    ("d_effusion", "肋膜積液（pleural effusion）", "D", r"effusion|hydrothora|pleural fluid", "PERICARD_ONLY", False),
    ("d_consol", "實質化（consolidation）", "D", r"consolid", None, False),
    ("d_atel", "肺塌陷（任何寫法）", "D", r"atelect|distelect|dystelect", None, False),
    ("d_hypovent", "換氣不足／依重力性密度（hypoventilation/dependent）", "D", r"hypoventil|dependent|gravit|posture", None, False),
    ("d_infilt", "浸潤／肺炎（infiltrate/pneumonia）", "D", r"infiltrat|pneumoni|pneumonic", None, False),
    ("d_edema", "肺水腫（edema）", "D", r"\bedema|oedema|congesti", None, False),
    ("d_opac", "非特異肺內密度／陰影（opacity/density）", "D", r"opacit|densit", r"(bone|fat|fluid|soft tissue|calcific|calcified|metallic|contrast)\W+(?:\w+\W+){0,1}densit", False),
    # --- control
    ("c_nodule", "結節（對照）", "C", r"nodul", None, False),
]
ATEL = re.compile(r"atelect|distelect|dystelect", re.I)
TERMS = TERMS + [(k + "_atel", zh + "＋肺塌陷字眼（灰區規則漏網）", "G", r, ex, False) for k, zh, t, r, ex, sa in TERMS if sa]
SPLIT = {k for k, *_, sa in TERMS if sa}
STRONG_LUNG = re.compile(r"lung|pulmon|pleura|hemithora|lingul|subpleural|interstiti|alveol|bronch|fissure|ground.?glass", re.I)
MOD_LUNG = re.compile(r"lobe|segment|basal|apical|apex|\bbases\b|parenchym|septa|zone", re.I)
EXTRA = re.compile(r"liver|hepat|kidney|renal|splen|pancrea|adrenal|abdom|perito|oment|mesenter|breast|\bbones?\b|vertebr|\bribs?\b|skin|subcutan|"
                   r"gallbladder|stomach|gastric|aort|coronary|humer|trache|thyroid|esophag|muscle|\bfat|bowel|colon|incision|operation site|vena cava|"
                   r"portal|biliar|choled|intestin|spinal|sternum|clavic|scapul|axilla", re.I)
TIER_ZH = {"G": "灰區規則漏網（線狀／帶狀＋肺塌陷字眼）", "U1": "使用者指定 1：網狀", "U2": "使用者指定 2：間質", "U3": "使用者指定 3：線狀／條索／疤痕", "U4": "使用者指定 4：牽引性支擴／蜂巢",
           "F1": "強：纖維化相鄰", "F2": "中：纖維化相鄰", "W": "弱／非特異肺部", "D": "其他解釋（緻密肺底等）", "C": "對照"}
CRX = [(k, zh, tier, re.compile(r, re.I), ex) for k, zh, tier, r, ex, sa in TERMS if tier != "G"]


def scan(t):
    """returns {key: (affirmed_clauses, negated_clauses)}, lung_normal_flag, lung_any_flag"""
    res = {}
    lung_norm = lung_any = False
    for cl in clauses(t):
        low = cl.lower()
        if re.search(LUNGCTX, low):
            lung_any = True
            if (NEG_PRE.search(low) or re.search(r"\b(normal|natural|clear|unremarkable|aerat)", low)) and re.search(
                    r"(lung|parenchym|lobe|pulmon)", low):
                lung_norm = True
        lung_ok = bool(STRONG_LUNG.search(low)) or (bool(MOD_LUNG.search(low)) and not EXTRA.search(low))
        atl = bool(ATEL.search(low))
        for k, zh, tier, rx, ex in CRX:
            if k != "d_effusion" and not lung_ok:
                continue
            for m in rx.finditer(cl):
                if ex == "PERICARD_ONLY":
                    if "pericard" in low and "pleura" not in low:
                        continue
                elif ex and re.search(ex, low):
                    continue
                kk = k + "_atel" if (k in SPLIT and atl) else k
                a, n = res.setdefault(kk, ([], []))
                (n if negated(cl, m.start(), m.end()) else a).append(cl)
                break
    return res, lung_norm, lung_any


rows = []
EX = {}
for v, t in TXT.items():
    r, ln, la = scan(t)
    d = {"volume": v, "lung_norm": ln, "lung_any": la}
    for k, *_ in TERMS:
        a, n = r.get(k, ([], []))
        d["A_" + k] = len(a) > 0
        d["N_" + k] = (len(n) > 0) & (len(a) == 0)
        if a:
            EX[(v, k)] = a
        elif n:
            EX[(v, k, "neg")] = n
    rows.append(d)
F = pd.DataFrame(rows).set_index("volume")
L = L.join(F)
print("scan done", round(time.time() - T0, 1), flush=True)

TIERS = ["U1", "U2", "U3", "U4", "F1", "F2", "G", "W", "D", "C"]
for tr in TIERS:
    L["T_" + tr] = L[[f"A_{k}" for k, _, t, *_ in TERMS if t == tr]].any(axis=1)
STRONG_K = ["u1_subpl_retic", "u1_retic", "u2_int_change", "u2_ild", "u2_ila", "u2_int_thick", "u4_traction", "u4_honeycomb",
            "f_fibro", "f_sequel", "f_distort", "u3_fib_strand", "u3_scar"]
MOD_K = ["u3_lin_opac", "f_band", "f_pleur_thick", "f_subpl_line", "f_septal"]
OTHER_K = [k for k, _, t, *_ in TERMS if t in ("G", "D")] + ["u2_int_edema"]
WEAK_K = [k for k, _, t, *_ in TERMS if t in ("W", "C")] + ["u1_reticnod"]
L["T_FIB"] = L[["A_" + k for k in STRONG_K]].any(axis=1)
L["T_FIBMOD"] = L[["A_" + k for k in MOD_K]].any(axis=1) & ~L.T_FIB
L["T_OTH"] = L[["A_" + k for k in OTHER_K]].any(axis=1)
L["T_WEAK"] = L[["A_" + k for k in WEAK_K]].any(axis=1)
L["T_ANYFIB"] = L.T_FIB | L.T_FIBMOD
v6lung = np.zeros(len(L), bool)
for f in LUNG10:
    v6lung |= (M["y_" + f] == 1).values
L["v6_lung_pos"] = v6lung
L["other_lung"] = L.v6_lung_pos | L.T_OTH | L.T_WEAK | L.T_ANYFIB
L["lung_cat"] = np.select(
    [L.T_FIB, L.T_FIBMOD, L.T_OTH, L.other_lung, L.lung_norm, L.lung_any],
    ["iii-a 強纖維化相鄰字眼", "iii-b 中度纖維化相鄰字眼（線狀／條帶／胸膜增厚／間隔）",
     "iii-c 無纖維化字眼，有其他解釋（積液／實質化／肺塌陷／浸潤／水腫／密度…）", "iii-d 只有其他肺部發現（毛玻璃以外：結節／肺氣腫／支擴…）",
     "i 肺描述為正常／無浸潤句", "ii-a 有肺語境但無正常句也無發現"], "ii 報告完全未談肺")
L.drop(columns=["findings", "impression"], errors="ignore").to_pickle(WK + "/clue_table.pkl")


# ------------------------------------------------------------------ stats helpers
def fmt(x, d=3):
    if x is None or not np.isfinite(x):
        return "–"
    s = f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s


def strat5(sp_pos, sp_neg):
    """age-stratified (5-yr bins) AUROC, weighted by min(n_pos, n_neg)."""
    a = pd.DataFrame({"y": np.r_[np.ones(len(sp_pos)), np.zeros(len(sp_neg))],
                      "s": np.r_[sp_pos.score.values, sp_neg.score.values],
                      "b": np.floor(np.r_[sp_pos.age.values, sp_neg.age.values] / 5)}).dropna()
    num = w = 0.0
    for _, g in a.groupby("b"):
        npos, nneg = int(g.y.sum()), int((1 - g.y).sum())
        if npos and nneg:
            ww = min(npos, nneg); num += auroc(g.y.values, g.s.values) * ww; w += ww
    return num / w if w else np.nan


def grp_stats(x, pos, base_n):
    x = x[x.score.notna()]
    if len(x) == 0:
        return dict(n=0)
    yy = np.r_[np.ones(len(pos)), np.zeros(len(x))]
    ss = np.r_[pos.score.values, x.score.values]
    return dict(n=len(x), share=len(x) / base_n if base_n else np.nan, age_med=x.age.median(),
                score_med=x.score.median(), fp80=(x.score >= T80).mean(),
                auc=auroc(yy, ss) if len(x) >= 5 else np.nan, auc_age5=strat5(pos, x) if len(x) >= 5 else np.nan)


def build(sp):
    X = L[L.split == sp]
    pos = X[(X.fib3 == 2) & X.score.notna()]
    U = X[X.cls == "陰性：unmentioned"]
    A = X[X.cls == "陰性：absent"]
    nU = int(U.score.notna().sum())
    ref = [("參照：明顯纖維化（陽性）", pos), ("參照：輕微疤痕或條帶", X[X.fib3 == 1]), ("參照：灰區（遮罩）", X[X.grey_atel]),
           ("參照：陰性 absent（全部）", A), ("參照：陰性 unmentioned（全部）", U)]
    out = []
    for nm, g in ref:
        out.append(dict(group=nm, tier="ref", **grp_stats(g, pos, nU)))
    for c in sorted(U.lung_cat.unique()):
        out.append(dict(group="肺描述類別：" + c, tier="cat", **grp_stats(U[U.lung_cat == c], pos, nU)))
    for nm, col in [("彙總：強纖維化相鄰（U1/U2/U4/F1，可能漏標）", "T_FIB"), ("彙總：中度纖維化相鄰（U3/F2，且無強字眼）", "T_FIBMOD"),
                    ("彙總：其他解釋 D/G（任何）", "T_OTH"), ("彙總：D/G 且無任何纖維化相鄰字眼", None),
                    ("彙總：完全無任何線索（含結節）", "SILENT")]:
        if col == "SILENT":
            m = ~U[[c for c in U.columns if c.startswith("T_")]].any(axis=1) & ~U.v6_lung_pos
        elif col is None:
            m = U.T_OTH & ~U.T_ANYFIB
        else:
            m = U[col]
        out.append(dict(group=nm, tier="agg", **grp_stats(U[m], pos, nU)))
    for k, zh, tier, *_ in TERMS:
        d = dict(group=zh, key=k, tier=tier, **grp_stats(U[U["A_" + k]], pos, nU))
        d["unm_negated_only"] = int(U["N_" + k].sum())
        d["absent_affirmed"] = int(A["A_" + k].sum()); d["absent_negated_only"] = int(A["N_" + k].sum())
        out.append(d)
    R = pd.DataFrame(out)
    R.insert(0, "split", sp)
    return R


R = pd.concat([build("train"), build("dev")])
R.to_csv(TB + "/clue_groups.csv", index=False)

# category table (train + dev)
cat = []
for sp in ["train", "dev"]:
    U = L[(L.split == sp) & (L.cls == "陰性：unmentioned")]
    for c, g in U.groupby("lung_cat"):
        cat.append(dict(split=sp, lung_cat=c, n=len(g), share=len(g) / len(U), age_med=g.age.median(),
                        score_med=g.score.median(), fp80=(g.score[g.score.notna()] >= T80).mean()))
pd.DataFrame(cat).to_csv(TB + "/lung_categories.csv", index=False)

# term x fib3 class crosstab (all train+dev, affirmed) : do these terms already push cases out of negatives?
xt = []
for k, zh, tier, *_ in TERMS:
    vc = L.loc[L["A_" + k], "cls"].value_counts()
    d = dict(key=k, term=zh, tier=tier, n_affirmed=int(L["A_" + k].sum()))
    for c in ["明顯纖維化", "輕微疤痕或條帶", "灰區（遮罩）", "v6 uncertain（遮罩）", "陰性：absent", "陰性：unmentioned", "其他"]:
        d[c] = int(vc.get(c, 0))
    d["share_still_negative"] = (d["陰性：absent"] + d["陰性：unmentioned"]) / max(d["n_affirmed"], 1)
    xt.append(d)
pd.DataFrame(xt).to_csv(TB + "/term_by_fib3_class.csv", index=False)

# enrichment among train unmentioned negatives: FP (score>=t80) vs TN
U = L[(L.split == "train") & (L.cls == "陰性：unmentioned") & L.score.notna()]
fp = U.score >= T80
en = []
for col, nm in [("T_FIB", "強纖維化相鄰"), ("T_FIBMOD", "中度纖維化相鄰"), ("T_WEAK", "弱／非特異"), ("T_OTH", "其他解釋 D/G"),
                ("v6_lung_pos", "v6 其他肺部疾病任一陽性")] + [("A_" + k, zh) for k, zh, *_ in TERMS]:
    en.append(dict(feature=nm, col=col, prev_FP=U.loc[fp, col].mean(), prev_TN=U.loc[~fp, col].mean(),
                   n_FP=int(U.loc[fp, col].sum()), n_TN=int(U.loc[~fp, col].sum())))
# age-adjusted: within 5-yr bins, FP prevalence ratio
pd.DataFrame(en).to_csv(TB + "/fp_enrichment_train.csv", index=False)

# OLS: score ~ 5-yr age bins + tier flags (train unmentioned negatives)
Xd = pd.get_dummies(np.floor(U.age / 5).astype("Int64").astype(str), prefix="age", drop_first=True).astype(float)
flags = ["T_FIB", "T_FIBMOD", "T_WEAK", "T_OTH"] + ["v6_lung_pos"]
Xm = np.c_[np.ones(len(U)), Xd.values, U[flags].astype(float).values]
beta, *_ = np.linalg.lstsq(Xm, U.score.values, rcond=None)
res = U.score.values - Xm @ beta
s2 = res @ res / (len(U) - Xm.shape[1]); cov = s2 * np.linalg.pinv(Xm.T @ Xm)
ols = pd.DataFrame({"term": flags, "coef": beta[-len(flags):], "se": np.sqrt(np.diag(cov))[-len(flags):]})
ols["sd_score_all_unm"] = U.score.std()
ols.to_csv(TB + "/ols_score_age_adjusted.csv", index=False)

# per-v6-other-disease prevalence among unmentioned negatives
vd = []
for sp in ["train", "dev"]:
    X = L[L.split == sp]
    for f in LUNG10:
        y = M.loc[X.index, "y_" + f]
        for c in ["陰性：unmentioned", "陰性：absent", "明顯纖維化"]:
            m = (X.cls == c).values
            vd.append(dict(split=sp, disease=ZH[f], cls=c, prev=float((y[m] == 1).mean())))
pd.DataFrame(vd).pivot_table(index=["split", "disease"], columns="cls", values="prev").reset_index().to_csv(TB + "/v6_other_lung_prev.csv", index=False)


# ------------------------------------------------------------------ examples / precision samples
def short(s, n=260):
    return s if len(s) <= n else s[:n] + "…"


smp = []
for k, zh, tier, *_ in TERMS:
    keys = [kk for kk in EX if kk[1] == k and len(kk) == 2 and L.at[kk[0], "cls"] == "陰性：unmentioned"]
    nkeys = [kk for kk in EX if kk[1] == k and len(kk) == 3 and L.at[kk[0], "cls"] == "陰性：unmentioned"]
    for lab, ks, nmax in [("affirmed", keys, 35), ("negated", nkeys, 10)]:
        for i in rng.permutation(len(ks))[:nmax]:
            kk = ks[i]
            smp.append(dict(key=k, tier=tier, kind=lab, volume=kk[0], split=L.at[kk[0], "split"], score=L.at[kk[0], "score"],
                            quote=short(EX[kk][0])))
pd.DataFrame(smp).to_csv(TB + "/precision_samples.csv", index=False)

# label-miss candidates: user terms 1, 2, 4 (all affirmed hits in unmentioned negatives)
lm = []
for k, zh, tier, *_ in TERMS:
    if tier not in ("U1", "U2", "U4") or k in ("u1_reticnod", "u2_int_edema", "u2_int_any"):
        continue
    keys = [kk for kk in EX if kk[1] == k and len(kk) == 2 and L.at[kk[0], "cls"] == "陰性：unmentioned"]
    for kk in keys:
        lm.append(dict(key=k, tier=tier, term=zh, volume=kk[0], split=L.at[kk[0], "split"], age=L.at[kk[0], "age"],
                       score=L.at[kk[0], "score"], fp80=bool(L.at[kk[0], "score"] >= T80), quote=short(" | ".join(EX[kk]), 400)))
pd.DataFrame(lm).sort_values(["key", "score"], ascending=[True, False]).to_csv(TB + "/label_miss_candidates.csv", index=False)

# top FPs: highest-scoring unmentioned negatives
top = L[(L.cls == "陰性：unmentioned") & L.score.notna()].sort_values("score", ascending=False).head(40)
tf = []
for v, r in top.iterrows():
    hits = [k for k, *_ in TERMS if r["A_" + k]]
    qs = []
    for k in hits:
        qs += EX[(v, k)][:1]
    qs = list(dict.fromkeys(qs))
    tf.append(dict(volume=v, split=r.split, age=r.age, score=r.score, lung_cat=r.lung_cat, clues=",".join(hits),
                   v6_lung=",".join(ZH[f] for f in LUNG10 if M.at[v, "y_" + f] == 1),
                   quotes=short(" | ".join(qs), 600), impression=short(str(M.at[v, "impression"]), 300)))
pd.DataFrame(tf).to_csv(TB + "/top_fp_unmentioned.csv", index=False)
pd.DataFrame({"key": [t[0] for t in TERMS], "zh": [t[1] for t in TERMS], "tier": [t[2] for t in TERMS],
              "regex": [t[3] for t in TERMS], "exclude": [t[4] for t in TERMS], "split_atel": [t[5] for t in TERMS]}).to_csv(TB + "/keyword_dictionary.csv", index=False)
pd.DataFrame([dict(split=k, M1=v[0], n_pos=v[1], n_neg=v[2]) for k, v in chk.items()] + [dict(split="t80", M1=T80)]).to_csv(TB + "/m1_check.csv", index=False)
print("done", round(time.time() - T0, 1), "s")
