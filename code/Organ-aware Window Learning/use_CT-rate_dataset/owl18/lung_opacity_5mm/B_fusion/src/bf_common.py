"""肺浸潤（lung_opacity）5 mm agent B：既有 5 mm 特徵能否在現行 5 mm 最佳分數 s5 之外加訊號。共用：路徑、薄切防護、master、評估函式。
純 5 mm 規則（CT-RATE）：薄切只允許用來產生模擬 5 mm 影像（all5mm a5_prep boxcar）。本資料夾只讀：
  - redo5mm/atelectasis/opt6_5mm/final（純 5 mm opt6 final，s5 與其他 17 類分數）
  - mosaic_5mm/C_existing_feats/work（無標籤、已對齊 23,868 列的純 5 mm 特徵矩陣，血統見 report）
  - emphysema_5mm/B_quant/work/hist（eq5_extract：vol5 影像＋5 mm TS mask 的 HU 直方圖）
  - 報告衍生標籤 labels_disease18.csv、v6 原始答案（只取 train／dev text_id 的 lung_opacity detail.pattern）
不讀薄切影像／mask／ft_cache／薄切 OWL、RADAR、opt6 v6、舊 lung_opacity_analysis、test_locked、官方 valid（audit hook 擋）。"""
import os, sys, re, json
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
B = O + "/lung_opacity_5mm/B_fusion"
W = B + "/work"; T = B + "/tables"; MOD = B + "/models"
FIND = "lung_opacity"
LAB = O + "/labels_disease18.csv"
SPLIT = O + "/split.csv"
S5_DIR = O + "/redo5mm/atelectasis/opt6_5mm/final"
MC = O + "/mosaic_5mm/C_existing_feats/work"
HIST = O + "/emphysema_5mm/B_quant/work/hist"
V6 = "/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl"
LOCK = O + "/hdd.lock"

FORBID = ("/CTDATA", "/owl18/masks/", "ft_cache", "crop_int16", "valid_fixed", "test_locked", "/masks_thin", "nodule_feats",
          "mosaic_attenuation_analysis", "/owl18/owl_probe", "/owl18/radar_probe", "/owl18/opt6/", "out_thin", "thinhw", "airway_emb_5mm",
          "pbt_wall5", "nodule_enc", "emb_thin", "seg_thin", "/deprecated/", "fibrosis_analysis/work", "septal_thickening_analysis/work",
          "lung_opacity_analysis", "repro_thin", "runs_thin", "/owl18/emb/", "/owl18/patches", "quant_raw.pkl", "airway_5mm_restack")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if isinstance(p, str):
            for f in FORBID:
                if f in p:
                    raise PermissionError(f"lung_opacity B guard: forbidden path opened: {p}")
    sys.addaudithook(_audit)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


def v6_patterns(text_ids):
    need = set(text_ids); out = {}
    pat = re.compile(r'"text_id": "([0-9a-f]+)"')
    with open(V6) as fh:
        for line in fh:
            m = pat.search(line[:80])
            if not m or m.group(1) not in need:
                continue
            r = json.loads(line)
            if "train" not in r.get("split", ""):
                continue
            a = r["answer"].get(FIND, {})
            out[m.group(1)] = (a.get("status"), (a.get("detail") or {}).get("pattern"))
    return out


def load_master():
    sp = pd.read_csv(SPLIT, index_col="volume")
    sp = sp[sp.split.isin(["train", "dev"])]
    assert set(sp.official_split) == {"train"} and len(sp) == 23868
    lab = pd.read_csv(LAB, index_col="volume").reindex(sp.index)
    M = pd.DataFrame({"split": sp.split, "fold": sp.fold.where(sp.split == "train", -1).astype(int), "patient": sp.patient_id,
                      "text_id": sp.text_id, "age": sp.age, "sex": sp.sex.map({"M": 1.0, "F": 0.0}),
                      "y": lab[FIND], "eff": lab["pleural_effusion"], "atel": lab["atelectasis"], "cons": lab["consolidation"]},
                     index=sp.index)
    pt = v6_patterns(M.text_id)
    M["v6_status"] = [pt.get(t, (None, None))[0] for t in M.text_id]
    M["pattern"] = [pt.get(t, (None, None))[1] for t in M.text_id]
    so = pd.read_csv(S5_DIR + "/scores_train_oof_prob.csv", index_col="volume")
    sd = pd.read_csv(S5_DIR + "/scores_dev_prob.csv", index_col="volume")
    tr = M.split == "train"
    assert set(so.index) == set(M.index[tr]) and set(sd.index) == set(M.index[~tr])
    S = pd.concat([so, sd]).reindex(M.index)
    M["s5"] = logit(S[FIND].values)
    S17 = pd.DataFrame(logit(S.drop(columns=[FIND]).values), index=M.index, columns=[c for c in S.columns if c != FIND])
    return M, S17


def wauc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & (w > 0)
    y, s, w = y[ok], s[ok], w[ok]
    pos = y == 1; neg = y == 0
    sn, wn = s[neg], w[neg]
    o = np.argsort(sn, kind="mergesort"); sn, wn = sn[o], wn[o]
    cw = np.concatenate([[0.0], np.cumsum(wn)])
    sp_, wp = s[pos], w[pos]
    lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
    den = wp.sum() * cw[-1]
    return float((wp * (lo + 0.5 * (hi - lo))).sum() / den) if den > 0 else np.nan


def matched_wauc(y, s, g, tol=2, w=None):
    """年齡 ±tol 歲配對 AUROC（整數年齡、w=None 時等同 radar_probe.matched_auc）。"""
    y = np.asarray(y, float); s = np.asarray(s, float); g = np.asarray(g, float)
    if w is None:
        w = np.ones(len(y))
    ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(g) & (w > 0)
    y, s, g, w = y[ok], s[ok], g[ok].astype(np.int64), w[ok]
    neg = y == 0
    grp = {}
    for gv in np.unique(g[neg]):
        m = neg & (g == gv)
        sn, wn = s[m], w[m]
        o = np.argsort(sn, kind="mergesort")
        grp[gv] = (sn[o], np.concatenate([[0.0], np.cumsum(wn[o])]))
    num = den = 0.0
    pos = np.where(y == 1)[0]
    gp = g[pos]
    for gv in np.unique(gp):
        idx = pos[gp == gv]
        sp_, wp = s[idx], w[idx]
        for d in range(-tol, tol + 1):
            t = grp.get(gv + d)
            if t is None:
                continue
            sn, cw = t
            lo = cw[np.searchsorted(sn, sp_, "left")]; hi = cw[np.searchsorted(sn, sp_, "right")]
            num += (wp * (lo + 0.5 * (hi - lo))).sum(); den += wp.sum() * cw[-1]
    return num / den if den > 0 else np.nan


def boot_weights(patients, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(patients), return_inverse=True)
    ng = inv.max() + 1
    out = np.empty((n_boot, len(inv)), np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv]
    return out
