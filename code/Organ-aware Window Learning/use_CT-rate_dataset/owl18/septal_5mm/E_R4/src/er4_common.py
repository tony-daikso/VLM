"""septal_5mm/E_R4 共用：路徑、純 5 mm 防護（讀＋寫）、標籤（標準 y3 與 G_noCOVID）、向量化 bootstrap AUROC。

R4 ＝ nodule3 的「只有 RADAR」堆疊（base_radar＋opt6_radar＋emb_radar，累積雙頭 logistic），改成純 5 mm 輸入：
  base_radar  all5mm/heads/U3_radar_base/out5mm/<5 個 RADAR base>（小葉間隔欄；另有 17 類交叉欄）
  opt6_radar  本目錄 opt6_radar/sep_rflat_lb_w0（opt6_u5.py rflat 頭，輸入 U5_opt6/data5mm/radar_traindev.h5＝all5mm/features/radar5.h5 子集）
  emb_radar   mosaic_5mm/C_existing_feats/work/E_radar.npy（radar5.h5 肺／氣管／全身）上的 A／B 二元 probe（本目錄訓練）
F4 再加 OWL 5 mm：U4_owl_probe/out5mm 3 個 base、opt6 mt11（U5_opt6/out5mm mt11_age*、redo5mm opt6_5mm/runs mt11_w0*）、
  E_owl.npy probe、8 base 的 17 類交叉分數。
規則：薄切／1.5 mm 衍生一律不開（guard 沿用 D3_main/src/d3_common.py FORBID，另加 U5_opt6/data/（薄切 radar h5）等）；
D3_fusion 只允許讀 work/pred_stack.pkl 與 tables/selection.json；寫入只允許在 E_R4/ 內。test_locked、官方 valid 從不開啟。"""
import os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
SEP = O + "/septal_5mm"
E = SEP + "/E_R4"
W, T, MD, SC_DIR, LOGD = E + "/work", E + "/tables", E + "/models", E + "/scores", E + "/logs"
LABELS = SEP + "/D3_main/labels_septal_3class.csv"
D3M_SCORES = SEP + "/D3_main/scores"
FUS_PRED = SEP + "/D3_fusion/work/pred_stack.pkl"
FUS_SEL = SEP + "/D3_fusion/tables/selection.json"
CMASTER = SEP + "/C_features/work/master.pkl"
BANNOT = SEP + "/B_labels/work/master_annot.pkl"
MC = O + "/mosaic_5mm/C_existing_feats/work"
A5H = O + "/all5mm/heads"
RADAR5 = {m: f"{A5H}/U3_radar_base/out5mm/{m}" for m in ("lin_gate", "mlp_gate", "shared_mlp", "organ_attn", "xgb")}
OWL5 = {e: f"{A5H}/U4_owl_probe/out5mm/v6/runs/{e}__sel__stdunit" for e in ("E0", "E2", "E3_late")}
OPT6_OWL = {**{n: f"{A5H}/U5_opt6/out5mm/{n}" for n in ("mt11_age", "mt11_age_s1", "mt11_age_s2")},
            **{n: f"{O}/redo5mm/atelectasis/opt6_5mm/runs/{n}" for n in ("mt11_w0", "mt11_w0_s1", "mt11_w0_s2")}}
OPT6_RADAR = {"sep_rflat_lb_w0": E + "/opt6_radar/sep_rflat_lb_w0"}
FIND = "interlobular_septal_thickening"

sys.path.insert(0, SEP + "/D3_main/src")
import d3_common  # noqa: E402  （只取 FORBID 清單；不呼叫其 guard）

_ALLOW_SIB = (FUS_PRED, FUS_SEL)
FORBID = tuple(f for f in d3_common.FORBID if f not in ("/septal_5mm/D3_fusion", "/septal_5mm/D3_greyvariants")) + (
    "/U5_opt6/data/", "emb_matrix_thin", "runs_thin", "/E_MIL", "/E_dethead", "/septal_5mm/D3_greyvariants")
WRITE_OK = (E, "/dev/shm", "/tmp")


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if not isinstance(p, str):
            return
        ap = os.path.abspath(p)
        if "/septal_5mm/D3_fusion" in ap and ap not in _ALLOW_SIB:
            raise PermissionError(f"E_R4 guard: D3_fusion path not on allow-list: {p}")
        for f in FORBID:
            if f in ap:
                raise PermissionError(f"E_R4 guard: forbidden path opened: {p}")
        mode = args[1] if len(args) > 1 else "r"
        wr = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
             (isinstance(mode, int) and mode & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
        if wr and not ap.startswith(WRITE_OK):
            raise PermissionError(f"E_R4 guard: write outside E_R4 refused: {p}")
    sys.addaudithook(_audit)


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ labels
# G_noCOVID：與 D3_greyvariants/src/gv_common.py（REASONS／VARIANTS／load_frame／variant_labels）逐字同義的重建；
# 因 guard 不開 D3_greyvariants，定義抄在這裡（灰區理由 D,E,I,F,L,K；COVID-only → 陰性；uncertain 遮罩）。
REASONS = {"D": "gz_瀰漫／融合／廣泛 GGO 或不透明", "E": "gz_肺水腫／鬱血／心衰竭", "C": "gz_COVID／病毒性／非典型肺炎",
           "I": "gz_間質／網狀（未提間隔）", "F": "gz_蜂巢／ILD／纖維化（非後遺症條索）", "L": "gz_淋巴管癌轉移", "K": "miss_loose"}
VARIANTS = {"G_full": "DECIFLK", "G_noCOVID": "DEIFLK"}


def variant_y3(vols, v):
    M = pd.read_pickle(CMASTER).reindex(vols)
    A = pd.read_pickle(BANNOT).reindex(vols)
    yb, ym = A.y.values, M.y.values
    assert np.array_equal(np.isnan(yb), np.isnan(ym)) and np.array_equal(yb[~np.isnan(yb)], ym[~np.isnan(ym)])
    N = M.y == 0
    g = np.zeros(len(vols), bool)
    for k in VARIANTS[v]:
        g |= (N & (A[REASONS[k]].fillna("") != "")).values
    return np.where(ym == 1, 2.0, np.where(g, 1.0, np.where(ym == 0, 0.0, np.nan)))


def load_frame():
    """train+dev 列（C_features master 順序）：split/fold/patient/age/sex/op、y3（標準）、y3_nc（G_noCOVID）。"""
    M = pd.read_pickle(CMASTER)
    vols = M.index.values
    L = pd.read_csv(LABELS, index_col="volume").reindex(vols)
    assert (L.split.values == M.split.values).all()
    assert (L.fold.values[M.split.values == "train"] == M.fold.values[M.split.values == "train"]).all()
    F = pd.DataFrame(index=vols)
    for c in ("split", "fold", "patient", "age", "sex"):
        F[c] = M[c].values
    F["y3"] = L.y3_int.replace(-1, np.nan).astype(float).values
    F["op"] = L.lung_opacity_v6.values
    F["y3_nc"] = variant_y3(vols, "G_noCOVID")
    gfull = variant_y3(vols, "G_full")
    ok = ~np.isnan(gfull) & ~np.isnan(F.y3.values)
    F.attrs["gfull_agree"] = f"{int((gfull[ok] == F.y3.values[ok]).sum())}/{int(ok.sum())}; NaN 一致 {bool((np.isnan(gfull) == np.isnan(F.y3.values)).all())}"
    return F


def read_run(d, vols, col=FIND):
    o = pd.read_csv(d + "/oof_scores.csv", index_col="volume")
    v = pd.read_csv(d + "/dev_scores.csv", index_col="volume")
    x = pd.concat([o.drop(columns=["fold"], errors="ignore"), v])
    assert not x.index.duplicated().any()
    x = x.reindex(vols)
    return x if col is None else x[col].values.astype(float), o


# ------------------------------------------------------------------ 3-class helpers
def cum_to3(pa, pb):
    P = np.stack([1 - pa, np.maximum(pa - pb, 0), pb], 1)
    return P / P.sum(1, keepdims=True).clip(1e-9)


def scores3(P):
    lp = np.log(np.clip(P, 1e-12, 1.0))
    return {"pn": lp[:, 2] - lp[:, 0], "pg": lp[:, 2] - lp[:, 1], "gn": lp[:, 1] - lp[:, 0],
            "pr": lp[:, 2] - np.log(np.clip(1 - P[:, 2], 1e-12, 1))}


def Z(P):
    lp = np.log(np.clip(P, 1e-9, 1.0))
    return np.c_[lp[:, 1] - lp[:, 0], lp[:, 2] - lp[:, 0]]


# ------------------------------------------------------------------ weighted AUROC, vectorised over bootstrap weights
def boot_weights(patients, n_boot=1000, seed=0):
    """與 C_features sc_common.boot_weights 相同（病人層級重抽）。"""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(patients), return_inverse=True)
    ng = inv.max() + 1
    out = np.empty((n_boot, len(inv)), np.float32)
    for b in range(n_boot):
        out[b] = np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv]
    return out


def _auc_parts(y, s, Wm):
    """y in {0,1}, s scores, Wm [B,n] weights (row 0 may be ones). returns numerator [B], denominator [B]."""
    o = np.argsort(s, kind="mergesort")
    s, y, Wm = s[o], y[o], Wm[:, o]
    _, start = np.unique(s, return_index=True)
    wp = np.add.reduceat(Wm * (y == 1), start, axis=1)
    wn = np.add.reduceat(Wm * (y == 0), start, axis=1)
    below = np.cumsum(wn, 1) - wn
    num = (wp * (below + 0.5 * wn)).sum(1)
    den = wp.sum(1) * wn.sum(1)
    return num, den


def auc_vec(y, s, Wm):
    ok = ~np.isnan(y) & ~np.isnan(s)
    num, den = _auc_parts(y[ok], s[ok], Wm[:, ok])
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def matched_vec(y, s, age, Wm, tol=2):
    """年齡 ±tol 歲配對 AUROC（整數年齡；Wm 全 1 時等同 sc_common.matched_wauc）。"""
    ok = ~np.isnan(y) & ~np.isnan(s) & ~np.isnan(age)
    y, s, g, Wm = y[ok], s[ok], age[ok].astype(np.int64), Wm[:, ok]
    num = np.zeros(Wm.shape[0]); den = np.zeros(Wm.shape[0])
    for a in np.unique(g[y == 1]):
        m = ((y == 1) & (g == a)) | ((y == 0) & (np.abs(g - a) <= tol))
        if not (m & (y == 0)).any():
            continue
        n_, d_ = _auc_parts(y[m], s[m], Wm[:, m])
        num += n_; den += d_
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
