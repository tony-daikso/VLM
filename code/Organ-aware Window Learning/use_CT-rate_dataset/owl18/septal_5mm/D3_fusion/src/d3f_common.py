"""septal_5mm/D3_fusion 共用：三分類（陽性／灰區／陰性）標籤、路徑、3 類 head 工具。
沿用 C_features/src/sc_common.py（薄切路徑 guard、wauc、matched_wauc、boot_weights）。
純 5 mm 規則（CT-RATE）：只讀 C_features 已驗證的純 5 mm 特徵矩陣（mosaic_5mm/C_existing_feats/work）、
5 mm base OOF/dev 分數（C_features/work/master.pkl）、D3_main 三分類標籤（與其 B8 三分類分數，若存在）。
不讀 test_locked、官方 valid、任何薄切產物。不寫入 D3_main / D3_greyvariants。"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/septal_5mm/C_features/src")
import sc_common as SC
from sc_common import install_guard, logit, wauc, matched_wauc, boot_weights, O, MC

SEP = O + "/septal_5mm"
D = SEP + "/D3_fusion"
W = D + "/work"; T = D + "/tables"; MOD = D + "/models"
D3M = SEP + "/D3_main"
LAB3 = D3M + "/labels_septal_3class.csv"
CW = SEP + "/C_features/work"
OWL8 = ["owl_E0", "owl_E2", "owl_E3_late", "radar_lin_gate", "radar_mlp_gate", "radar_shared_mlp", "radar_organ_attn", "radar_xgb"]
NEG, GREY, POS = 0, 1, 2
_MAP = {"陰性": NEG, "灰區": GREY, "陽性": POS, "neg": NEG, "negative": NEG, "grey": GREY, "gray": GREY, "grey_zone": GREY,
        "pos": POS, "positive": POS, "0": NEG, "1": GREY, "2": POS}


def load_y3(vols):
    """回傳 y3（0 陰性、1 灰區、2 陽性、NaN＝排除），對齊 vols。欄位名稱自動偵測。"""
    L = pd.read_csv(LAB3)
    vc = "volume" if "volume" in L.columns else L.columns[0]
    L = L.set_index(vc)
    cand = [c for c in L.columns if c in ("y3", "label3", "class3", "label", "y", "cls", "class", "label_3class", "y_3class")]
    col = cand[0] if cand else None
    if col is None:
        raise RuntimeError(f"cannot detect 3-class column in {LAB3}: {L.columns.tolist()}")
    v = L[col].reindex(vols)

    def f(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip()
        if s.replace(".", "", 1).isdigit():
            s = str(int(float(s)))
        return _MAP.get(s, _MAP.get(s.lower(), np.nan))
    return v.map(f).astype(float).values, col


def load_master():
    M = pd.read_pickle(CW + "/master.pkl")
    mm = pd.read_pickle(MC + "/master.pkl")
    assert (mm.index.values == M.index.values).all()
    y3, col = load_y3(M.index.values)
    M["y3"] = y3
    return M, col


def lr3(P, a, b, eps=1e-6):
    """log(P_a / P_b)"""
    P = np.clip(P, eps, 1)
    return np.log(P[:, a]) - np.log(P[:, b])


def auc_pn(y3, s, mask):
    """陽性 vs 陰性（灰區排除）"""
    m = mask & np.isin(y3, [NEG, POS]) & ~np.isnan(s)
    return wauc((y3[m] == POS).astype(float), s[m])


def auc_pg(y3, s, mask):
    """陽性 vs 灰區"""
    m = mask & np.isin(y3, [GREY, POS]) & ~np.isnan(s)
    return wauc((y3[m] == POS).astype(float), s[m])
