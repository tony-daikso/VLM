"""septal_5mm/D3_greyvariants 共用：灰區定義敏感度分析（小葉間隔增厚 3 類：陽性／灰區／陰性）。
純 5 mm 規則（CT-RATE）：輸入只有 C_features/work/master.pkl 的 8 個純 5 mm base logit（OWL E0/E2/E3_late sel、RADAR 5 個，
all5mm U3/U4 out5mm，fold 已 assert 與 split.csv 相同）＋報告衍生標籤（B_labels、D3_main 標準標籤檔）。
不讀任何薄切產物；test_locked、官方 valid 不開啟。只寫在 D3_greyvariants/（D3_main、D3_fusion 寫入被 guard 擋）。"""
import os, sys
import numpy as np, pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
SEP = O + "/septal_5mm"
G = SEP + "/D3_greyvariants"
W, T, MOD, LOGD = G + "/work", G + "/tables", G + "/models", G + "/logs"
CMASTER = SEP + "/C_features/work/master.pkl"           # 純 5 mm base logit（sc_fit.py 產出）
BANNOT = SEP + "/B_labels/work/master_annot.pkl"        # 報告衍生標籤＋灰區旗標（無影像）
BMASTER = SEP + "/B_labels/work/master.pkl"             # 含 findings/impression 文字（audit 用，只取 train）
CANON = SEP + "/D3_main/labels_septal_3class.csv"
READY = SEP + "/D3_main/LABELS_READY"
BASES = ["owl_E0", "owl_E2", "owl_E3_late", "radar_lin_gate", "radar_mlp_gate", "radar_shared_mlp", "radar_organ_attn", "radar_xgb"]
sys.path.insert(0, SEP + "/C_features/src")
import sc_common as SC                                      # noqa: E402
from sc_common import wauc, matched_wauc, boot_weights     # noqa: E402,F401

FORBID = tuple(SC.FORBID) + ("airway_5mm_restack", "/owl18/opt6/", "opt6/v6", "/thin", "_thin", "septal_thickening_analysis",
                             "/ft_cache", "radar_probe", "owl_probe/full", "/owl18/masks")
NOWRITE = (SEP + "/D3_main", SEP + "/D3_fusion")

REASONS = {  # 代碼: (B_labels 欄位, 中文)
    "D": ("gz_瀰漫／融合／廣泛 GGO 或不透明", "瀰漫／融合不透明"),
    "E": ("gz_肺水腫／鬱血／心衰竭", "肺水腫／心衰竭"),
    "C": ("gz_COVID／病毒性／非典型肺炎", "COVID／病毒性肺炎"),
    "I": ("gz_間質／網狀（未提間隔）", "間質／網狀"),
    "F": ("gz_蜂巢／ILD／纖維化（非後遺症條索）", "蜂巢／ILD／纖維化"),
    "L": ("gz_淋巴管癌轉移", "淋巴管癌轉移"),
    "K": ("miss_loose", "漏標候選（Q3 關鍵字）"),
    "U": (None, "uncertain（報告不確定）"),
}
# 每個變體：哪些理由進灰區（其餘陰性理由→陰性）。K（漏標候選）是「間隔本身不確定」，所有變體都留灰區；
# uncertain（U）依標準檔（使用者 11-26）在所有變體一律遮罩（不進任何一類）。
VARIANTS = {
    "G_full": "DECIFLK",
    "G_noCOVID": "DEIFLK",
    "G_core": "DECK",
    "G_min": "DEK",
    "G_none": "K",           # 參照：幾乎等於現行二元（D0），只有 5 例漏標候選當灰區
}
VAR_ZH = {"G_full": "G_full（標準 D3：全部灰區＋漏標候選）", "G_noCOVID": "G_noCOVID（瀰漫＋水腫＋間質／ILD／淋巴管；COVID-only→陰性）",
          "G_core": "G_core（瀰漫＋水腫＋COVID）", "G_min": "G_min（瀰漫＋水腫）", "G_none": "G_none（參照：灰區只有漏標候選）"}


def install_guard():
    def _audit(ev, args):
        if ev != "open" or not args:
            return
        p = args[0]
        if isinstance(p, (bytes, os.PathLike)):
            p = os.fsdecode(p)
        if not isinstance(p, str):
            return
        for f in FORBID:
            if f in p:
                raise PermissionError(f"septal D3_greyvariants guard: forbidden path opened: {p}")
        mode = args[1] if len(args) > 1 else "r"
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            ap = os.path.abspath(p)
            for d in NOWRITE:
                if ap.startswith(d):
                    raise PermissionError(f"guard: write into sibling dir refused: {p}")
    sys.addaudithook(_audit)


def load_frame():
    """train+dev 列：8 base logit + 標籤 + 灰區理由旗標（每例 8 個 bool）。"""
    M = pd.read_pickle(CMASTER)
    A = pd.read_pickle(BANNOT).reindex(M.index)
    assert A.split.values.tolist() == M.split.values.tolist()
    yb = A.y.values; ym = M.y.values
    assert np.array_equal(np.isnan(yb), np.isnan(ym)) and np.array_equal(yb[~np.isnan(yb)], ym[~np.isnan(ym)]), "label mismatch B vs C"
    R = pd.DataFrame(index=M.index)
    N = M.y == 0
    for k, (col, _) in REASONS.items():
        if k == "U":
            R[k] = (A.status == "uncertain").values
        else:
            R[k] = (N & (A[col].fillna("") != "")).values
    assert not (R.U & M.y.notna()).any(), "uncertain should be y NaN"
    return M, R, A


def variant_labels(M, R, v):
    """0=陰性 1=灰區 2=陽性，NaN=遮罩（uncertain）。"""
    g = R[list(VARIANTS[v])].any(axis=1).values
    y3 = np.where(M.y.values == 1, 2.0, np.where(g, 1.0, np.where(M.y.values == 0, 0.0, np.nan)))
    return y3
