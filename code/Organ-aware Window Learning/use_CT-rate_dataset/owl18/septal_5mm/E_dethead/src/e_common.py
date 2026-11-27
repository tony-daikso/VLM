"""septal_5mm/E_dethead 共用：路徑、薄切防護、評估工具。
純 5 mm 規則（CT-RATE）：影像只讀 all5mm/vol5（a5_prep：raw -> canonical -> det5mm 5 mm boxcar，薄切只在該步用來產生模擬 5 mm），
mask 只讀 all5mm/features/masks（TotalSegmentator total fast 跑在 5 mm vol5 上；逐例 assert 同 shape、z=5 mm、affine 相同）。
防護清單 = D3_main/src/d3_common.py 的 FORBID（去掉 D3_fusion / D3_greyvariants 兩個「兄弟資料夾隔離」項目——本實驗要讀其分數做比較，
那兩處只含純 5 mm 分數），再加 sc_common / gv_common 的額外項。寫入只允許 E_dethead。"""
import os, sys
import numpy as np

O = os.environ.get("E_O", "/media/daikso/Tony/CT-rate/owl18")
SEP = O + "/septal_5mm"
E = SEP + "/E_dethead"
CROPS = E + "/work/crops"
A5 = os.environ.get("E_A5", O + "/all5mm")
VOL5 = A5 + "/vol5"
VOL_DIRS = os.environ.get("E_VOL_DIRS", VOL5).split(",")   # Spark: vol5_redo,vol5_rerun,vol5（逐例以 mask 幾何相符者為準）
MASK5 = os.environ.get("E_MASK5", A5 + "/features/masks")
LABELS = SEP + "/D3_main/labels_septal_3class.csv"
HDD_LOCK = os.environ.get("E_LOCK", O + "/hdd.lock")

sys.path.insert(0, os.environ.get("E_D3SRC", SEP + "/D3_main/src"))
import d3_common as D3C  # noqa: E402

FORBID = tuple(f for f in D3C.FORBID if f not in ("/septal_5mm/D3_greyvariants", "/septal_5mm/D3_fusion")) + (
    "/owl18/masks/", "quant_raw", "/thin", "_thin", "opt6/v6", "radar_probe", "owl_probe/full", "/ft_cache",
    "airway_emb_5mm", "airway_5mm_restack", "pbt_wall5", "septal_thickening_analysis", "/deprecated/", "q5p")
WRITE_OK = (E, HDD_LOCK, "/tmp", "/dev", "/proc", os.path.expanduser("~/.cache"))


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
                raise PermissionError(f"E_dethead guard: forbidden path opened: {p}")
        mode = args[1] if len(args) > 1 else "r"
        if isinstance(mode, str) and any(c in mode for c in "wax+") and p.startswith(("/media/", os.path.expanduser("~/Desktop/Tony"))):
            if not any(os.path.abspath(p).startswith(w) for w in WRITE_OK):
                raise PermissionError(f"E_dethead guard: write outside E_dethead refused: {p}")
    sys.addaudithook(_audit)


NEG, GREY, POS = 0, 1, 2
Y3MAP = {"neg": 0, "grey": 1, "pos": 2}


def lr(P, a, b, eps=1e-6):
    P = np.clip(P, eps, 1)
    return np.log(P[:, a]) - np.log(P[:, b])
