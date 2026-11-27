"""肺浸潤 (lung_opacity) E_MIL 共用：路徑、薄切防護、評估工具。

純 5 mm 規則（CT-RATE，硬規則）：
  影像 patch = bronchiectasis_mil5 全肺 patch（bx_extract.py）：all5mm vol5（det5mm thick_slab boxcar 模擬 5 mm，z=5.0 mm assert）
               + all5mm/features/masks（TS total 跑在 5 mm 影像上；Spark 的 bronchiectasis_mil5/masks5 為其 md5 相同副本）
               決定肺葉與 patch 中心（12 mm 全肺格點，每例 192 個 96×96×3 uint8，HU[-1024,200]）。
             + （輔助臂）septal_5mm/E_MIL/emb：fib5 胸膜下 patch 的凍結 embedding（同樣 vol5 + 5 mm mask）。
  encoder    = torchvision ImageNet ResNet18（sha256 f37072fd）；bronchiectasis_mil5/runs/full_c2 fold<k>/final（只在上述 5 mm patch 上訓練）；
               fib5/runs/full_c1_5mm（同上，經 septal E_MIL embedding）。
  標籤        = labels_disease18.csv lung_opacity（經 lung_opacity_5mm/A_labels/work/master5.pkl；uncertain = NaN），fold = split.csv。
  基準分數    = redo5mm/atelectasis/opt6_5mm/final（純 5 mm opt6 final，Platt），OOF .871 / dev .877。
禁止：ft_cache、owl18/masks、任何薄切 mask、舊 lung_opacity_analysis、A6000 備份 opt6 v6、fibrosis_mil（薄切位置）、test_locked、官方 valid。
"""
import os, sys
import numpy as np

HOME = os.path.expanduser("~")
E = HOME + "/Desktop/Tony/lung_opacity_5mm/E_MIL"           # Spark run dir
W, EMB, EMBF, MD, SC, T, LG = (E + s for s in ("/work", "/emb", "/emb_fib", "/models", "/scores", "/tables", "/logs"))
LABELS = W + "/labels_lo.csv"
PATCH_DIRS = [HOME + "/Desktop/Tony/bronchiectasis_mil5/work", W + "/bx_ct"]   # each has patches/ meta/
IMNET = HOME + "/Desktop/Tony/fib5/weights/resnet18-f37072fd.pth"
BXW = E + "/weights/bx_full_c2"

FORBID = ("/ft_cache", "/owl18/masks/", "masks_thin", "lung_opacity_analysis", "/fibrosis_mil/", "/fibrosis_mil_ts", "test_locked",
          "valid_fixed", "/CTDATA", "/opt6/final", "a6000_backup", "/thin")
WRITE_OK = (E, "/tmp", "/dev", "/proc")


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
                raise PermissionError(f"E_MIL guard: forbidden path opened: {p}")
        mode = args[1] if len(args) > 1 else "r"
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (isinstance(mode, int) and mode & (os.O_WRONLY | os.O_RDWR))
        if writing:
            ap = os.path.abspath(p)
            if ap.startswith(HOME + "/Desktop/Tony") and not ap.startswith(E) and "__pycache__" not in ap and "/.cache" not in ap:
                raise PermissionError(f"E_MIL guard: write outside E_MIL refused: {p}")
    sys.addaudithook(_audit)


def auroc(y, s, w=None):
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    w = np.ones_like(y) if w is None else np.asarray(w, float)[ok]
    if len(y) == 0 or y.min() == y.max():
        return np.nan
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    _, inv = np.unique(s, return_inverse=True)
    negw = np.bincount(inv, w * (1 - y)); posw = np.bincount(inv, w * y)
    below = np.cumsum(negw) - negw + .5 * negw
    return float((posw * below).sum() / (posw.sum() * negw.sum()))


def matched_auc(y, p, age, tol=2.0):
    y = np.asarray(y, float); p = np.asarray(p, float); age = np.asarray(age, float)
    ok = ~np.isnan(y) & ~np.isnan(age) & ~np.isnan(p)
    y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum()
        den += near.sum()
    return num / den if den else np.nan


def boot_counts(pid, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv = np.unique(np.asarray(pid), return_inverse=True)
    ng = inv.max() + 1
    return np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng)[inv] for _ in range(n_boot)]).astype(np.float32)


def boot_auc(y, s, W, chunk=200):
    """patient-bootstrap AUROC via row weights W (B,n)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s, W = y[ok], s[ok], W[:, ok]
    o = np.argsort(s, kind="mergesort"); s, y, W = s[o], y[o], W[:, o]
    starts = np.r_[0, np.where(np.diff(s) != 0)[0] + 1]
    out = []
    for i in range(0, W.shape[0], chunk):
        w = W[i:i + chunk].astype(np.float64)
        negw = np.add.reduceat(w * (1 - y), starts, axis=1); posw = np.add.reduceat(w * y, starts, axis=1)
        below = np.cumsum(negw, 1) - .5 * negw
        out.append((posw * below).sum(1) / (posw.sum(1) * negw.sum(1)))
    return np.concatenate(out)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if abs(x) < 1 else s
