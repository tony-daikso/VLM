#!/usr/bin/env python3
"""食道裂孔疝氣 5 mm 重做 F：全景＋解剖標示＋局部放大 渲染器（純 5 mm 血統）。

輸入（只有這兩樣）：
  - all5mm vol5/<id>.npz|.nii.gz（a5_prep 模擬 5 mm boxcar slab），一律用 a5_prep.load_vol5 讀。
    CT-rate 有的直接讀 owl18/all5mm/vol5；Spark 那一半事先原檔複製到 F_audit/work/spark_vol5/（見下方 stage 指令），渲染完即刪。
  - 5 mm TS total --fast mask：owl18/all5mm/features/masks/<id>.nii.gz（a5_gpu 在 vol5 上跑的）。
不讀：ft_cache、ctrate_radar/masks、CTDATA 原始影像、舊 pano/img。只收 split_traindev.csv 的 train/dev id。
程式內 assert：vol5 sim T_mm == 5.0、vol5 與 mask 的 z 間距 == 5.0 mm、shape 相同、affine 差 < 1e-3、RAS 方向。

裂孔中心：5 mm mask 食道（label 15）最低兩片 slab 的質心（與 C_cnn/work/crops_meta.csv 的 cx/cy/anchor_slab 同定義，並交叉檢查）。
全景：axial＝整個切面；coronal／sagittal＝整個掃描 z 範圍（胸腔＋上腹）；三切面都通過裂孔中心；依實際 mm 比例顯示
（imshow extent 以 mm 為單位，z 一格 5 mm，不壓扁不拉長）。放射科慣例：axial／coronal 病人右側在畫面左側，sagittal 前方在左。
解剖標示：心臟 51、主動脈 52、胃 6、肝 5、肺 10–14、食道／疝囊 15 的輪廓＋中文大字。黃虛線框＝局部放大範圍（±75 mm），黃箭頭＝遠端食道／疝囊。
局部放大：同三切面 ±75 mm，上排原圖、下排加輪廓，軟組織窗 W400/L40。

用法（CT-rate，CPU，nice）：
  nice -n 10 python f_render.py render --ids ids.txt --workers 4          # -> pano/<id>_pano.png, local/<id>_local.png
  nice -n 10 python f_render.py teach --pos <id> --neg <id>               # -> teach.png
  nice -n 10 python f_render.py index --pos <id> --neg <id> --neg-median 272   # -> index.html from E_select/cases_all.csv
Spark 那一半先 stage（從 Mac 下指令；Spark 直接推到 CT-rate，不經 Mac 落地）：
  ssh sparks "cd ~/Desktop/Tony/all5mm && tar cf - vol5/<id>.npz ... | ssh daikso@192.168.0.189 'tar xf - -C <F_audit>/work/spark_vol5 --strip-components=1'"
"""
import argparse, io, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
HH = O + "/hiatal_hernia_5mm"
FA = HH + "/F_audit"
A5SRC = O + "/all5mm/src"
VOLDIRS = [O + "/all5mm/vol5", FA + "/work/spark_vol5"]
MASKS = O + "/all5mm/features/masks"
SPLIT = O + "/all5mm/lists/split_traindev.csv"
CROPS_META = HH + "/C_cnn/work/crops_meta.csv"
W, L = 400, 40                       # soft-tissue window
HALF = 75.0                          # local zoom half-size (mm)
ST = [("心臟", [51], "#ff5c5c"), ("主動脈", [52], "#ff9ff3"), ("胃", [6], "#3ddc84"), ("肝", [5], "#f0a35e"),
      ("肺", [10, 11, 12, 13, 14], "#74b9ff"), ("食道／疝囊", [15], "#00e5ff")]
YEL = "#ffd400"
G = {}


def _fonts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ["Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans CJK HK"]:
        if any(f == x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    return plt


def find_vol(cid):
    for d in VOLDIRS:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                return p
    return None


def load_case(cid):
    """-> A (X,Y,Z int16 HU), M (uint8 TS labels), spacing (px_x, px_y, dz), meta.  All asserts on 5 mm lineage."""
    import nibabel as nib
    if A5SRC not in sys.path:
        sys.path.insert(0, A5SRC)
    import a5_prep
    if "ok_ids" not in G:
        sp = pd.read_csv(SPLIT, usecols=["volume", "split"])
        G["ok_ids"] = set(sp.volume[sp.split.isin(["train", "dev"])])
    assert cid in G["ok_ids"], f"{cid} not train/dev"
    vp = find_vol(cid)
    assert vp is not None, f"no vol5 for {cid}"
    meta = {"volume": cid, "vol_path": vp}
    if vp.endswith(".npz"):
        z = np.load(vp)
        sim = json.loads(str(z["sim"]))
        assert abs(float(sim["T_mm"]) - 5.0) < 1e-6, f"sim T {sim['T_mm']}"
        meta["sim_T"] = float(sim["T_mm"])
    img = a5_prep.load_vol5(vp)
    A = np.asarray(img.dataobj).astype(np.int16)
    aff = np.asarray(img.affine, float)
    m = nib.load(os.path.join(MASKS, cid + ".nii.gz"))
    M = np.asarray(m.dataobj).astype(np.uint8)
    maff = np.asarray(m.affine, float)
    cl = np.sqrt((aff[:3, :3] ** 2).sum(0))
    mcl = np.sqrt((maff[:3, :3] ** 2).sum(0))
    assert abs(cl[2] - 5.0) < 1e-3, f"vol z spacing {cl[2]} != 5.0"
    assert abs(mcl[2] - 5.0) < 1e-3, f"mask z spacing {mcl[2]} != 5.0"
    assert A.shape == M.shape, f"shape {A.shape} vs {M.shape}"
    assert np.abs(aff - maff).max() < 1e-3, "vol/mask affine differ"
    assert aff[0, 0] > 0 and aff[1, 1] > 0 and aff[2, 2] > 0, "not RAS"
    meta.update(vol_dz=float(cl[2]), mask_dz=float(mcl[2]), px=float(cl[0]), shape="x".join(map(str, A.shape)))
    return A, M, (float(cl[0]), float(cl[1]), float(cl[2])), meta


def centre(M):
    """hiatus centre = centroid of esophagus (15) voxels in the lowest two 5 mm slabs (same as C crops_meta)."""
    e = np.where((M == 15).any((0, 1)))[0]
    if len(e):
        eb = int(e.min())
        xx, yy, zz = np.where(M[:, :, eb:eb + 2] == 15)
        return float(xx.mean()), float(yy.mean()), float(eb + zz.mean()), eb, "eso"
    s = np.where((M == 6).any((0, 1)))[0]
    if len(s):
        eb = int(s.max())
        xx, yy = np.where(M[:, :, eb] == 6)
        return float(xx.mean()), float(yy.mean()), float(eb), eb, "fb_sto"
    return (M.shape[0] - 1) / 2, (M.shape[1] - 1) / 2, (M.shape[2] - 1) / 2, M.shape[2] // 2, "fb_none"


def view(A, ax, cx, cy, cz, spc):
    """display-oriented 2-D slice + its mm extent + the centre in display mm.
    ax: anterior up, patient right on viewer left.  cor: superior up, right on left.  sag: superior up, anterior on left."""
    X, Y, Z = A.shape
    px, py, dz = spc
    xi, yi, zi = int(round(cx)), int(round(cy)), int(round(cz))
    if ax == "ax":
        s = A[:, :, zi].T[::-1, ::-1]; cw, rh = px, py
        pc, pr = (X - 1 - cx + .5) * px, (Y - 1 - cy + .5) * py
    elif ax == "cor":
        s = A[:, yi, :].T[::-1, ::-1]; cw, rh = px, dz
        pc, pr = (X - 1 - cx + .5) * px, (Z - 1 - cz + .5) * dz
    else:
        s = A[xi, :, :].T[::-1, ::-1]; cw, rh = py, dz
        pc, pr = (Y - 1 - cy + .5) * py, (Z - 1 - cz + .5) * dz
    return s, cw, rh, pc, pr


def wl(a, ax="ax"):
    """W400/L40; display-only light in-plane smoothing (axial σ 0.7 px; cor/sag σ 1.5 px along the in-plane axis only, none across the 5 mm slabs)."""
    from scipy.ndimage import gaussian_filter
    sig = (0.7, 0.7) if ax == "ax" else (0.0, 1.5)
    return np.clip((gaussian_filter(a.astype(np.float32), sig) - (L - W / 2)) / W, 0, 1)


def label_pos(m, cw, rh):
    """a point inside the largest 2-D component (closest to its median) for the text label, in display mm."""
    from scipy.ndimage import label as cc
    lab, n = cc(m)
    if n == 0:
        return None
    sz = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sz)) + 1
    if sz[k - 1] * cw * rh < 150:          # < 1.5 cm^2 in this view: too small to label
        return None
    rr, cc_ = np.where(lab == k)
    i = np.argmin((rr - np.median(rr)) ** 2 + (cc_ - np.median(cc_)) ** 2)
    return (cc_[i] + .5) * cw, (rr[i] + .5) * rh


def draw(a, A, M, ax, c, spc, title, fs=15, box=True, arrow=True, contours=True, labels=True, zoom=False, lw=1.4):
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle
    TXT = [pe.withStroke(linewidth=3.5, foreground="black")]
    cx, cy, cz = c
    s, cw, rh, pc, pr = view(A, ax, cx, cy, cz, spc)
    R, C = s.shape
    Wd, Hd = C * cw, R * rh
    a.imshow(wl(s, ax), cmap="gray", vmin=0, vmax=1, interpolation="bilinear", extent=(0, Wd, Hd, 0))
    a.set_facecolor("black")
    a.set_xticks([]); a.set_yticks([])
    for sp_ in a.spines.values():
        sp_.set_visible(False)
    if contours:
        lab, _, _, _, _ = view(M, ax, cx, cy, cz, spc)
        xs, ys = (np.arange(C) + .5) * cw, (np.arange(R) + .5) * rh
        for nm, ids, col in ST:
            m = np.isin(lab, ids)
            if not m.any():
                continue
            a.contour(xs, ys, m.astype(np.float32), levels=[.5], colors=col,
                      linewidths=(lw * .6 if nm == "肺" else lw * (1.3 if nm == "食道／疝囊" else 1.0)))
            if labels and nm != "食道／疝囊":
                p = label_pos(m, cw, rh)
                if p is not None and (not zoom or (abs(p[0] - pc) < HALF * .85 and abs(p[1] - pr) < HALF * .85)):
                    a.text(p[0], p[1], nm, color=col, fontsize=fs, ha="center", va="center", path_effects=TXT, weight="bold")
    if box:
        a.add_patch(Rectangle((pc - HALF, pr - HALF), 2 * HALF, 2 * HALF, fill=False, ec=YEL, lw=2.0, ls="--"))
    if arrow:
        if zoom:                                                # short arrow from above, label centred (stays inside the panel)
            tx, ty, ha = pc + .2 * HALF, pr - .72 * HALF, "center"
        else:
            d = 1.25 * HALF
            dx = d if pc < Wd * .6 else -d                      # tail toward the side with more room
            tx, ty, ha = pc + dx, pr - .8 * d, ("left" if dx > 0 else "right")
        a.annotate("食道／疝囊", xy=(pc, pr), xytext=(tx, ty), color="#00e5ff", fontsize=fs, weight="bold",
                   path_effects=TXT, ha=ha, va="center",
                   arrowprops=dict(arrowstyle="-|>", color=YEL, lw=2.4, mutation_scale=18, shrinkA=2, shrinkB=3))
    if zoom:
        a.set_xlim(pc - HALF, pc + HALF); a.set_ylim(pr + HALF, pr - HALF)
    else:
        a.set_xlim(0, Wd); a.set_ylim(Hd, 0)
    a.set_title(title, color="white", fontsize=fs - 2)
    return Wd, Hd


def save_png(fig, path, dpi):
    """8-bit PNG with a FIXED palette (annotation colours kept exact + gray ramp), keeps the page small."""
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, facecolor=fig.get_facecolor(), format="png")
    buf.seek(0)
    if "pal" not in G:
        cols = [c for _, _, c in ST] + [YEL, "#dddddd"]
        rgb = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in cols]
        for c in cols:                              # half-blend with black/gray for antialiased edges
            r = tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
            rgb += [tuple(int(v * f) for v in r) for f in (.45, .7)]
        ng = 256 - len(rgb)
        rgb += [(int(round(v)),) * 3 for v in np.linspace(0, 255, ng)]
        p = Image.new("P", (1, 1)); p.putpalette([v for t in rgb for v in t])
        G["pal"] = p
    im = Image.open(buf).convert("RGB").quantize(palette=G["pal"], dither=Image.Dither.NONE)
    im.save(path, optimize=True)


VIEWS = [("ax", "橫切面 axial（由腳往頭看）"), ("cor", "冠狀切面 coronal（正面）"), ("sag", "矢狀切面 sagittal（側面，前方在左）")]


def render_one(cid, force=False):
    plt = _fonts()
    fp, fl = f"{FA}/pano/{cid}_pano.png", f"{FA}/local/{cid}_local.png"
    if not force and os.path.exists(fp) and os.path.exists(fl):
        return {"volume": cid, "ok": True, "skipped": True}
    try:
        A, M, spc, meta = load_case(cid)
        cx, cy, cz, eb, flag = centre(M)
        meta.update(cx=cx, cy=cy, cz=cz, anchor_slab=eb, flag=flag)
        if "cm" in G and cid in G["cm"].index:
            r = G["cm"].loc[cid]
            meta["d_crop_px"] = float(np.hypot(r.cx - cx, r.cy - cy)); meta["d_crop_slab"] = int(r.anchor_slab) - eb
        c = (cx, cy, cz)
        X, Y, Z = A.shape
        ws = [X * spc[0], X * spc[0], Y * spc[1]]
        hs = [Y * spc[1], Z * spc[2], Z * spc[2]]
        Hm = max(hs)
        wid = 15.0
        fig, axs = plt.subplots(1, 3, figsize=(wid, wid * Hm / sum(ws) + 1.0), facecolor="black",
                                gridspec_kw=dict(width_ratios=ws, wspace=.03))
        for a, (v, t) in zip(axs, VIEWS):
            draw(a, A, M, v, c, spc, t, fs=16)
        fig.text(.01, .012, "黃虛線框＝右側局部放大範圍（±75 mm）；黃箭頭＝遠端食道／疝囊；藍綠輪廓＝TS 標的食道（疝囊常被標成食道）。"
                            "5 mm 影像：coronal／sagittal 依實際比例顯示，上下方向每格 5 mm，看起來較粗。", color="#dddddd", fontsize=10)
        fig.subplots_adjust(left=.005, right=.995, top=1 - .45 / fig.get_figheight(), bottom=.5 / fig.get_figheight())
        save_png(fig, fp, 72)
        plt.close(fig)
        fig, axs = plt.subplots(2, 3, figsize=(9, 6.6), facecolor="black", gridspec_kw=dict(wspace=.03, hspace=.1))
        for j, (v, t) in enumerate(VIEWS):
            draw(axs[0, j], A, M, v, c, spc, t.split("（")[0], fs=12, box=False, arrow=False, contours=False, zoom=True)
            draw(axs[1, j], A, M, v, c, spc, "加輪廓", fs=12, box=False, arrow=True, contours=True, zoom=True, lw=1.2)
        fig.text(.01, .01, "局部放大 ±75 mm，軟組織窗 W400/L40；上排原圖、下排加 5 mm TS 輪廓；顯示時只在切面內輕微平滑。", color="#dddddd", fontsize=9)
        fig.subplots_adjust(left=.005, right=.995, top=.95, bottom=.04)
        save_png(fig, fl, 80)
        plt.close(fig)
        meta["ok"] = True
        return meta
    except Exception as ex:  # noqa: BLE001
        import traceback
        return {"volume": cid, "ok": False, "err": repr(ex)[:300], "tb": traceback.format_exc()[-600:]}


def _init():
    try:
        os.nice(0)
    except Exception:
        pass
    if os.path.exists(CROPS_META):
        G["cm"] = pd.read_csv(CROPS_META, usecols=["volume", "cx", "cy", "anchor_slab"]).set_index("volume")


def teach(pos, neg, out=FA + "/teach.png"):
    plt = _fonts()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 13), facecolor="black", gridspec_kw=dict(wspace=.04, hspace=.08))
    for j, (cid, nm) in enumerate([(neg, "正常"), (pos, "食道裂孔疝氣")]):
        A, M, spc, _ = load_case(cid)
        cx, cy, cz, _, _ = centre(M)
        draw(axs[0, j], A, M, "cor", (cx, cy, cz), spc, f"{nm}：冠狀切面（正面）", fs=17, box=False)
        draw(axs[1, j], A, M, "sag", (cx, cy, cz), spc, f"{nm}：矢狀切面（側面，前方在左）", fs=17, box=False)
    fig.text(.01, .008, "5 mm 影像：上下方向每格 5 mm，所以冠狀／矢狀切面看起來較粗；依實際 mm 比例顯示。", color="#dddddd", fontsize=11)
    fig.subplots_adjust(left=.005, right=.995, top=.97, bottom=.03)
    save_png(fig, out, 72)
    plt.close(fig)


GRULE = {
    "A": "報告寫有食道裂孔疝氣（v6 present）。大型／混合型（tier T1）取 5 mm CNN 最高的 4 例；滑動型或沒寫大小（T2）3 例、小型（T3）3 例，"
         "取 CNN 最接近該子群中位數的例子（代表「典型」，不是最好認的）。",
    "B": "報告否認的 9 例全部列出（明確否認 4 例、其他否認句 5 例；有幾句其實不是針對裂孔疝氣，原文照列）＋補 1 例：報告沒提、"
         "CNN 與 5 mm 截面積都在陰性後 30%、屬高通報寫法群（觀察／預期 ≥1.4）、≥50 歲、無鑑別字眼，隨機抽 1 例。",
    "C": "報告沒提；5 mm CNN OOF 與 5 mm 遠端食道最大截面積都在全部 train 陰性前 2%（181 例）；排除報告非否定句（同病人其他掃描也算）"
         "有食道腫瘤／增厚、術後、食道擴張、其他橫膈疝氣／抬高、管路 → 160 次掃描／153 位病人；依兩個百分位相加排序，每位病人一次，取前 18 例。"
         "只標「疑似漏標」，標籤沒有改。",
    "D": "報告陰性，但非否定句有其他可以解釋的發現；食道腫瘤／增厚、術後、食道擴張、其他橫膈疝氣／抬高、管路 5 類各取 CNN 最高 1 例。",
}
NEGT = {"absent_明確否認": "陰性：報告明確否認", "absent_其他否認句": "陰性：報告其他否認句", "unmentioned": "陰性：報告沒提"}
CSS = """:root{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#5f6670;--line:#e3e6eb;--A:#e6f4ea;--B:#e8f0ff;--C:#fff1e0;--D:#f3e8ff;--warn:#b45309}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#a0a8b3;--line:#2c3038;--A:#1d3326;--B:#1f2a40;--C:#3a2a1d;--D:#2e2240;--warn:#f5a524}}
:root[data-theme="dark"]{--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#a0a8b3;--line:#2c3038;--A:#1d3326;--B:#1f2a40;--C:#3a2a1d;--D:#2e2240;--warn:#f5a524}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"PingFang TC","Noto Sans TC",sans-serif}
.wrap{max-width:1500px;margin:0 auto;padding:16px} h1{font-size:22px;margin:8px 0} h2{font-size:19px;margin:28px 0 6px;padding:6px 10px;border-radius:8px}
.intro{color:var(--muted);font-size:14px} .intro li{margin:3px 0} .rule{font-size:14px;margin:4px 0 8px}
nav{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:8px;flex-wrap:wrap}
nav a{padding:3px 10px;border-radius:999px;border:1px solid var(--line);color:var(--fg);text-decoration:none;font-size:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:14px 0}
.imgs{display:grid;grid-template-columns:1.75fr 1fr;gap:10px;align-items:start}
@media (max-width:900px){.imgs{grid-template-columns:1fr}}
.imgs figure{margin:0} .imgs figcaption{font-size:12px;color:var(--muted)}
img{max-width:100%;height:auto;border-radius:6px;display:block;background:#000}
.hdr{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px} .hdr b{font-family:ui-monospace,Menlo,monospace}
.tag{font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--line)} .miss{border-color:var(--warn);color:var(--warn);font-weight:600}
table.k{border-collapse:collapse;font-size:13px;margin:6px 0;width:100%} table.k td{border-top:1px solid var(--line);padding:3px 6px;vertical-align:top}
.q{font-size:13px;margin:6px 0 0;padding-left:18px} .q li{margin:2px 0} .muted{color:var(--muted);font-size:13px}
.teach{background:var(--card);border:2px solid #ffd400;border-radius:12px;padding:14px;margin:14px 0}
.teach p{margin:4px 0} .teach img{max-width:900px;width:100%;margin:8px 0}
.gA{background:var(--A)} .gB{background:var(--B)} .gC{background:var(--C)} .gD{background:var(--D)}"""


def build_index(cases_csv, teach_pos, teach_neg, neg_median):
    import html
    d = pd.read_csv(cases_csv).sort_values(["group", "order"])
    E = lambda x: html.escape(str(x))
    f3 = lambda x: "–" if pd.isna(x) else f"{x:.3f}"
    pc = lambda x: "–" if pd.isna(x) else f"{x * 100:.1f}"
    out = ["<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>裂孔疝氣 5 mm 對照</title><style>" + CSS + "</style></head><body><div class='wrap'>",
           "<h1>食道裂孔疝氣：5 mm 影像對照頁（全景＋解剖標示）</h1>",
           "<section class='teach'><h2 style='margin:0 0 6px;padding:0'>先看這張：正常和疝氣差在哪</h2>",
           "<p>1. 正常時，<b>胃在橫膈下方</b>（腹腔、肝的左邊），<b>食道是一條細管</b>，沿著脊椎前方往下，穿過橫膈後才接上胃。</p>",
           "<p>2. 食道裂孔疝氣是<b>胃的一部分從橫膈的開口往上跑到胸腔</b>，位置在<b>心臟正後方、脊椎和主動脈前面</b>；影像上心臟後面會多出一團圓形軟組織，常帶氣泡或胃皺褶。</p>",
           "<p>3. 自動分割（TotalSegmentator）常把這團疝囊標成「食道」，所以藍綠色的食道輪廓在心臟後方變得又粗又圓，就是疝氣的線索；正常時它只是一個小圈。</p>",
           "<p>4. 本頁全部是 <b>5 mm 影像</b>（上下方向每格 5 mm），所以冠狀（coronal）和矢狀（sagittal）切面看起來會比較粗、邊緣呈階梯狀；圖都依實際 mm 比例顯示，沒有壓扁或拉長。</p>",
           f"<img src='teach.png' alt='左：正常；右：食道裂孔疝氣'><div class='muted'>左：真陰性（{E(teach_neg)}，報告寫食道胃交界位置正常）——食道在心臟後方只是細管，胃在橫膈下。"
           f"右：典型真陽性（{E(teach_pos)}，報告寫 large hiatal hernia）——心臟正後方、橫膈上方多出一大團圓形組織（藍綠輪廓、黃箭頭）。</div></section>",
           "<ul class='intro'>",
           "<li>影像：只用模擬 5 mm 影像（all5mm vol5，boxcar 5.0 mm，用 a5_prep.load_vol5 讀）＋在 5 mm 影像上跑的 TotalSegmentator mask；程式裡逐例 assert z 間距＝5.0 mm。沒有讀任何薄切 mask、ft_cache 或舊圖。</li>",
           "<li>每例左邊是全景：三個切面都通過裂孔中心（5 mm 食道 mask 最低兩片的質心）。黃虛線框＝右邊局部放大的範圍（±75 mm），黃箭頭＝遠端食道／疝囊。軟組織窗 W400/L40。axial／coronal 是放射科慣例：病人右側在畫面左側；sagittal 前方在左。</li>",
           f"<li>分數：CNN＝5 mm 裂孔局部 3D CNN 的 train 5-fold OOF；baseline＝5 mm stack（Platt）OOF。百分位都是對全部 train 陰性（18,471 例）。5 mm 遠端食道最大截面積：train 陰性中位數 {neg_median:.0f} mm²。</li>",
           "<li>只用 train；dev、官方 valid、test_locked 都沒開。標籤一律依 v6 報告標籤，沒有翻任何標籤；第 3 組只代表「疑似漏標」。</li></ul><nav>"]
    for g in "ABCD":
        sub = d[d.group == g]
        if len(sub):
            out.append(f"<a href='#g{g}'>{g}. {E(sub.group_name.iloc[0])}（{len(sub)}）</a>")
    out.append("</nav>")
    for g in "ABCD":
        sub = d[d.group == g]
        if not len(sub):
            continue
        out.append(f"<h2 id='g{g}' class='g{g}'>{g}. {E(sub.group_name.iloc[0])}（{len(sub)} 例）</h2><p class='rule'><b>挑選規則：</b>{GRULE.get(g, '')}</p>")
        for r in sub.itertuples():
            lab = "陽性（報告寫有疝氣）" if r.label == 1 else NEGT.get(r.neg_type, f"陰性（{r.neg_type}）")
            tags = f"<span class='tag g{g}'>{E(r.subgroup)}</span><span class='tag'>{E(lab)}</span>"
            if g == "C":
                tags += "<span class='tag miss'>疑似漏標</span>"
            if isinstance(r.dx, str) and r.dx:
                tags += f"<span class='tag'>鑑別：{E(r.dx_all if isinstance(r.dx_all, str) else r.dx)}</span>"
            if r.patient_other_scan_pos is True or str(r.patient_other_scan_pos) == "True":
                tags += "<span class='tag'>同病人另一次掃描是陽性</span>"
            qs = [q.strip() for q in str(r.report_quotes_en).split("||") if q.strip()] if isinstance(r.report_quotes_en, str) else []
            size = "" if not isinstance(r.sizeg, str) else f" · 大小 {E(r.sizeg)}"
            typ = "" if not isinstance(r.typeg, str) else f" · 型態 {E(r.typeg)}"
            age = "–" if pd.isna(r.age) else int(r.age)
            sex = {"M": "男", "F": "女"}.get(r.sex, "–")
            out.append(
                f"<section class='card' id='{E(r.case_id)}'><div class='hdr'><b>{E(r.case_id)}</b>{tags}</div>"
                f"<div class='imgs'><figure><img loading='lazy' src='pano/{E(r.case_id)}_pano.png' alt='{E(r.case_id)} 全景'>"
                "<figcaption>全景：黃框＝右圖範圍，黃箭頭＝遠端食道／疝囊</figcaption></figure>"
                f"<figure><img loading='lazy' src='local/{E(r.case_id)}_local.png' alt='{E(r.case_id)} 局部放大'>"
                "<figcaption>局部放大（±75 mm，W400/L40）：上排原圖、下排加輪廓</figcaption></figure></div>"
                "<table class='k'><tr>"
                f"<td>CNN OOF <b>{f3(r.cnn_oof)}</b>（陰性 {pc(r.cnn_pct_neg)} 百分位）</td><td>baseline <b>{f3(r.baseline_score)}</b></td></tr><tr>"
                f"<td>5 mm 遠端食道最大截面積 <b>{'–' if pd.isna(r.eso_distal_max_mm2) else f'{r.eso_distal_max_mm2:.0f}'} mm²</b>"
                f"（陰性中位數 {neg_median:.0f}；{pc(r.eso_pct_neg)} 百分位）</td>"
                f"<td>{age} 歲 · {sex} · fold {'–' if pd.isna(r.fold) else int(r.fold)}{size}{typ}"
                f" · 報告寫法群 {'–' if pd.isna(r.report_group) else int(r.report_group)}"
                f"（觀察／預期 {'–' if pd.isna(r.report_group_oe) else f'{r.report_group_oe:.2f}'}）</td></tr></table>"
                + ("<ul class='q'>" + "".join(f"<li>{E(q)}</li>" for q in qs[:10]) + "</ul>" if qs else
                   "<div class='muted'>報告中沒有任何與食道、胃、縱膈、橫膈相關的句子。</div>") + "</section>")
    out.append("</div></body></html>")
    open(FA + "/index.html", "w").write("\n".join(out))
    print("index written", len(d), "cases")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ix = sub.add_parser("index"); ix.add_argument("--cases", default=HH + "/E_select/cases_all.csv")
    ix.add_argument("--pos", required=True); ix.add_argument("--neg", required=True); ix.add_argument("--neg-median", type=float, required=True)
    r = sub.add_parser("render"); r.add_argument("--ids", required=True); r.add_argument("--workers", type=int, default=4)
    r.add_argument("--force", action="store_true"); r.add_argument("--log", default=FA + "/logs/render_meta.csv")
    t = sub.add_parser("teach"); t.add_argument("--pos", required=True); t.add_argument("--neg", required=True)
    a = ap.parse_args()
    os.makedirs(FA + "/pano", exist_ok=True); os.makedirs(FA + "/local", exist_ok=True); os.makedirs(FA + "/logs", exist_ok=True)
    if a.cmd == "teach":
        teach(a.pos, a.neg); print("teach done"); return
    if a.cmd == "index":
        build_index(a.cases, a.pos, a.neg, a.neg_median); return
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    from functools import partial
    with Pool(a.workers, initializer=_init) as p:
        res = p.map(partial(render_one, force=a.force), ids, chunksize=1)
    df = pd.DataFrame(res)
    if os.path.exists(a.log):
        old = pd.read_csv(a.log)
        df = pd.concat([old[~old.volume.isin(df.volume)], df[~df.get("skipped", pd.Series(False, index=df.index)).fillna(False).astype(bool)]])
    df.to_csv(a.log, index=False)
    bad = [x for x in res if not x.get("ok")]
    print("rendered", len(res) - len(bad), "/", len(res), "errors", [(b["volume"], b["err"]) for b in bad][:5])


if __name__ == "__main__":
    main()
