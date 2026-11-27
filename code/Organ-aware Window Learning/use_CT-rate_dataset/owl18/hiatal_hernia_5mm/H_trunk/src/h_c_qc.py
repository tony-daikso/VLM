#!/usr/bin/env python3
"""H_trunk agent C: visual QC of the trunk_cavities chest/abdomen junction on SIMULATED 5 mm images.
Per selected case: coronal + sagittal slice through the lowest oesophagus slab centroid, 5 mm vol5 image (abdominal
window W400 L40, loaded with all5mm a5_prep.load_vol5), overlays: stomach / oesophagus contours (TS total 5 mm mask),
thoracic (thoracic+pericardium+mediastinum) and abdominal cavity tint, column junction line (solid = direct column,
dotted = EDT-filled), smoothed junction (dashed).  qc/index.html groups: pos / neg / suspect samples, the 10 negatives with
the highest stomach-in-thorax fraction and the 10 positives with the lowest.
usage: h_c_qc.py --feats CSV --pilot CSV --trunk DIR --total DIR --img DIR[,DIR] --out QCDIR [--n 12] [--list-only IDS_OUT]"""
import argparse, html, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/all5mm/src")
from h_c_feat import labmaps, load_pair, junction, load_img

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
GN = {"pos": "陽性", "neg": "陰性", "suspect": "suspect"}


def select(D, n):
    rng = np.random.default_rng(0)
    sec = []
    for g in ("pos", "neg", "suspect"):
        X = D[D.group == g]
        if g == "pos":     # spread over subgroups
            ids = []
            for sg, Y in X.groupby("subgroup"):
                k = max(1, int(round(n * len(Y) / len(X))))
                ids += list(rng.permutation(Y.index.values)[:k])
            ids = ids[:n]
        else:
            ids = list(rng.permutation(X.index.values)[:n])
        sec.append((f"{GN[g]}（隨機 {len(ids)} 例）", ids))
    N = D[(D.group == "neg") & D.sto_in_thorU_frac.notna()].sort_values(["sto_in_thorU_frac", "sto_above_Js_ml", "eso_bot_rel_junc_mm"], ascending=False)
    sec.append(("胃在胸腔比例最高的陰性 10 例", list(N.index[:10])))
    Pz = D[(D.group == "pos") & D.sto_in_thorU_frac.notna()].sort_values(["sto_in_thorU_frac", "sto_above_Js_ml", "eso_bot_rel_junc_mm"])
    sec.append(("胃在胸腔比例最低的陽性 10 例", list(Pz.index[:10])))
    return sec


def find_img(dirs, cid):
    for d in dirs:
        for ext in (".npz", ".nii.gz"):
            p = os.path.join(d, cid + ext)
            if os.path.exists(p):
                return p
    return None


def render(cid, row, a, tc, tt, out_png):
    import nibabel as nib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fp = font_manager.FontProperties(fname=FONT)
    L = load_pair(cid, a.trunk, a.total, tc)
    if L is None:
        return "missing mask"
    T, M, M_img, _, _ = L
    I = load_img(a.img, cid, M_img)
    if I is None:
        return "missing image"
    sp = np.sqrt((M_img.affine[:3, :3] ** 2).sum(0)); px, py, dz = map(float, sp)
    abd = T == tc["abdominal_cavity"]
    thorU = np.isin(T, [tc["thoracic_cavity"], tc["pericardium"], tc["mediastinum"]])
    sto = M == tt["stomach"]; eso = M == tt["esophagus"]
    JJ = junction(thorU, abd, px)
    ze = np.where(eso.any((0, 1)))[0]
    if len(ze):
        eb = int(ze.min()); xs, ys = np.where(eso[:, :, eb]); cx, cy = int(round(xs.mean())), int(round(ys.mean()))
    else:
        eb = M.shape[2] // 2; cx, cy = M.shape[0] // 2, M.shape[1] // 2
    win = lambda v: np.clip((v - (40 - 200)) / 400.0, 0, 1)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.6), dpi=72)
    for ax, view in zip(axs, ("cor", "sag")):
        if view == "cor":        # x (R->L shown left->right: flip so patient right is on screen left), z up
            sl = lambda V: V[::-1, cy, :].T
            jl = lambda Jm: Jm[::-1, cy] if Jm is not None else None
            dl = JJ["both"][::-1, cy]; ar = dz / px; xm = M.shape[0] - 1 - cx
            ttl = f"冠狀切面（y={cy}）"; lft, rgt = "R", "L"
        else:                    # y (anterior on screen left), z up
            sl = lambda V: V[cx, ::-1, :].T
            jl = lambda Jm: Jm[cx, ::-1] if Jm is not None else None
            dl = JJ["both"][cx, ::-1]; ar = dz / py; xm = M.shape[1] - 1 - cy
            ttl = f"矢狀切面（x={cx}）"; lft, rgt = "A", "P"
        img = win(sl(I))
        ax.imshow(img, cmap="gray", origin="lower", aspect=ar, interpolation="nearest")
        tint = np.zeros(img.shape + (4,), np.float32)
        tint[sl(thorU)] = (0.2, 0.5, 1.0, 0.12); tint[sl(abd)] = (1.0, 0.85, 0.1, 0.08)
        ax.imshow(tint, origin="lower", aspect=ar, interpolation="nearest")
        for m, col in ((sto, "#ff7f0e"), (eso, "#39e639")):
            s2 = sl(m)
            if s2.any():
                ax.contour(s2.astype(float), levels=[0.5], colors=col, linewidths=1.4, origin="lower")
        Jf, Js = jl(JJ["Jf"]), jl(JJ["Js"])
        if Jf is not None:
            xx = np.arange(len(Jf)); body = sl(T > 0).any(0)
            jd = np.where(dl & body, Jf, np.nan); jfill = np.where(~dl & body, Jf, np.nan)
            ax.plot(xx, jd, color="cyan", lw=1.6); ax.plot(xx, jfill, color="cyan", lw=1.0, ls=":")
            ax.plot(xx, np.where(body, Js, np.nan), color="magenta", lw=1.0, ls="--")
        ax.plot([xm], [eb], marker="x", color="red", ms=9, mew=2)
        bb = sl(T > 0) | sl(M > 0)
        if bb.any():
            zz, xx2 = np.where(bb)
            ax.set_xlim(max(xx2.min() - 10, 0), min(xx2.max() + 10, img.shape[1] - 1))
            ax.set_ylim(max(zz.min() - 2, 0) - 0.5, min(zz.max() + 2, img.shape[0] - 1) + 0.5)
        ax.set_title(ttl, fontproperties=fp, fontsize=11)
        ax.text(0.01, 0.5, lft, transform=ax.transAxes, color="w", fontsize=11, va="center")
        ax.text(0.97, 0.5, rgt, transform=ax.transAxes, color="w", fontsize=11, va="center")
        ax.set_xticks([]); ax.set_yticks([])
    hd = [Line2D([], [], color="#ff7f0e", lw=2, label="胃"), Line2D([], [], color="#39e639", lw=2, label="食道"),
          Line2D([], [], color="cyan", lw=2, label="橫膈膜（胸腔／腹腔交界）"),
          Line2D([], [], color="cyan", lw=1, ls=":", label="交界（補值欄位）"),
          Line2D([], [], color="magenta", lw=1, ls="--", label="平滑交界（45 mm）"),
          Line2D([], [], color="red", marker="x", ls="", label="食道最下端"),
          Patch(color=(0.2, 0.5, 1.0, 0.4), label="胸腔＋心包＋縱膈"), Patch(color=(1.0, 0.85, 0.1, 0.4), label="腹腔")]
    fig.legend(handles=hd, loc="lower center", ncol=4, prop=fp, fontsize=9, frameon=False)
    g = GN.get(row.group, row.group)
    sub = f"{cid}｜{g}｜{row.subgroup}｜胃在胸腔比例 {row.sto_in_thorU_frac:.2f}｜食道最下端−交界 {row.eso_bot_rel_junc_mm:+.1f} mm｜三方最終 {row.final:.2f}"
    fig.suptitle(sub, fontproperties=fp, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.14, wspace=0.03)
    fig.savefig(out_png, dpi=72)
    plt.close(fig)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    for k in ("feats", "pilot", "trunk", "total", "img", "out", "list-only"):
        ap.add_argument("--" + k)
    ap.add_argument("--n", type=int, default=12); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ids", help="render exactly these ids (test mode)")
    a = ap.parse_args()
    R = "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_5mm"
    P = pd.read_csv(a.pilot).set_index("case_id")
    F = pd.read_csv(a.feats).set_index("case_id")
    D = P.join(F.drop(columns=[c for c in F.columns if c in P.columns]), how="inner")
    D["final"] = pd.read_csv(R + "/D_fusion/final_scores.csv").set_index("case_id").score.reindex(D.index)
    if a.ids:
        sec = [("測試", [l.strip() for l in open(a.ids) if l.strip()])]
    else:
        sec = select(D, a.n)
    allids = list(dict.fromkeys(i for _, ids in sec for i in ids))
    if a.list_only:
        open(a.list_only, "w").write("\n".join(allids) + "\n"); print(len(allids), "ids ->", a.list_only); return
    os.makedirs(a.out + "/png", exist_ok=True)
    tc, tt = labmaps()
    from multiprocessing import Pool
    os.nice(10)
    args = [(c, D.loc[c], a, tc, tt, f"{a.out}/png/{c}.png") for c in allids]
    with Pool(a.workers) as p:
        st = p.starmap(render, args, chunksize=1)
    status = dict(zip(allids, st))
    print(pd.Series(st).value_counts().to_string())
    # ---- html
    h = ['<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         "<title>trunk_cavities 交界 QC</title><style>body{font-family:sans-serif;background:#111;color:#eee;margin:16px}"
         "h2{border-bottom:1px solid #555;padding-top:12px}.g{display:flex;flex-wrap:wrap;gap:10px}"
         ".c{background:#222;padding:6px;max-width:760px}.c img{width:100%;height:auto;display:block}"
         ".c p{margin:4px 0;font-size:13px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #555;padding:2px 6px}"
         "</style></head><body>",
         "<h1>食道裂孔疝氣 5 mm：TS trunk_cavities 胸腔／腹腔交界 QC</h1>",
         "<p>排序：『最高的陰性』依胃在胸腔聯集比例→胃在平滑交界上方 ml→食道最下端−交界 由大到小；『最低的陽性』同鍵由小到大。</p><p>影像＝模擬 5 mm（all5mm vol5，load_vol5），腹部窗 W400 L40。切面通過 TS 食道 mask 最下端 slab 的質心（紅 ×）。"
         "橘線＝胃、綠線＝食道（TS total 5 mm）；藍色底＝胸腔＋心包＋縱膈、黃色底＝腹腔（trunk_cavities）；"
         "青色實線＝橫膈膜（胸腔／腹腔交界，該欄同時有兩腔）、青色點線＝補值欄位、洋紅虛線＝45 mm 平滑交界。"
         "冠狀切面左側＝病人右側；矢狀切面左側＝前方。</p>"]
    for title, ids in sec:
        h.append(f"<h2>{html.escape(title)}</h2><div class='g'>")
        for c in ids:
            r = D.loc[c]
            cap = (f"{c}｜{GN.get(r.group, r.group)}｜{r.subgroup}｜大小 {r['size'] if isinstance(r['size'], str) else '-'}"
                   f"｜型別 {r['type'] if isinstance(r['type'], str) else '-'}<br>胃在胸腔比例 {r.sto_in_thorU_frac:.2f}"
                   f"｜胃在平滑交界上方 {r.sto_above_Js_ml:.1f} ml｜食道最下端−交界 {r.eso_bot_rel_junc_mm:+.1f} mm"
                   f"｜胃最高點−平滑交界 {r.sto_top_rel_Js_mm:+.1f} mm<br>交界上 0–50 mm 胸腔內無標籤組織 {r.get('hb_unl_ml', np.nan):.0f} ml"
                   f"｜同帶非肺氣體 {r.get('hb_air_ml', np.nan):.1f} ml｜三方最終 {r.final:.3f}")
            body = f"<img loading='lazy' src='png/{c}.png'>" if status[c] == "ok" else f"<p>未產生：{status[c]}</p>"
            h.append(f"<div class='c'>{body}<p>{cap}</p></div>")
        h.append("</div>")
    h.append("</body></html>")
    open(a.out + "/index.html", "w").write("\n".join(h))
    print("html ->", a.out + "/index.html")


if __name__ == "__main__":
    main()
