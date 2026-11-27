"""肺結節漏判抽查：每例一張 PNG + 報告節錄 txt，依 nodule_audit/sample.csv。CPU only、一次一例。
C 網格 = ft_cache C（canonical RAS -> (z,y,x)，1.5 mm）。原生偵測 nodule_feats/cases：comps 中心 (cx,cy,cz) 與 sp_coord 為
canonical (X,Y,Z) 1.5 mm 網格 -> C 的 (z,y,x) = (Z,Y,X)（兩邊裁切差 ≤ 約 1–2 voxel，已用 t0test 驗證）。
5 mm 偵測 cases_t5：comps 中心為 C 網格 (z,y,x)*1.5。顯示：放射科慣例（病人右側在影像左側、前方在上、冠狀上方在上）。
"""
import fcntl
import json
import os
import re
import sys
import textwrap

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import pandas as pd

sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/nodule_enc/src")
O = "/media/daikso/Tony/CT-rate/owl18"
NE = f"{O}/nodule_enc"
AU = f"{O}/nodule_audit"
FIG = f"{AU}/figs"
RS = 1.5
W, LV = 1500, -600
LOBE = {"LUL": 1, "LLL": 2, "RUL": 3, "RML": 4, "RLL": 5}
LOBE_N = {0: "?", 1: "LUL", 2: "LLL", 3: "RUL", 4: "RML", 5: "RLL"}
SIDE = {"left": [1, 2], "right": [3, 4, 5]}
HALF = 20   # 放大框半寬（voxel）= 60 mm 視野


def unpack(p):
    import blosc2
    return blosc2.unpack_array2(open(p, "rb").read())


def win(a):
    return np.clip((a.astype(np.float32) - (LV - W / 2)) / W, 0, 1)


def ax_view(vol, z):      # (Y,X) -> 顯示：前方在上、病人右在左
    return vol[z][::-1, ::-1]


def cor_view(vol, y):     # (Z,X) -> 上方在上、病人右在左
    return vol[:, y, :][::-1, ::-1]


def ax_pt(y, x, Y, X):
    return X - 1 - x, Y - 1 - y          # (col,row)


def cor_pt(z, x, Z, X):
    return X - 1 - x, Z - 1 - z


def load_reports(vols):
    with open(f"{O}/hdd.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            R = pd.read_csv("/media/daikso/CTDATA/CT-RATE/dataset/radiology_text_reports/train_reports.csv")
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)
    R["volume"] = R.VolumeName.str.replace(".nii.gz", "", regex=False)
    R = R[R.volume.isin(vols)].set_index("volume")
    out = {}
    for v, r in R.iterrows():
        sents = []
        for col in ("Findings_EN", "Impressions_EN"):
            t = str(r.get(col, "") or "")
            for s in re.split(r"(?<=[.!?])\s+", t):
                if re.search(r"nodul|mass|lesion", s, re.I):
                    sents.append(("F" if col.startswith("F") else "I", s.strip()[:350]))
        out[v] = sents
    return out


def load_v6(text_ids):
    d = {}
    for l in open(f"{O}/error_analysis/v6_train_compact.jsonl"):
        j = json.loads(l)
        if j["text_id"] in text_ids:
            d[j["text_id"]] = j["ans"]["lung_nodule"]
    return d


def native(v, shape):
    z = np.load(f"{O}/nodule_feats/cases/{v}.npz")
    c = z["comps"].reshape(-1, 12)
    c3 = z["comps_p03"].reshape(-1, 12)
    pm = np.zeros(shape, np.float32)
    sc, sp = z["sp_coord"].astype(int), z["sp_prob"].astype(np.float32) / 255
    if len(sc):
        Z_, Y_, X_ = sc[:, 2], sc[:, 1], sc[:, 0]
        ok = (Z_ < shape[0]) & (Y_ < shape[1]) & (X_ < shape[2])
        pm[Z_[ok], Y_[ok], X_[ok]] = sp[ok]
    # 中心 -> C (z,y,x) voxel
    cen = lambda cc: np.stack([cc[:, 11], cc[:, 10], cc[:, 9]], 1) / RS if len(cc) else np.zeros((0, 3))
    return c, cen(c), c3, cen(c3), pm, json.loads(str(z["extra"]))


def t5det(v):
    z = np.load(f"{NE}/cases_t5/{v}.npz")
    c = z["comps"].reshape(-1, 12)
    return c, (c[:, 9:12] / RS if len(c) else np.zeros((0, 3))), json.loads(str(z["extra"]))


def circles(ax, cen, d, plane, idx, shp, color, tol=3, ls="-"):
    import matplotlib.patches as mp
    for (zc, yc, xc), dd in zip(cen, d):
        r = max(dd / RS / 2 + 3, 4)
        if plane == "ax" and abs(zc - idx) <= tol:
            ax.add_patch(mp.Circle(ax_pt(yc, xc, shp[1], shp[2]), r, fill=False, ec=color, lw=1.2, ls=ls))
        if plane == "cor" and abs(yc - idx) <= tol:
            ax.add_patch(mp.Circle(cor_pt(zc, xc, shp[0], shp[2]), r, fill=False, ec=color, lw=1.2, ls=ls))


def lobes_of(ln):
    d = ln.get("d", {}) or {}
    lb = [LOBE[x] for x in (d.get("lobes") or []) if x in LOBE]
    if not lb and d.get("side") in SIDE:
        lb = SIDE[d["side"]]
    return lb, d


def fmt(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def make(row, rep, v6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpa
    from matplotlib import font_manager as fm_
    plt.rcParams["font.family"] = ["Noto Sans CJK TC", "DejaVu Sans"]
    from nenc_extract import thick_slab
    import torch
    torch.set_num_threads(2)

    v = row.volume
    C = unpack(f"{O}/ft_cache/C/{v}.b2")
    MC = unpack(f"{O}/ft_cache/MC/{v}.b2")
    shp = C.shape
    nc, ncen, nc3, ncen3, pm, nex = native(v, shp)
    tc, tcen, tex = t5det(v)
    T5, _ = thick_slab(C)
    ln = v6.get(row.text_id, {"q": [], "d": {}})
    lb, det = lobes_of(ln)
    rep_lobes = "、".join(det.get("lobes") or []) or (det.get("side") or "未寫")
    rep_mm = det.get("largest_mm")
    def inlung(cen):
        out = np.zeros(len(cen), bool)
        for i, c_ in enumerate(cen):
            zc, yc, xc = [int(np.clip(round(float(a)), 0, s_ - 1)) for a, s_ in zip(c_, shp)]
            out[i] = (MC[max(zc - 3, 0):zc + 4, max(yc - 3, 0):yc + 4, max(xc - 3, 0):xc + 4] > 0).any()   # 容許 ±3 voxel（胸膜下）
        return out

    def pick_big(c, cen):
        """報告肺葉內 > 肺內（中心 ±3 voxel 內有 TS 肺葉遮罩）> 全部，取最大顆。"""
        if not len(c):
            return None, None
        il = inlung(cen)
        kall = int(np.argmax(c[:, 2]))
        inlb = il & np.isin(c[:, 7].astype(int), lb) if lb else np.zeros(len(c), bool)
        if inlb.any():
            k = int(np.where(inlb)[0][np.argmax(c[inlb, 2])])
        elif il.any():
            k = int(np.where(il)[0][np.argmax(c[il, 2])])
        else:
            k = kall
        return k, (kall if kall != k else None), il

    def pb(c, cen):
        r_ = pick_big(c, cen)
        return (r_[0], r_[1], r_[2]) if r_[0] is not None else (None, None, np.zeros(0, bool))

    big_n, out_n, il_n = pb(nc, ncen)
    big_t, out_t, il_t = pb(tc, tcen)

    def dstr(c, k, ko=None, il=None):
        if k is None:
            return "0 顆"
        tag = "報告肺葉內最大" if (lb and int(c[k, 7]) in lb) else "肺內最大"
        s_ = f"{len(c)} 顆（中心在肺內 {int(il.sum())}），{tag} {c[k, 2]:.1f} mm（p {c[k, 3]:.2f}，{LOBE_N.get(int(c[k, 7]), '?')}）"
        if not il[k]:
            s_ = f"{len(c)} 顆（中心皆在肺外），最大 {c[k, 2]:.1f} mm（p {c[k, 3]:.2f}）"
        if ko is not None:
            s_ += f"；另有{'肺外' if not il[ko] else '他葉'}更大 {c[ko, 2]:.1f} mm"
        return s_

    t5s = dstr(tc, big_t, out_t, il_t)
    title = (f"#{row.no:02d} {v}　分層 {row.stratum_zh}\n"
             f"報告：最大徑 {fmt(row.size_mm)} mm（v6 {rep_mm if rep_mm is not None else '—'}）；肺葉 {rep_lobes}；subtype {row.subtype}"
             f"{'；upgraded mass' if str(row.upgraded_mass) == 'True' else ''}\n"
             f"原生 1.5 mm 偵測：{dstr(nc, big_n, out_n, il_n)}；p≥.3 元件 {len(nc3)}；肺內 pmax {nex.get('pmax_lung', 0):.2f}\n"
             f"5 mm 偵測：{t5s}；肺內 pmax {tex.get('pmax_lung', 0):.2f}　|　模型 P(確定) {row.P2:.3f}  P(可能) {row.P1:.3f}  P(陰性) {row.P0:.3f}")

    qs = [f"[v6] {q}" for q in ln.get("q", [])]
    en = [f"[{s}] {t}" for s, t in rep]
    txt_lines = qs + en
    wrapped = []
    for t in txt_lines[:14]:
        wrapped += textwrap.wrap(t, 175) or [""]
    if len(wrapped) > 20:
        wrapped = wrapped[:19] + ["…（完整節錄見同名 .txt / index）"]
    body = "\n".join(wrapped)
    leg = ("紅實線＝原生偵測 p≥.5；橘虛線＝原生 p≥.3；青色圈＝5 mm 偵測元件（實線在 5 mm 圖，虛線疊在薄切片）；黃框＝放大範圍；黃細線＝報告肺葉範圍；洋紅虛線/十字＝原生次閾值 p≥.1。\n"
           "放射科慣例（病人右側在左，R 標記），肺窗 W1500/L−600；原生→C 網格對位誤差約 ±1–2 voxel")

    def cen_int(c):
        return [int(np.clip(round(float(a)), 0, s - 1)) for a, s in zip(c, shp)]

    def overlay(ax, p):
        if p is not None and p.max() >= .3:
            ax.contour(p, levels=[0.3], colors=["orange"], linewidths=0.7, linestyles="dashed")
        if p is not None and p.max() >= .5:
            ax.contour(p, levels=[0.5], colors=["red"], linewidths=1.0)

    def row3(ax3, cz, cy, cx, src, zoom_ax3=None):
        a1, a2, a3 = ax3
        A_thin, A_5 = win(ax_view(C, cz)), win(ax_view(T5, cz))
        Cor = win(cor_view(C, cy))
        pa, pc = ax_view(pm, cz), cor_view(pm, cy)
        a1.imshow(A_thin, cmap="gray", vmin=0, vmax=1); a1.set_title(f"1.5 mm 軸狀（z={cz}，{src}）", fontsize=11)
        a2.imshow(A_5, cmap="gray", vmin=0, vmax=1); a2.set_title("5 mm 模擬 軸狀（同 z）", fontsize=11)
        a3.imshow(Cor, cmap="gray", vmin=0, vmax=1); a3.set_title(f"1.5 mm 冠狀（y={cy}）", fontsize=11)
        overlay(a1, pa); overlay(a3, pc)
        td = tc[:, 2] if len(tc) else []
        circles(a2, tcen, td, "ax", cz, shp, "cyan")
        circles(a1, tcen, td, "ax", cz, shp, "cyan", ls=":")
        circles(a3, tcen, td, "cor", cy, shp, "cyan", ls=":")
        col, rw = ax_pt(cy, cx, shp[1], shp[2])
        ccol, crw = cor_pt(cz, cx, shp[0], shp[2])
        for ax, (c0, r0), im in ((a1, (col, rw), A_thin), (a2, (col, rw), A_5), (a3, (ccol, crw), Cor)):
            ax.add_patch(mpa.Rectangle((c0 - HALF, r0 - HALF), 2 * HALF, 2 * HALF, fill=False, ec="yellow", lw=1.2))
            ax.set_xlim(-.5, im.shape[1] - .5); ax.set_ylim(im.shape[0] - .5, -.5)
        if zoom_ax3 is None:
            return
        for ax, im, p, (c0, r0), lab in zip(zoom_ax3, (A_thin, A_5, Cor), (pa, None, pc), ((col, rw), (col, rw), (ccol, crw)),
                                             ("放大 ×4：1.5 mm 軸狀", "放大 ×4：5 mm 模擬", "放大 ×4：1.5 mm 冠狀")):
            H_, W_ = im.shape
            r_lo, c_lo = max(r0 - HALF, 0), max(c0 - HALF, 0)
            cr = im[r_lo:min(r0 + HALF, H_), c_lo:min(c0 + HALF, W_)]
            ax.imshow(cr, cmap="gray", vmin=0, vmax=1, interpolation="lanczos",
                      extent=(c_lo - .5, c_lo + cr.shape[1] - .5, r_lo + cr.shape[0] - .5, r_lo - .5))
            if p is not None:
                pc_ = p[r_lo:r_lo + cr.shape[0], c_lo:c_lo + cr.shape[1]]
                if pc_.max() >= .5:
                    ax.contour(np.arange(c_lo, c_lo + cr.shape[1]), np.arange(r_lo, r_lo + cr.shape[0]), pc_, levels=[0.5], colors=["red"], linewidths=1.0)
            ax.set_xlim(c_lo - .5, c_lo + cr.shape[1] - .5); ax.set_ylim(r_lo + cr.shape[0] - .5, r_lo - .5)
            ax.set_title(lab + "（60 mm 視野）", fontsize=11)
        circles(zoom_ax3[1], tcen, tc[:, 2] if len(tc) else [], "ax", cz, shp, "cyan")

    def row3_zoom_only(ax3, cz, cy, cx, titles):
        A_thin, A_5 = win(ax_view(C, cz)), win(ax_view(T5, cz))
        Cor = win(cor_view(C, cy))
        pa, pc = ax_view(pm, cz), cor_view(pm, cy)
        col, rw = ax_pt(cy, cx, shp[1], shp[2])
        ccol, crw = cor_pt(cz, cx, shp[0], shp[2])
        for ax, im, p, (c0, r0), lab in zip(ax3, (A_thin, A_5, Cor), (pa, None, pc), ((col, rw), (col, rw), (ccol, crw)), titles):
            H_, W_ = im.shape
            r_lo, c_lo = max(r0 - HALF, 0), max(c0 - HALF, 0)
            cr = im[r_lo:min(r0 + HALF, H_), c_lo:min(c0 + HALF, W_)]
            ax.imshow(cr, cmap="gray", vmin=0, vmax=1, interpolation="lanczos",
                      extent=(c_lo - .5, c_lo + cr.shape[1] - .5, r_lo + cr.shape[0] - .5, r_lo - .5))
            if p is not None:
                pc_ = p[r_lo:r_lo + cr.shape[0], c_lo:c_lo + cr.shape[1]]
                if pc_.max() >= .1:
                    ax.contour(np.arange(c_lo, c_lo + cr.shape[1]), np.arange(r_lo, r_lo + cr.shape[0]), pc_, levels=[0.1], colors=["magenta"], linewidths=0.9, linestyles="dashed")
            ax.plot([c0], [r0], "+", color="magenta", ms=14, mew=0.8, alpha=0.6)
            ax.set_xlim(c_lo - .5, c_lo + cr.shape[1] - .5); ax.set_ylim(r_lo + cr.shape[0] - .5, r_lo - .5)
            ax.set_title(lab, fontsize=10)

    mode = "A" if (big_n is not None or big_t is not None) else "B"
    extra = None
    extra_p = None
    if mode == "A":
        if big_n is not None:
            cz, cy, cx = cen_int(ncen[big_n]); src = ("原生·報告肺葉內最大顆" if (lb and int(nc[big_n, 7]) in lb) else "原生肺內最大顆") if il_n[big_n] else "原生最大顆（肺外）"
            if big_t is not None and np.linalg.norm((tcen[big_t] - ncen[big_n]) * RS) > 15 and tc[big_t, 2] > nc[big_n, 2]:
                extra = cen_int(tcen[big_t])
        else:
            cz, cy, cx = cen_int(tcen[big_t]); src = "5 mm 最大顆（原生無偵測）"
        nr = 4 if extra else 3
        fig = plt.figure(figsize=(15, 12.8 + (4.6 if extra else 0)), dpi=80)
        gs = fig.add_gridspec(nr, 3, height_ratios=[1, 1] + ([1] if extra else []) + [0.42], hspace=0.12, wspace=0.04,
                              top=0.92 if extra else 0.9, bottom=0.02)
        ax1 = [fig.add_subplot(gs[0, i]) for i in range(3)]
        ax2 = [fig.add_subplot(gs[1, i]) for i in range(3)]
        row3(ax1, cz, cy, cx, src, ax2)
        axes = ax1 + ax2
        if extra:
            ax3 = [fig.add_subplot(gs[2, i]) for i in range(3)]
            row3(ax3, *extra, "附加列：5 mm 選定最大顆位置")
            axes += ax3
        at = fig.add_subplot(gs[nr - 1, :])
    else:
        lbl = lb if lb else [1, 2, 3, 4, 5]
        msk = np.isin(MC, lbl)
        zz = np.where(msk.any((1, 2)))[0]
        zs = np.round(np.linspace(zz.min(), zz.max(), 8)[1:-1]).astype(int)[::-1]   # 由上（頭側）而下
        # 附加：原生次閾值（0.1≤p<0.5）在報告肺葉內的最高點
        lbd = msk
        sub = np.where(lbd, pm, 0)
        if sub.max() >= 0.1:
            extra = [int(a) for a in np.unravel_index(int(np.argmax(sub)), sub.shape)]
            extra_p = float(sub.max())
        nr = 4 if extra else 3
        fig = plt.figure(figsize=(15, 10.6 + (5.2 if extra else 0)), dpi=80)
        gs = fig.add_gridspec(nr, 3, height_ratios=[1, 1] + ([1.25] if extra else []) + [0.6], hspace=0.14, wspace=0.04,
                              top=0.9 if extra else 0.88, bottom=0.02)
        axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
        at = fig.add_subplot(gs[nr - 1, :])
        if extra:
            ax3 = [fig.add_subplot(gs[2, i]) for i in range(3)]
            ez, ey, ex_ = extra
            ttl = [f"附加：原生次閾值最高點（p={extra_p:.2f}<.5，未成偵測）放大 ×4 1.5 mm 軸狀 z={ez}", "同點 5 mm 模擬 放大 ×4", f"同點 1.5 mm 冠狀 放大 ×4（y={ey}）"]
            row3_zoom_only(ax3, ez, ey, ex_, ttl)
            axes += ax3
        for k, (ax, z) in enumerate(zip(axes, zs)):
            ax.imshow(win(ax_view(C, z)), cmap="gray", vmin=0, vmax=1)
            m2 = ax_view(msk.astype(np.float32), z)
            if m2.max() > 0:
                ax.contour(m2, levels=[0.5], colors=["yellow"], linewidths=0.5, alpha=0.6)
            overlay(ax, ax_view(pm, z))
            circles(ax, tcen, tc[:, 2] if len(tc) else [], "ax", z, shp, "cyan", ls=":")
            ax.set_title(f"1.5 mm 軸狀 z={z}｜{k + 1}/6｜距肺葉頂 {(zz.max() - z) * RS:.0f} mm", fontsize=10.5)
        fig.text(0.5, 0.905 if not extra else 0.915, f"報告肺葉範圍（黃細線）：{'、'.join(LOBE_N[i] for i in lbl)}；由上（頭側）而下等距 6 張", ha="center", fontsize=11)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.01, 0.99, "R", color="w", transform=ax.transAxes, va="top", fontsize=9)
    at.axis("off")
    at.text(0, 1, body if body else "（報告無 nodule/mass/lesion 句）", va="top", ha="left", fontsize=9, family=["DejaVu Sans Mono", "Noto Sans CJK TC"])
    fig.text(0.01, 0.995, title, fontsize=11.5, ha="left", va="top")
    fig.text(0.01, 0.0, leg, fontsize=8.5, ha="left", va="top", color="dimgray")
    fn = f"{row.no:02d}_{row.stratum}_{v}.png"
    fig.savefig(f"{FIG}/{fn}", dpi=80, bbox_inches="tight")
    plt.close(fig)
    def clist(c, cen, il):
        o = []
        for k in np.argsort(-c[:, 2])[:8] if len(c) else []:
            zc, yc, xc = cen_int(cen[k])
            o.append(dict(d=round(float(c[k, 2]), 1), p=round(float(c[k, 3]), 2), lobe=LOBE_N.get(int(c[k, 7]), "?"), inlung=bool(il[k]),
                          hu=round(float(c[k, 5])), zyx=[zc, yc, xc], z_from_top_mm=round((shp[0] - 1 - zc) * RS)))
        return o
    cl_n, cl_t = clist(nc, ncen, il_n), clist(tc, tcen, il_t)
    fmt_c = lambda L: "\n".join(f"  {i + 1}. {d['d']} mm p{d['p']} {d['lobe']}{'' if d['inlung'] else '（肺外）'} 平均HU {d['hu']} zyx={d['zyx']}" for i, d in enumerate(L)) or "  （無）"
    with open(f"{FIG}/{row.no:02d}_{row.stratum}_{v}.txt", "w") as fh:
        fh.write(title + "\n\n" + "\n".join(txt_lines) + "\n\n原生偵測元件（依大小）：\n" + fmt_c(cl_n) + "\n5 mm 偵測元件（依大小）：\n" + fmt_c(cl_t) + "\n")
    info = dict(no=int(row.no), fig=fn, mode=mode, rep_lobes=rep_lobes, rep_mm_v6=rep_mm, att=det.get("attenuation"),
                nat=dstr(nc, big_n, out_n, il_n), t5=t5s, nat_p03=len(nc3), v6q=ln.get("q", []), en=[t for _, t in rep],
                center=None if mode == "B" else [cz, cy, cx], extra=extra, extra_p=extra_p, comps_nat=cl_n, comps_t5=cl_t, P0=float(row.P0), P1=float(row.P1), P2=float(row.P2),
                size_mm=None if pd.isna(row.size_mm) else float(row.size_mm), subtype=str(row.subtype), stratum=row.stratum, stratum_zh=row.stratum_zh,
                volume=v, upgraded_mass=str(row.upgraded_mass) == "True", zs=None if mode == "A" else [int(z) for z in zs])
    del C, MC, T5, pm
    return info


def main():
    os.nice(10)
    S = pd.read_csv(f"{AU}/sample.csv")
    if len(sys.argv) > 1:
        S = S[S.no.isin([int(a) for a in sys.argv[1:]])]
    reps = load_reports(set(S.volume))
    v6 = load_v6(set(S.text_id))
    out = []
    infos_p = f"{AU}/fig_info.jsonl"
    for _, r in S.iterrows():
        info = make(r, reps.get(r.volume, []), v6)
        out.append(info)
        print(r.no, r.volume, info["mode"], info["nat"], "|", info["t5"], flush=True)
    with open(infos_p, "a") as fh:
        for i in out:
            fh.write(json.dumps(i, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
