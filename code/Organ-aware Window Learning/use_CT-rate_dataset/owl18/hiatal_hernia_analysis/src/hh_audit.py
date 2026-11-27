"""食道裂孔疝氣 audit page: true positives / explicit negatives / suspected missed positives (report silent, CNN + distal
oesophagus calibre high) / true differential FPs.  Train OOF only (dev / test_locked / official valid not used).
Images from ft_cache A (3 mm HU) + M3 (TS mask); W400/L40.  Labels are never changed.  Writes audit/index.html + audit/img/*.png"""
import sys, re, os, glob, json, html
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/hiatal_hernia_analysis/src")
from hh_common import *
from hh_quant import load

AU = FA + "/audit/"; os.makedirs(AU + "img", exist_ok=True)
M = pd.read_pickle(FA + "/work/master.pkl").join(pd.read_pickle(FA + "/work/derived.pkl")[["rstyle"]])
Q = pd.read_pickle(FA + "/work/quant_all.pkl"); M = M.join(Q[["q_eso_distal_max_mm2"]])
cnn = pd.Series(np.nan, index=M.index)
for f in glob.glob(FA + "/work/cnn/scores_f*.pkl"):
    cnn = cnn.fillna(pd.read_pickle(f).oof)
M["cnn"] = cnn
tr = M[(M.split == "train") & M.cnn.notna()].copy()
cl = pd.read_csv(FA + "/tables/q3b_report_style_clusters.csv").set_index("文字風格群")
tr["oe"] = tr.rstyle.map(cl["觀察／預期"])
N = tr[tr.y == 0]; P = tr[tr.y == 1]
NEGMED = float(N.q_eso_distal_max_mm2.median())
pct = lambda s, ref: np.searchsorted(np.sort(ref.dropna().values), s.values) / ref.notna().sum()
tr["cnn_pct_neg"] = pct(tr.cnn, N.cnn); tr["eso_pct_neg"] = pct(tr.q_eso_distal_max_mm2, N.q_eso_distal_max_mm2)

NEGW = r"\b(no|not|without|neither|nor|negative|absent|free of|unremarkable|normal|natural|naturally)\b"
def pos_sents(r):
    return " ".join(x for x in re.split(r"(?<=[.;])\s+", (r.findings + " " + r.impression).lower()) if not re.search(NEGW, x))
DIFF = {"術後": r"esophagectom|gastric pull|gastric tube|fundoplication|nissen|gastrectom|anastomo|gastric transposition|interposition",
        "食道腫瘤／占位": r"(esophag\w*|cardia)[^.]{0,80}(mass|tumou?r|malignan|neoplas|carcinoma|lesion|thicken)|(mass|tumou?r|carcinoma|lesion|thicken\w*)[^.]{0,60}(esophag|cardia)",
        "食道擴張": r"achalasia|(esophag\w*)[^.]{0,60}(dilat|ectasi|enlarg|widen|distend|fluid|air[- ]fluid)",
        "其他橫膈疝氣／抬高": r"diaphragmatic hernia|bochdalek|morgagni|eventration|diaphragm[^.]{0,40}(elevat|high|defect)|elevat[^.]{0,40}diaphragm",
        "管路": r"nasogastric|ng tube|ng probe|feeding tube|gastrostomy"}
def diff_type(r):
    t = pos_sents(r)
    for k, p in DIFF.items():
        if re.search(p, t):
            return k
    return ""
tr["dx"] = tr.apply(diff_type, axis=1)

def quotes(r):
    ss = re.split(r"(?<=[.;])\s+", r.findings + " || " + r.impression)
    return [s.strip() for s in ss if re.search(r"esophag|oesophag|stomach|gastr|diaphrag|hiat|hernia|mediastin|cardia|fundus", s, re.I)]

# ---------- selection
sel = []
# 1 true positives: typical = high CNN and high current score
P = tr[tr.y == 1].assign(rk=lambda d: d.cnn.rank(pct=True) + d.s.rank(pct=True))
big = P[(P.sizeg == "large") | (P.typeg == "parae")].sort_values("rk", ascending=False).drop_duplicates("patient_id").head(4)
nos = P[(P.sizeg == "nosize") & (P.typeg == "sliding") & (P.cnn_pct_neg > .9)].sort_values("rk", ascending=False).iloc[::40].head(3)
sm = P[(P.sizeg == "small") & (P.typeg == "sliding") & (P.cnn_pct_neg > .9)].sort_values("rk", ascending=False).iloc[::15].head(3)
for D, sub in [(big, "大型／混合型"), (nos, "滑動型（未寫大小）"), (sm, "小滑動型")]:
    for v in D.index:
        sel.append((v, "A", sub))
# 2 true negatives: explicit denials (status absent) + fill with silent, low-score, high-reporting-style cases
ab = tr[(tr.y == 0) & (tr.status == "absent")]
for v in ab.index:
    sel.append((v, "B", "報告明確否認（status＝absent）"))
need = max(0, 10 - len(ab))
lo = tr[(tr.y == 0) & (tr.status == "unmentioned") & (tr.oe >= 1.4) & (tr.cnn_pct_neg < .3) & (tr.eso_pct_neg < .3) & (tr.age >= 50)]
for v in lo.sample(min(need, len(lo)), random_state=0).index:
    sel.append((v, "B", "報告沒提＋低分＋高通報群（補充）"))
# 3 suspected missed: silent, CNN and calibre both in top 2% of negatives, no differential
cand = tr[(tr.y == 0) & (tr.status == "unmentioned") & (tr.cnn_pct_neg >= .98) & (tr.eso_pct_neg >= .98) & (tr.dx == "")]
dxpat = set(tr[tr.dx != ""].patient_id)  # same patient has a differential in another scan
cand = cand[~cand.patient_id.isin(dxpat)]
cand = cand.assign(rk=cand.cnn_pct_neg + cand.eso_pct_neg).sort_values("rk", ascending=False).drop_duplicates("patient_id")
print("suspected pool", len(cand))
for v in cand.head(18).index:
    sel.append((v, "C", "報告沒提；CNN 與遠端截面積皆在陰性前 2%"))
# 4 differential FP
dd = tr[(tr.y == 0) & (tr.dx.isin(["術後", "食道腫瘤／占位", "食道擴張", "其他橫膈疝氣／抬高"]))].sort_values("cnn", ascending=False)
pick = []
for k in ["食道腫瘤／占位", "食道擴張", "其他橫膈疝氣／抬高", "術後"]:
    pick += list(dd[dd["dx"] == k].head(2 if k == "食道腫瘤／占位" else 1).index)
for v in pick[:5]:
    sel.append((v, "D", "真鑑別診斷：" + tr.loc[v, "dx"]))
S = pd.DataFrame(sel, columns=["volume", "grp", "sub"]).drop_duplicates("volume")
print(S.groupby("grp").size())

# ---------- images
def wl(a):
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(a.astype(np.float32), 0.8)  # display-only denoise (sharp-kernel noise at 3 mm)
    return np.clip((a - (40 - 200)) / 400, 0, 1)

def render(v, path):
    A, Mk = load(v)
    eso = Mk == 15; sto = Mk == 6
    ez = np.where(eso.any((1, 2)))[0]; eb = int(ez.min())
    area = eso[eb:eb + 20].sum((1, 2)); zc = eb + int(np.argmax(area))
    yy, xx = np.where(eso[zc]); cy, cx = int(round(yy.mean())), int(round(xx.mean()))
    H = 25  # +-75 mm
    def cut(arr, ax):
        if ax == "ax":
            sl = arr[zc]; sl = sl[max(cy - H, 0):cy + H, max(cx - H, 0):cx + H]
            return sl[::-1, ::-1]           # anterior up, patient right on viewer left
        if ax == "cor":
            sl = arr[:, cy, :]; sl = sl[max(zc - H, 0):zc + H, max(cx - H, 0):cx + H]
            return sl[::-1, ::-1]           # superior up, patient right on viewer left
        sl = arr[:, :, cx]; sl = sl[max(zc - H, 0):zc + H, max(cy - H, 0):cy + H]
        return sl[::-1, ::-1]               # superior up, anterior on viewer left
    fig, axs = plt.subplots(2, 3, figsize=(9, 6.2), facecolor="black")
    for j, (ax, nm) in enumerate([("ax", "axial"), ("cor", "coronal"), ("sag", "sagittal")]):
        im = wl(cut(A, ax)); e = cut(eso, ax); s = cut(sto, ax)
        for i in range(2):
            a = axs[i, j]; a.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); a.axis("off")
            if i == 1:
                if e.any(): a.contour(e, levels=[.5], colors="#ff5a4e", linewidths=1.2)
                if s.any(): a.contour(s, levels=[.5], colors="#3ddc84", linewidths=1.2)
            a.set_title(f"{nm}{' + mask' if i else ''}", color="white", fontsize=9)
    fig.text(.01, .005, f"{v}  中心＝遠端食道最大截面 z（距食道最低點 {(zc - eb) * 3} mm）  紅＝TS esophagus  綠＝TS stomach  W400/L40  3 mm（顯示用 Gaussian σ＝0.8 voxel 去雜訊）",
             color="#bbbbbb", fontsize=7.5, family=plt.rcParams["font.family"])
    fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig(path, dpi=80, facecolor="black"); plt.close(fig)

from matplotlib import font_manager
for f in ["Noto Sans CJK TC", "Noto Sans CJK JP"]:
    if any(f in x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f; break
for i, r in enumerate(S.itertuples()):
    r_ = tr.loc[r.volume]
    fn = f"{r.grp}{i + 1:02d}_{r.volume}.png"; S.loc[r.Index, "img"] = fn
    if not os.path.exists(AU + "img/" + fn):
        render(r.volume, AU + "img/" + fn)
S.to_csv(AU + "cases.csv", index=False)

# ---------- html
GT = {"A": ("1. 真的陽性", "報告寫有食道裂孔疝氣（v6 present）。依大小分層：大型或混合型取 CNN＋現行分數最高的 4 例；滑動型（未寫大小）與小滑動型各取 3 例，限 CNN 分數在陰性前 10%，再從排序中等距抽樣，避免只挑最極端的。"),
      "B": ("2. 真的陰性", "train 裡 v6 status＝absent 的 9 例全部列出（報告有否認句；其中幾句其實不是針對裂孔疝氣，原文照列）。不足 10 例，補 1 例：報告沒提、CNN 與遠端截面積都在陰性後 30%、來自高通報風格群（觀察／預期 ≥1.4）、年齡 ≥50。卡片上標示來源。"),
      "C": ("3. 疑似漏標的陰性", "v6 status＝unmentioned，CNN OOF 分數與遠端 60 mm 食道最大截面積兩者都在全部陰性的前 2%，且報告非否定句中沒有腫瘤、術後、食道擴張、其他橫膈疝氣、管路等鑑別診斷（同一病人其他次掃描有這些字眼者也排除）。符合條件 " + str(len(cand)) + " 例，依兩者百分位相加排序、每位病人只取一次，取前 18 例。只標「疑似漏標」，標籤沒有改。"),
      "D": ("4. 真的鑑別診斷 FP", "v6 陰性，但報告非否定句有其他解釋（食道或賁門腫瘤／增厚、食道擴張、其他橫膈疝氣、術後），各類取 CNN 最高的 1–2 例。")}
css = """:root{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#5f6670;--line:#e3e6eb;--acc:#2f6fdf;--A:#e6f4ea;--B:#e8f0ff;--C:#fff1e0;--D:#f3e8ff}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#a0a8b3;--line:#2c3038;--acc:#7aa7ff;--A:#1d3326;--B:#1f2a40;--C:#3a2a1d;--D:#2e2240}}
*{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,"PingFang TC","Noto Sans TC",sans-serif}
.wrap{max-width:1280px;margin:0 auto;padding:16px} h1{font-size:22px;margin:8px 0} h2{font-size:19px;margin:28px 0 6px;padding:6px 10px;border-radius:8px}
.intro{color:var(--muted);font-size:14px} .intro li{margin:3px 0}
nav{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;gap:8px;flex-wrap:wrap}
nav a{padding:3px 10px;border-radius:999px;border:1px solid var(--line);color:var(--fg);text-decoration:none;font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:14px}
@media (max-width:620px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}
.card img{width:100%;height:auto;border-radius:6px;display:block;background:#000}
.hdr{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px} .hdr b{font-family:ui-monospace,Menlo,monospace}
.tag{font-size:12px;padding:2px 8px;border-radius:999px;border:1px solid var(--line)}
table.k{border-collapse:collapse;font-size:13px;margin:6px 0;width:100%} table.k td{border-top:1px solid var(--line);padding:2px 6px}
.q{font-size:13px;color:var(--fg);margin:6px 0 0;padding-left:18px} .q li{margin:2px 0} .muted{color:var(--muted);font-size:13px}
.gA{background:var(--A)} .gB{background:var(--B)} .gC{background:var(--C)} .gD{background:var(--D)}"""
out = ["<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
       "<title>裂孔疝氣漏標抽查</title><style>" + css + "</style></head><body><div class='wrap'>",
       "<h1>食道裂孔疝氣：疑似漏標陰性的影像對照</h1>",
       "<ul class='intro'>",
       f"<li>資料：只用 train 5-fold OOF（CNN＝裂孔局部 3D CNN，現行＝opt6 v6 calibrated）。dev 例子另外看；test_locked 與官方 valid 沒有開啟。產生日期 2026-11-19。</li>",
       f"<li>影像：ft_cache 3 mm 等向 HU＋TS total fast mask，以遠端 60 mm 食道中截面積最大的那一層為中心，±75 mm，軟組織窗 W400/L40；為了去除銳利 kernel 的雜訊，顯示時加了 σ＝0.8 voxel 的 Gaussian 平滑（只影響顯示）。axial／coronal 為放射科慣例（病人右側在畫面左側）；sagittal 前方在左。下排紅線＝TS esophagus，綠線＝TS stomach。TS 常把疝囊標成 esophagus。</li>",
       f"<li>遠端食道最大截面積：全部 train 陰性中位數 {NEGMED:.0f} mm²；小滑動型陽性約 387、大型約 1,156。百分位都是相對於全部 train 陰性。</li>",
       "<li>標籤一律依 v6 報告標籤，沒有翻任何標籤。第 3 組只代表「疑似漏標」，不是確定漏標。</li>",
       "<li>報告原文只節錄與食道、胃、縱膈、橫膈、hiatus 有關的句子（含否定句）。</li></ul><nav>"]
for g in "ABCD":
    out.append(f"<a href='#g{g}'>{GT[g][0]}（{(S.grp == g).sum()}）</a>")
out.append("</nav>")
for g in "ABCD":
    out.append(f"<h2 id='g{g}' class='g{g}'>{GT[g][0]}（{(S.grp == g).sum()} 例）</h2><p class='intro'>{GT[g][1]}</p><div class='grid'>")
    for r in S[S.grp == g].itertuples():
        x = tr.loc[r.volume]
        qs = quotes(x)
        lab = {"present": "陽性（present）", "absent": "陰性：報告否認（absent）", "unmentioned": "陰性：報告沒提（unmentioned）"}.get(x.status, x.status)
        out.append(f"<section class='card' id='{r.volume}'><div class='hdr'><b>{r.volume}</b><span class='tag g{g}'>{html.escape(r.sub)}</span>"
                   f"<span class='tag'>{lab}</span>{'<span class=tag>疑似漏標</span>' if g == 'C' else ''}</div>"
                   f"<img loading='lazy' src='img/{r.img}' alt='{r.volume} 裂孔三方向影像'>"
                   "<table class='k'><tr>"
                   f"<td>CNN OOF <b>{x.cnn:.3f}</b>（陰性 {x.cnn_pct_neg * 100:.1f} 百分位）</td><td>現行 <b>{x.s:.3f}</b></td></tr><tr>"
                   f"<td>遠端食道最大截面積 <b>{x.q_eso_distal_max_mm2:.0f} mm²</b>（陰性中位數 {NEGMED:.0f}；{x.eso_pct_neg * 100:.1f} 百分位）</td>"
                   f"<td>{int(x.age) if x.age == x.age else '–'} 歲 · {x.sex} · fold {int(x.fold)} · 報告風格群 {int(x.rstyle)}（觀察／預期 {x.oe:.2f}）</td></tr></table>"
                   + (f"<div class='muted'>v6 引句：{html.escape(x.quotes)}</div>" if x.quotes else "")
                   + "<ul class='q'>" + "".join(f"<li>{html.escape(q)}</li>" for q in qs[:8]) + "</ul>"
                   + ("" if qs else "<div class='muted'>報告中沒有任何與食道、胃、縱膈、橫膈相關的句子。</div>") + "</section>")
    out.append("</div>")
out.append("</div></body></html>")
open(AU + "index.html", "w").write("\n".join(out))
print("html written", len(S), "cases")
