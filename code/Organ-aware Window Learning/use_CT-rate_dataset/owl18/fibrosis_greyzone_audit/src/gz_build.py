#!/usr/bin/env python3
"""fibrosis_greyzone_audit — step 3: build index.html (static, works from file://; images referenced as img/*.jpg).
Reads work/selection.csv, work/figs/<vol>.json, src/zh.json (Chinese summaries of the report sentences, written by hand).
Grey cases get page ids G01-G24 in a seeded shuffled order (stratum hidden in 盲判 mode); teaching cases T01-T12."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

O = Path("/media/daikso/Tony/CT-rate/owl18")
OUT = O / "fibrosis_greyzone_audit"
S = pd.read_csv(OUT / "work/selection.csv")
ZH = json.load(open(OUT / "src/zh.json", encoding="utf-8"))
L = pd.read_csv(O / "fibrosis_3class/labels_fib3_v1.csv")
tr = L[L.split == "train"]
n_neg = int(((tr.fib3 == 0) | tr.grey_atel).sum()); n_grey = int(tr.grey_atel.sum())
z = np.load(O / "fibrosis_mil/runs/full_c1/stack_oof.npz", allow_pickle=True)
P = pd.DataFrame(z["P"], index=z["vol"], columns=["p0", "p1", "p2"])
G = P.reindex(tr.volume[tr.grey_atel]).dropna()
grey_argmax2 = float((G.values.argmax(1) == 2).mean())
q = G.p2.quantile([.1, .45, .55, .9])

rng = np.random.default_rng(20261118)
grey = S[S.stratum.str.startswith("灰區")].copy()
grey = grey.iloc[rng.permutation(len(grey))]
grey["pid"] = [f"G{i + 1:02d}" for i in range(len(grey))]
teach = S[S.stratum.str.startswith("教學")].copy()
order_t = {"教學範例｜明顯纖維化": 0, "教學範例｜輕微疤痕或條帶": 1, "教學範例｜陰性（報告寫肺正常）": 2}
teach = teach.sort_values(["stratum", "p2"], key=lambda c: c.map(order_t) if c.name == "stratum" else -c)
teach["pid"] = [f"T{i + 1:02d}" for i in range(len(teach))]
PAGE = pd.concat([teach, grey])
cases = pd.read_csv(OUT / "cases.csv")
cases["page_id"] = cases.volume.map(dict(zip(PAGE.volume, PAGE.pid)))
cases.to_csv(OUT / "cases.csv", index=False, float_format="%.4f")

SCLS = {"灰區｜P(明顯) 最高": "sHi", "灰區｜P(明顯) 中間": "sMid", "灰區｜P(明顯) 最低": "sLo",
        "教學範例｜明顯纖維化": "tOv", "教學範例｜輕微疤痕或條帶": "tMi", "教學範例｜陰性（報告寫肺正常）": "tNe"}
E = html.escape
SEX = {"M": "男", "F": "女"}
JUDGE = [("1", "像肺塌陷"), ("2", "像疤痕／條帶（輕微）"), ("3", "像明顯纖維化"), ("4", "看不出來"), ("5", "影像有其他問題")]
LOCZH = {"上": "上肺／肺尖", "中": "右中葉／舌葉", "下": "下葉／基底"}
METH = {"attention": "MIL 注意力最高的位置", "report+density": "報告位置＋胸膜下高密度（注意力太平均，無法使用）"}


def pbar(r):
    return (f"<div class='pb' title='P 陰性 {r.p0:.2f}／輕微 {r.p1:.2f}／明顯 {r.p2:.2f}'>"
            f"<span class='b0' style='width:{r.p0 * 100:.1f}%'></span><span class='b1' style='width:{r.p1 * 100:.1f}%'></span>"
            f"<span class='b2' style='width:{r.p2 * 100:.1f}%'></span></div>")


def card(r):
    J = json.load(open(OUT / "work/figs" / f"{r.volume}.json"))
    tag = f"c{int(r.no):02d}"
    is_t = r.stratum.startswith("教學")
    sents = [s for s in str(r.sentences).split(" ||| ") if s and s != "nan"]
    quotes = [s for s in str(r.v6_quotes).split(" ||| ") if s and s != "nan"]
    age = "?" if pd.isna(r.age) else f"{r.age:.0f} 歲"
    sex = SEX.get(str(r.sex), "性別不明")
    req = "、".join(LOCZH[z] for z in J["req_zones"]) or "（報告沒寫肺葉，或只寫「雙肺」）"
    h = [f"<section class='card {'teach' if is_t else ''}' id='{r.pid}' data-id='{r.pid}' data-vol='{r.volume}' "
         f"data-stratum='{E(r.stratum)}' data-p='{r.p0:.4f},{r.p1:.4f},{r.p2:.4f}'>",
         f"<header><h2>{r.pid} <span class='mono'>{r.volume}</span></h2>",
         f"<span class='tag {SCLS[r.stratum]} {'' if is_t else 'blindable'}'>{E(r.stratum)}</span>",
         f"<span class='demo'>{age}・{sex}</span></header>",
         "<div class='grid2'><div>"]
    if is_t:
        h.append(f"<p class='tnote'><b>教學範例</b>：依報告用詞與模型分數挑出的例子，不是標準答案。三類標籤：<b>{E(r.fib3_name)}</b>"
                 f"{'（子群：' + E(str(r.pos_subgroup)) + '）' if isinstance(r.pos_subgroup, str) else ''}。</p>")
    h.append("<h3>報告原文（相關句子）</h3><ul class='en'>" + "".join(f"<li>{E(s)}</li>" for s in sents) + "</ul>")
    h.append(f"<p class='zh'><b>中文摘要</b>：{E(ZH.get(r.volume, ''))}</p>")
    if quotes:
        h.append("<h3>v6 纖維化引句</h3><ul class='en'>" + "".join(f"<li>{E(s)}</li>" for s in quotes) + "</ul>")
    else:
        h.append("<p class='muted small'>v6 纖維化引句：無（報告沒有提到纖維化、疤痕或後遺症）。</p>")
    h.append("</div><div class='model blindable'>"
             f"<h3>模型（MIL＋堆疊，train OOF）</h3>{pbar(r)}"
             f"<div class='pnum'>P 陰性 <b>{r.p0:.2f}</b>　P 輕微 <b>{r.p1:.2f}</b>　P 明顯 <b>{r.p2:.2f}</b></div>"
             f"<div class='small muted'>注意力最大值 {J['att_max']:.3f}（平均分配時是 {1 / 192:.4f}）；前 10 個 patch 合計 {J['att_top10_sum']:.2f}</div>"
             f"</div></div>")
    h.append(f"<div class='small muted how'>選層方式：{METH[J['method']]}。報告位置：{req}"
             f"{'；為了涵蓋報告位置，換了一層' if J['swaps'] else ''}。原生層厚 {J['zooms'][2]:.2f} mm，像素 {J['zooms'][0]:.2f} mm。"
             f"{'' if J['heart_left'] else '<b>注意：這例心臟不在影像右側，左右方向可能有誤。</b>'}</div>")
    for lv in J["levels"]:
        k = lv["k"]
        bx = "；".join(f"框 {b['rank'] if b['rank'] else '—'}（{b['lobe']}，注意力 {b['att']:.3f}）" for b in lv["boxes"]) or "（這層沒有前 10 名的 patch）"
        pos = "上肺" if lv["z_frac"] >= .6 else ("下肺" if lv["z_frac"] <= .3 else "中段")
        h.append(f"<div class='lvl'><div class='lvh'><b>第 {k} 層</b>　{pos}（高度 {lv['z_frac']:.2f}，0＝肺底、1＝肺尖）　"
                 f"這層有：{'、'.join(lv['lobes'])}<br><span class='small muted blindable'>{E(bx)}</span></div>"
                 f"<div class='pair'><figure><img loading='lazy' src='img/{tag}_ax{k}_native.jpg' alt='{r.pid} 第 {k} 層 原生'>"
                 f"<figcaption>原生切片（{J['zooms'][2]:.1f} mm）</figcaption></figure>"
                 f"<figure><img loading='lazy' src='img/{tag}_ax{k}_sim5.jpg' alt='{r.pid} 第 {k} 層 5 mm'>"
                 f"<figcaption>模型看到的 5 mm</figcaption></figure></div>"
                 f"<figure class='zoom'><img loading='lazy' src='img/{tag}_ax{k}_zoom.jpg' alt='{r.pid} 第 {k} 層 相鄰切片放大'>"
                 f"<figcaption>放大 80 mm 見方，相鄰原生切片（間隔約 {lv['zoom_step_mm']:.1f} mm，黃框＝中間層）："
                 f"血管會在每張都出現成圓點或管子，條帶／疤痕是一片薄板，跨幾層就消失或接到胸膜</figcaption></figure></div>")
    h.append(f"<figure class='cor'><img loading='lazy' src='img/{tag}_cor.jpg' alt='{r.pid} 冠狀切面'>"
             f"<figcaption>冠狀切面（穿過注意力最高的 patch）。粉紅線＝上面三層的位置；框＝前 10 名 patch 中靠近這個切面的</figcaption></figure>")
    h.append("<div class='judge'><b>你的判讀</b>：<div class='btns'>" +
             "".join(f"<button type='button' data-v='{E(v)}'><kbd>{n}</kbd> {E(v)}</button>" for n, v in JUDGE) +
             "</div><textarea class='note' rows='2' placeholder='備註（例如：看到哪一層、哪個框、為什麼這樣判）'></textarea></div></section>")
    return "\n".join(h)


SVG_BASE = ("<rect x='0' y='0' width='220' height='160' rx='8' fill='#5a5d63'/>"
            "<path d='M108 20 C60 18 22 45 20 90 C19 125 40 145 70 145 C92 145 104 135 104 115 L104 35 Z' fill='#17181b'/>"
            "<path d='M112 20 C160 18 198 45 200 90 C201 125 180 145 150 145 C128 145 116 135 116 115 L116 35 Z' fill='#17181b'/>")


def svg(inner, cap):
    return (f"<figure class='svg'><svg viewBox='0 0 220 160' role='img' aria-label='{E(cap)}'>{SVG_BASE}{inner}</svg>"
            f"<figcaption>{cap}</figcaption></figure>")


S_ATEL = svg("<path d='M30 120 L92 112' stroke='#ddd' stroke-width='2.5' fill='none'/>"
             "<path d='M130 118 Q160 116 190 108' stroke='#ddd' stroke-width='2' fill='none'/>"
             "<circle cx='60' cy='70' r='2' fill='#888'/><circle cx='75' cy='90' r='2.5' fill='#888'/><circle cx='160' cy='80' r='2.5' fill='#888'/>",
             "示意：下肺有細而直、多半水平的線（肺塌陷），周圍肺是正常的黑色，沒有被拉扯")
S_SCAR = svg("<path d='M56 62 L44 48 L36 34 L28 40' stroke='#eee' stroke-width='4' fill='none' stroke-linejoin='round'/>"
             "<path d='M30 36 Q24 42 25 48' stroke='#5a5d63' stroke-width='5' fill='none'/>"
             "<circle cx='58' cy='66' r='4' fill='none' stroke='#eee' stroke-width='1.5'/><circle cx='65' cy='70' r='3' fill='#fff'/>"
             "<path d='M150 40 L170 30 L184 38' stroke='#ddd' stroke-width='2.5' fill='none'/>",
             "示意：上肺有粗細不一、扭曲的條帶，一路接到胸膜，胸膜被拉向內（凹一點）；旁邊可能有被拉寬的氣管（圈）或鈣化點（白點）")
S_ILD = svg("<g stroke='#cfcfcf' stroke-width='1' fill='none'>"
            "<path d='M28 110 l8 -6 l8 6 l8 -6 l8 6 M30 122 l8 -6 l8 6 l8 -6 l8 6 M40 132 l8 -6 l8 6 l8 -6'/>"
            "<path d='M140 110 l8 -6 l8 6 l8 -6 l8 6 M136 122 l8 -6 l8 6 l8 -6 l8 6 M150 132 l8 -6 l8 6 l8 -6'/></g>"
            "<g fill='#17181b' stroke='#eee' stroke-width='1.2'><circle cx='36' cy='136' r='4'/><circle cx='45' cy='139' r='4'/><circle cx='54' cy='140' r='3.5'/>"
            "<circle cx='170' cy='139' r='4'/><circle cx='179' cy='136' r='4'/><circle cx='187' cy='131' r='3.5'/></g>",
            "示意：兩側、胸膜下、偏肺底的網狀細線（網狀變化），最外圍成串的小囊（蜂巢），通常左右都有")
S_LOOK = svg("<path d='M70 60 L60 80 M70 60 L84 78 M60 80 L54 92 M60 80 L66 94' stroke='#bbb' stroke-width='3' fill='none' stroke-linecap='round'/>"
             "<path d='M120 30 Q150 70 186 118' stroke='#ddd' stroke-width='1' fill='none'/>"
             "<path d='M126 26 Q150 18 176 30' stroke='#ddd' stroke-width='4' fill='none'/>"
             "<g fill='#0d0d0f' stroke='#aaa' stroke-width='1'><circle cx='196' cy='70' r='4'/><circle cx='197' cy='80' r='4'/><circle cx='196' cy='90' r='4'/></g>",
             "示意（不是纖維化）：會分叉的血管（左）；又細又平滑、很長的葉間裂（右中）；肺尖帽（右上的粗弧）；肺氣腫的一排薄壁小泡（右緣）")
S_TIP = ("<figure class='svg'><svg viewBox='0 0 330 110' role='img' aria-label='相鄰切片示意'>"
         "<rect width='330' height='110' rx='8' fill='#5a5d63'/>" +
         "".join(f"<rect x='{10 + i * 106}' y='10' width='96' height='80' rx='6' fill='#17181b'/>"
                 f"<circle cx='{40 + i * 106 + i * 4}' cy='{40 + i * 3}' r='4' fill='#ccc'/>"
                 + (f"<path d='M{60 + i * 106} 60 L{100 + i * 106} 52' stroke='#eee' stroke-width='2.5'/>" if i < 2 else "")
                 + f"<text x='{14 + i * 106}' y='104' fill='#eee' font-size='10'>第 {i + 1} 張</text>" for i in range(3)) +
         "</svg><figcaption>示意：血管（圓點）在每一張都在、位置慢慢移動；條帶或肺塌陷（線）只出現在一兩張就不見了</figcaption></figure>")


def ref_links(st):
    return "、".join(f"<a href='#{p}'>{p}</a>" for p in PAGE[PAGE.stratum == st].pid)


nav = "".join(f"<a href='#{r.pid}' class='{SCLS[r.stratum]}' title='{r.volume}'>{r.pid}</a>" for r in PAGE.itertuples())

HTML = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>纖維化灰區判讀</title>
<style>
:root{{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#6b7280;--line:#e3e6eb;--acc:#2f6fdf;
--hi:#ffe3e0;--mid:#fff4d6;--lo:#e3f4e8;--tov:#f3e3ff;--tmi:#e2efff;--tne:#e9ecef;--b0:#7aa58a;--b1:#d9a441;--b2:#c8553d;--sel:#2f6fdf;--selfg:#fff}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#9aa3ae;--line:#2c3038;--acc:#7aa7ff;
--hi:#4a2420;--mid:#43391c;--lo:#1d3a26;--tov:#3a2648;--tmi:#1f3150;--tne:#2a2e33;--sel:#7aa7ff;--selfg:#0b1020}}}}
:root[data-theme="dark"]{{--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#9aa3ae;--line:#2c3038;--acc:#7aa7ff;
--hi:#4a2420;--mid:#43391c;--lo:#1d3a26;--tov:#3a2648;--tmi:#1f3150;--tne:#2a2e33;--sel:#7aa7ff;--selfg:#0b1020}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif}}
.wrap{{max-width:1180px;margin:0 auto;padding:0 16px 40px}}
h1{{font-size:23px;margin:18px 0 6px}} h2{{font-size:18px;margin:0}} h3{{font-size:14.5px;margin:10px 0 4px}}
.lead{{font-size:15px}} .lead li{{margin:3px 0}} .muted{{color:var(--muted)}} .small{{font-size:12.5px}} .mono{{font-family:ui-monospace,Menlo,monospace;font-size:14px;font-weight:400}}
nav{{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:4px;align-items:center}}
nav a{{display:inline-block;min-width:38px;text-align:center;padding:1px 5px;border-radius:6px;text-decoration:none;color:var(--fg);border:1px solid var(--line);font-size:12.5px}}
nav a.done{{outline:2px solid var(--acc)}} nav .sp{{flex:1}} nav button,nav label{{font-size:13px}}
nav button{{padding:4px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
.sHi{{background:var(--hi)}} .sMid{{background:var(--mid)}} .sLo{{background:var(--lo)}} .tOv{{background:var(--tov)}} .tMi{{background:var(--tmi)}} .tNe{{background:var(--tne)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:18px 0;scroll-margin-top:56px}}
.card.cur{{box-shadow:0 0 0 2px var(--acc)}} .card.teach{{border-left:6px solid #9b6fd0}}
.card header{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}} .tag{{font-size:13px;padding:2px 9px;border-radius:999px}} .demo{{font-size:14px}}
.grid2{{display:grid;grid-template-columns:3fr 2fr;gap:16px}} @media (max-width:820px){{.grid2{{grid-template-columns:1fr}}}}
ul.en{{margin:0;padding-left:18px;font-size:13.5px}} .zh{{margin:6px 0;font-size:14px}} .tnote{{background:var(--tov);padding:6px 10px;border-radius:6px;font-size:13.5px;margin:8px 0}}
.pb{{display:flex;height:14px;border-radius:4px;overflow:hidden;border:1px solid var(--line);max-width:360px}} .pb span{{display:block;height:100%}}
.b0{{background:var(--b0)}} .b1{{background:var(--b1)}} .b2{{background:var(--b2)}} .pnum{{font-size:14px;margin:4px 0}}
.how{{margin:8px 0 4px}} .lvl{{border-top:1px dashed var(--line);margin-top:10px;padding-top:8px}} .lvh{{font-size:14px;margin-bottom:6px}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:10px}} @media (max-width:640px){{.pair{{grid-template-columns:1fr}}}}
figure{{margin:0}} figcaption{{font-size:12.5px;color:var(--muted);margin-top:2px}}
img{{width:100%;height:auto;display:block;border-radius:6px;background:#000}} .zoom{{margin-top:8px}} .zoom img{{max-width:900px}}
.cor{{margin-top:12px;max-width:520px}}
.judge{{margin-top:12px;border-top:1px solid var(--line);padding-top:10px}} .btns{{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}}
.btns button{{padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg);cursor:pointer;font-size:14px}}
.btns button.on{{background:var(--sel);color:var(--selfg);border-color:var(--sel)}} kbd{{font-family:ui-monospace,Menlo,monospace;font-size:11px;opacity:.7}}
.note{{width:100%;max-width:640px;padding:6px 8px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);font:inherit;font-size:14px}}
.teachsec .cols{{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}} @media (max-width:820px){{.teachsec .cols{{grid-template-columns:1fr}}}}
.teachsec .box{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px}} .teachsec h3{{font-size:16px;margin-top:0}}
.teachsec ul{{padding-left:18px;margin:4px 0}} figure.svg svg{{width:100%;max-width:330px;height:auto;display:block}}
body.blind .blindable{{visibility:hidden}} body.blind .card:not(.judged) .model{{display:none}}
footer{{margin-top:30px;font-size:13.5px;color:var(--muted);border-top:1px solid var(--line);padding-top:12px}}
.legend span{{display:inline-block;padding:0 8px;border-radius:999px;margin-right:4px;font-size:13px}}
</style></head><body><div class="wrap">
<h1>纖維化後遺症「灰區」影像判讀（CT-RATE train）</h1>
<ul class="lead">
<li><b>灰區是什麼</b>：報告標成陰性（沒寫纖維化），但報告裡寫了<b>線狀／板狀／亞節段／帶狀肺塌陷</b>（linear／plate／subsegmental／band atelectasis）。這種「肺塌陷的線」和「纖維性疤痕／條帶」在影像上很像，所以三類標籤（labels_fib3_v1）把它們遮罩，不拿來訓練。</li>
<li><b>為什麼重要</b>：train 的陰性中有 <b>{n_grey:,}／{n_neg:,}（{n_grey / n_neg:.0%}）</b>是灰區。現行三類頭把灰區的 <b>44%（dev）／41%（train OOF）</b>判成「明顯纖維化」，比真正的輕微類還像明顯；這頁用的 MIL＋堆疊模型在 train 灰區用最大機率判類，也有 <b>{grey_argmax2:.0%}</b> 判成明顯。如果這些其實是疤痕，灰區應該改當陽性；如果真的只是肺塌陷，就是模型被線狀影騙了。</li>
<li><b>這頁要你做的事</b>：看每例的影像，判斷像「肺塌陷」、「疤痕／條帶（輕微）」、「明顯纖維化」，或看不出來。先看下面「怎麼看」和教學範例，再看 24 例灰區。</li>
<li><b>抽樣</b>：全部來自 train（OOF 預測，沒有用 dev、test_locked 或官方 valid）。灰區依模型 P(明顯) 分層：最高 10%（≥{q[.9]:.2f}）抽 12 例、中間（{q[.45]:.2f}–{q[.55]:.2f}）6 例、最低 10%（≤{q[.1]:.2f}）6 例；種子 20261118，每位病人只取一例。灰區的編號 G01–G24 是打亂過的，不照分層排序。</li>
<li><b>圖怎麼讀</b>：肺窗 W1500／L−600。病人右側在影像左側（影像上標 R／L），前方朝上。<span style="color:#d4a800">黃框</span>＝模型注意力第 1 名的 patch，<span style="color:#00a8c8">青框</span>＝第 2–10 名（框是模型一次看的 67 mm 範圍，不是病灶邊界）。每層都有「原生切片」和「模型看到的 5 mm」（把原生切片平均成 5 mm 厚，跟 MIL 訓練時一樣），下面是 5 張相鄰原生切片的放大。</li>
<li><b>盲判</b>：勾右上角「盲判」會藏起模型分數與分層，判完那一例才顯示分數。判讀存在這個瀏覽器（localStorage），按「匯出 CSV」下載。快捷鍵：<kbd>1</kbd>–<kbd>5</kbd> 選判讀、<kbd>n</kbd>／<kbd>p</kbd> 下一例／上一例。</li>
</ul>
<p class="legend small">顏色：<span class="tOv">教學：明顯</span><span class="tMi">教學：輕微</span><span class="tNe">教學：陰性</span>
<span class="sHi">灰區：P(明顯) 最高</span><span class="sMid">灰區：中間</span><span class="sLo">灰區：最低</span></p>
<nav>{nav}<span class="sp"></span><span id="cnt" class="small"></span><label><input type="checkbox" id="blind"> 盲判</label><button id="exp">匯出 CSV</button></nav>

<section class="teachsec" id="howto"><h2 style="margin-top:18px">怎麼看：肺塌陷、疤痕／條帶、明顯纖維化</h2>
<p class="small muted">下面的示意圖是手畫的卡通，用來說明形狀，不是真實影像；真實例子請看教學範例 T01–T12。</p>
<div class="cols">
<div class="box"><h3>肺塌陷（線狀／板狀／亞節段）</h3>{S_ATEL}<ul>
<li>細的線或薄板狀的白影，常在<b>肺底、靠近橫膈</b>，多半接近水平。</li>
<li>周圍的肺是正常的（黑色、紋路整齊）。</li>
<li><b>沒有</b>容積減少合併結構扭曲，<b>沒有</b>牽引性支氣管擴張。</li>
<li>可能是暫時的（呼吸淺、躺著），下次檢查可能就不見。</li></ul></div>
<div class="box"><h3>纖維性疤痕／條帶（輕微）</h3>{S_SCAR}<ul>
<li>粗細不規則的條帶，<b>常一路延伸到胸膜</b>，胸膜被拉扯、往內凹。</li>
<li>常在<b>肺尖、上葉</b>（舊的感染、結核後遺症）。</li>
<li>可能伴隨：結構扭曲、牽引性支氣管擴張（疤痕把旁邊的氣管拉寬）、局部容積減少、附近有鈣化肉芽腫（很白的小點）。</li>
<li>參考：{ref_links("教學範例｜輕微疤痕或條帶")}</li></ul></div>
<div class="box"><h3>明顯纖維化／間質性</h3>{S_ILD}<ul>
<li><b>網狀變化</b>：胸膜下很多交錯的細線，像漁網。</li>
<li><b>蜂巢</b>：最外圍成串、成層的小囊，壁比較厚。</li>
<li><b>牽引性支氣管擴張</b>：周邊的氣管變粗、彎曲。</li>
<li>通常<b>兩側</b>、<b>胸膜下</b>、<b>偏肺底</b>。</li>
<li>參考：{ref_links("教學範例｜明顯纖維化")}</li></ul></div>
<div class="box"><h3>長得像、但不是纖維化</h3>{S_LOOK}<ul>
<li><b>血管</b>：會分叉，翻相鄰切片會一直接續成管子或圓點。</li>
<li><b>葉間裂</b>：很細、很平滑、很長、連續的線。</li>
<li><b>肺尖帽</b>：肺尖胸膜旁一層平滑的增厚，常見於年長者。</li>
<li><b>肺隔旁型肺氣腫</b>：胸膜下一排薄壁的黑泡，只有一層，不像蜂巢那樣成堆。</li>
<li>正常參考：{ref_links("教學範例｜陰性（報告寫肺正常）")}</li></ul></div>
</div>
<div class="box" style="margin-top:16px"><h3>小技巧：翻相鄰切片</h3>{S_TIP}
<p>每層下面的 5 張放大圖就是相鄰切片。血管在每一張都會接下去，成管子或圓點；條帶或疤痕是一片平的板或一條線，通常只在幾張出現，而且常常一端接到胸膜。5 mm 的圖會把細線糊掉或變粗，這就是模型實際看到的樣子，可以比較一下差多少。</p></div>
</section>

<h2 style="margin-top:28px">教學範例（T01–T12）</h2>
<p class="small muted">依報告用詞和模型分數挑選。明顯：間質性或結構扭曲子群、P(明顯) 在該子群前 25%；輕微：條帶／疤痕子群、只在上肺、報告沒寫支氣管擴張／牽引／蜂巢／扭曲／網狀，P(陰性) 在前一半低；陰性：報告寫肺正常、非灰區、P(明顯) 最低 10%。這些是例子，不是標準答案。</p>
{"".join(card(r) for r in teach.itertuples())}
<h2 style="margin-top:28px">灰區（G01–G24）</h2>
{"".join(card(r) for r in grey.itertuples())}
<footer>
<p><b>注意</b>：教學範例是用報告用詞與模型分數挑出來的，只是例子，不是標準答案；報告本身也可能漏寫或寫錯。灰區的「分層」是模型的看法，請以你看到的影像為準。</p>
<p>模型：fibrosis_mil full_c1（ResNet18 patch attention-MIL，5-fold OOF）＋多項 LR 堆疊（R3 三類頭、R2 opt6 v6）。機率是 train OOF：這些病例沒有被它們所在 fold 的模型看過。注意力本來就很分散（單一 patch 最大值中位數約 .024），框只表示「模型比較在意這附近」，不代表病灶就在框裡。</p>
<p>年齡差異：P(明顯) 最高層的中位年齡約 {S[S.stratum == '灰區｜P(明顯) 最高'].age.median():.0f} 歲、最低層約 {S[S.stratum == '灰區｜P(明顯) 最低'].age.median():.0f} 歲。模型分數和年齡相關，年長者的胸膜下變化較多，看的時候請留意。</p>
<p class="small">產生：CT-rate <span class="mono">/media/daikso/Tony/CT-rate/owl18/fibrosis_greyzone_audit/src/</span>（gz_select.py → gz_figs.py → gz_build.py），名單見 cases.csv。</p>
</footer>
</div>
<script>
const K='fib_greyzone_audit_v1';
let S={{}}; try{{S=JSON.parse(localStorage.getItem(K)||'{{}}')||{{}}}}catch(e){{S={{}}}}
function save(){{try{{localStorage.setItem(K,JSON.stringify(S))}}catch(e){{}} mark();}}
const cards=[...document.querySelectorAll('.card')];
function mark(){{let n=0;document.querySelectorAll('nav a').forEach(a=>{{const id=a.getAttribute('href').slice(1);const d=!!(S[id]&&S[id].j);a.classList.toggle('done',d);if(d)n++;}});
  cards.forEach(c=>c.classList.toggle('judged',!!(S[c.dataset.id]&&S[c.dataset.id].j)));
  document.getElementById('cnt').textContent='已判 '+n+'／'+cards.length;}}
function setJ(c,v){{const id=c.dataset.id;S[id]=Object.assign(S[id]||{{}},{{j:v,t:new Date().toISOString()}});
  c.querySelectorAll('.btns button').forEach(b=>b.classList.toggle('on',b.dataset.v===v));save();}}
cards.forEach(c=>{{const id=c.dataset.id,s=S[id]||{{}};
  c.querySelectorAll('.btns button').forEach(b=>{{if(s.j===b.dataset.v)b.classList.add('on');b.addEventListener('click',()=>{{cur=cards.indexOf(c);setJ(c,b.dataset.v);hl();}});}});
  const t=c.querySelector('.note');if(s.n)t.value=s.n;t.addEventListener('input',()=>{{S[id]=Object.assign(S[id]||{{}},{{n:t.value}});save();}});
  t.addEventListener('focus',()=>{{cur=cards.indexOf(c);hl();}});}});
let cur=0;
function hl(){{cards.forEach((c,i)=>c.classList.toggle('cur',i===cur));}}
function go(i){{cur=Math.max(0,Math.min(cards.length-1,i));hl();cards[cur].scrollIntoView({{behavior:'smooth',block:'start'}});}}
function nearest(){{let best=0,bd=1e9;cards.forEach((c,i)=>{{const d=Math.abs(c.getBoundingClientRect().top-60);if(c.getBoundingClientRect().top<window.innerHeight*0.5&&d<bd){{bd=d;best=i;}}}});return best;}}
let scT;window.addEventListener('scroll',()=>{{clearTimeout(scT);scT=setTimeout(()=>{{cur=nearest();hl();}},120);}});
document.addEventListener('keydown',e=>{{if(e.target.closest('textarea,input')||e.metaKey||e.ctrlKey||e.altKey)return;
  const c=cards[cur];if(/^[1-5]$/.test(e.key)){{const b=c.querySelectorAll('.btns button')[+e.key-1];setJ(c,b.dataset.v);}}
  else if(e.key==='n'){{go(cur+1);}}else if(e.key==='p'){{go(cur-1);}}}});
const bl=document.getElementById('blind');try{{bl.checked=localStorage.getItem(K+'_blind')==='1'}}catch(e){{}}
function applyBlind(){{document.body.classList.toggle('blind',bl.checked);try{{localStorage.setItem(K+'_blind',bl.checked?'1':'0')}}catch(e){{}}}}
bl.addEventListener('change',applyBlind);applyBlind();mark();hl();
document.getElementById('exp').onclick=()=>{{const rows=[['page_id','volume','stratum','p_neg','p_mild','p_overt','judgement','note','time']];
  cards.forEach(c=>{{const s=S[c.dataset.id]||{{}};const p=c.dataset.p.split(',');rows.push([c.dataset.id,c.dataset.vol,c.dataset.stratum,p[0],p[1],p[2],s.j||'',s.n||'',s.t||'']);}});
  const csv=rows.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+csv],{{type:'text/csv'}}));a.download='fibrosis_greyzone_judgements.csv';
  document.body.appendChild(a);a.click();a.remove();}};
</script></body></html>"""
open(OUT / "index.html", "w", encoding="utf-8").write(HTML)
print("wrote", OUT / "index.html", len(HTML) // 1024, "KB;", len(PAGE), "cases")
