"""nodule_audit：fig_info.jsonl + figs/ + 初判 -> index.md、index.html（圖片 base64 內嵌，自足）。"""
import base64
import html
import json
import sys
from pathlib import Path

D = Path(sys.argv[1])          # 含 fig_info.jsonl、sample_summary.json、figs/（或 af/）
FIGS = Path(sys.argv[2])
OUT = Path(sys.argv[3])

# 初判（Claude 看圖＋報告；最終由使用者判讀）
J = {
    1: ("a", "報告 RUL 最大約 5 mm（多發毫米結節）；原生在 RUL 胸膜下抓到 5.1 mm（另 LUL 5.7 mm），5 mm 模擬上幾乎看不出 → 臨界 5 mm 結節被厚切稀釋"),
    2: ("c", "報告明寫 calcific nodule（RUL 後段 5 mm）；薄切片是高密度鈣化點 → 鈣化肉芽腫；5 mm 上仍見亮點但偵測器沒抓"),
    3: ("a", "7 mm 毛玻璃結節（RUL）；原生抓到但只量 4.7 mm，5 mm 上幾乎消失 → 薄切片看得到的真結節（毛玻璃型）"),
    4: ("a", "報告多處「5 mm」非特異結節；原生在 LLL 外側胸膜下抓到 3.9 mm，5 mm 上模糊 → 臨界大小，報告 5 mm 可能偏大"),
    5: ("不確定", "標籤疑誤：報告寫 nodules smaller than 5 mm，v2 卻標成 5 mm 確定；原生 LUL 胸膜下 3.2 mm"),
    6: ("a", "5.9 mm RUL 尖後段；原生同位置 4.3 mm，5 mm 上變淡 → 真結節被稀釋"),
    7: ("a", "up to 6 mm（RML／RLL 前）；原生 3.7 mm（標 RLL，近 RML 邊界），5 mm 上只剩淡斑"),
    8: ("c", "報告 calcified nonspecific nodule 5 mm（RUL 前段）；薄切片高密度 → 鈣化肉芽腫"),
    9: ("a", "5 mm 胸膜下結節（LLL 外基底段）；原生 3.7 mm 貼胸膜，5 mm 上幾乎融進胸壁"),
    10: ("c", "c?（疤痕相關）：報告說 6.2 mm 結節「與纖維肺塌陷區分不開」、印象寫 nodule on sequelae；原生在側胸膜下帶狀病灶上抓到 4.8 mm"),
    11: ("b", "8.5 mm 毛玻璃結節（RUL 肺尖、氣管旁），印象疑 COVID 肺炎早期；兩種解析度都沒抓 → 毛玻璃型（也可能是發炎）；6 張切片未涵蓋到"),
    12: ("不確定", "標籤疑誤：報告只寫 nodules less than 5 mm；原生只有次閾值 p=.31 一點（附加列）"),
    13: ("b", "6 mm 毛玻璃結節（RLL 外基底段）；兩種解析度都沒抓 → 毛玻璃型；6 張切片未涵蓋到"),
    14: ("b", "5.6 mm 胸膜下結節（RLL 後基底段），另有 LLL 鈣化結節；兩者都沒抓 → 胸膜下型"),
    15: ("不確定", "標籤疑誤：句子「Active infiltration or mass lesion was detected」很可能是否定句被翻掉，v2 據此升級為 mass；6 張切片未見明確腫塊"),
    16: ("c", "c（或 b）：7 mm 結節位於右側小葉間裂上，報告疑肺內淋巴結（裂隙旁結節）；兩種解析度都沒抓"),
    17: ("b", "5 mm 毛玻璃結節（RML 前胸膜下），另 2 mm；兩者都沒抓 → 毛玻璃＋胸膜下"),
    18: ("c", "非肺部標的：「segment 4B」是肝臟 4B 段（多發性骨髓瘤／肝轉移），24 mm 是肝病灶，被當成肺結節"),
    19: ("不確定", "標籤疑誤：報告兩處都寫 smaller than 5 mm，其中一顆疑淋巴結（右大葉間裂）"),
    20: ("b", "5 mm 胸膜下結節（RLL 上段）伴周圍毛玻璃（halo），另 2 mm；兩種解析度都沒抓"),
    21: ("不確定", "偵測已抓到、下游沒採信：RML 5 mm 那顆原生（7.1 mm，標 RUL）與 5 mm 都有抓到；另 60×28 mm 腫塊（b 型）原生沒抓，5 mm 只在 LLL 脊椎旁抓到 20 mm（報告寫 RLL 但貼降主動脈，左右可能寫反）"),
    22: ("不確定", "標籤疑誤：報告只寫 a few nodules smaller than 5 mm；偵測器在兩側抓到十餘顆 6–12 mm 胸膜下低密度元件，模型判陰性其實與報告一致"),
    23: ("b", "b?：報告 RLL 前段 5 mm、LLL 外側 6 mm；最大元件 70／65 mm 都在肺外（心臟、上腹部假陽性），肺內只有 LUL 肺門旁 3 mm（像血管）→ 報告的兩顆在兩種解析度都沒被抓到"),
    24: ("c", "報告的 5 mm 結節緊貼 RML 縱膈旁實質化，其餘 2–4 mm；偵測器抓到的是 LLL 後基底實質化／支氣管擴張（16 mm）和縱膈結構（39 mm，肺外）→ 標的不是孤立典型結節"),
    25: ("a", "RUL 6 mm 結節：原生在 RUL 抓到但只量 3.7 mm，5 mm 上變淡；5 mm 唯一的偵測反而是左肺門 27 mm（中央／肺門結構）"),
    26: ("c", "兩側大範圍實質化（肺炎／水腫樣），報告只寫「6 mm in series 2 image 93 LLL」；偵測器抓到的是 60 mm 實質化 → 6 mm 標的在瀰漫病變中難辨"),
    27: ("不確定", "偵測已抓到、下游沒採信：報告最大 5 mm（RLL 上段），另有雙側胸膜下毛玻璃結節樣密度；兩種解析度都在 RLL 抓到 7.6／10.9 mm 等十餘顆"),
    28: ("a", "RUL 前段 7 mm 新發結節（轉移病人）：原生只量到 2.3 mm（嚴重低估），5 mm 上變淡；5 mm 的 9.2 mm 偵測落在右側大量積液／塌陷區"),
    29: ("a", "RUL 尖段胸膜下 9 mm：原生 5.7 mm，5 mm 只剩 1.9 mm；另右側大量積液／塌陷，最大元件 41 mm 在肺外"),
    30: ("不確定", "偵測已抓到、下游沒採信：LLL 後基底 23×14 mm 貼胸膜不規則結節，原生 14 mm、5 mm 15 mm 都抓到；P(確定) 0.116，略低於門檻 0.171（另有 T12–L3 脊椎旁腫塊）"),
}

info = [json.loads(l) for l in open(D / "fig_info.jsonl")]
info = sorted({i["no"]: i for i in info}.values(), key=lambda x: x["no"])
summ = json.load(open(D / "sample_summary.json"))
SZH = {"S1": "1 5 mm 無／原生 ≥5 mm（含補）", "S2": "2 5 mm 無／原生無", "S3": "3 5 mm 有 ≥5 mm／仍判陰性"}


def esc(s):
    return html.escape(str(s))


def short_q(i, n=2, L=160):
    q = i["v6q"][:n] or i["en"][:n]
    return " / ".join(x[:L] + ("…" if len(x) > L else "") for x in q)


def size_str(i):
    s = "—" if i["size_mm"] is None else f"{i['size_mm']:g} mm"
    return f"{s}；{i['rep_lobes']}" + ("；upgraded mass" if i["upgraded_mass"] else "")


# ---------------- index.md
md = ["# 肺結節最終模型（f3b）漏判抽查：報告確定、模型判陰性", "",
      "- 母體：train OOF 中 v2 標籤＝確定、f3b（Youden 規則 tA=0.5096、tB=0.1712）判陰性，共 "
      f"{summ['n_population']} 例；其中同時有原生 1.5 mm 偵測（nodule_feats）和 5 mm 偵測（cases_t5）的 {summ['n_with_native_and_t5']} 例為抽樣母體。",
      f"- 抽樣：隨機種子 {summ['seed']}，清單 sample.csv。分層池大小：{json.dumps(summ['pools'], ensure_ascii=False)}。",
      "- 分層定義：5 mm「無偵測」＝5 mm 輸入沒有任何 argmax 結節元件；「有偵測」＝有 ≥5 mm 元件。",
      "  第 1 層（5 mm 無、原生 ≥5 mm）只有 2 例，所以用「5 mm 無、原生 3–5 mm」補 8 例（標成 1'）。",
      "- 圖：肺窗 W1500／L−600，放射科慣例（病人右側在影像左側）。原生偵測輪廓由 nodule_feats 的稀疏機率圖（p≥0.1）重建，原生→ft_cache C 網格的對位誤差約 ±1–2 voxel。",
      "- 置中規則：報告肺葉內最大顆 > 肺內最大顆（中心 ±3 voxel 內有肺葉遮罩）> 全部最大顆；5 mm 最大顆離原生置中點 >15 mm 而且比較大時，會加一列附加列。",
      "- 原生和 5 mm 都沒有偵測時：在報告肺葉範圍內等距取 6 張 1.5 mm 軸狀切面（沒寫肺葉就取整個肺）；原生有次閾值點（p≥0.1）時會加一列放大圖。",
      "- 每例的完整報告節錄和全部偵測元件清單在 figs/NN_*.txt。",
      "- **「初判」是 Claude 看圖和報告後的初步判斷，只供參考，最終以使用者判讀為準；初判的統計不是結論。**",
      "  a＝5 mm 漏、薄切片看得到的真結節；b＝薄切片也漏的非典型（毛玻璃、胸膜下、大腫塊等）；c＝報告標的不是典型肺結節（鈣化、肺外、疤痕、實質化）；",
      "  不確定＝含「標籤疑誤（報告其實寫 <5 mm 或否定句）」和「偵測已抓到、是下游分類器沒採信」兩種情況。", "",
      "| 編號 | 分層 | 圖檔 | 報告大小與肺葉 | 原生／5 mm 偵測 | P(確定) | 報告引句 | 初判（Claude） | 判讀（使用者填） |",
      "|---|---|---|---|---|---|---|---|---|"]
for i in info:
    j, why = J[i["no"]]
    cell = lambda s: str(s).replace("|", "／").replace("\n", " ")
    md.append(f"| {i['no']} | {cell(i['stratum_zh'])} | [{i['fig']}](figs/{i['fig']}) | {cell(size_str(i))} | 原生：{cell(i['nat'])}<br>5 mm：{cell(i['t5'])} | "
              f"{i['P2']:.3f} | {cell(short_q(i))} | **{j}**：{cell(why)} |  |")
(OUT / "index.md").write_text("\n".join(md) + "\n", encoding="utf-8")

# ---------------- index.html
def comps_html(L):
    if not L:
        return "<span class='muted'>無</span>"
    rows = "".join(f"<tr><td>{d['d']}</td><td>{d['p']}</td><td>{esc(d['lobe'])}{'' if d['inlung'] else '（肺外）'}</td><td>{d['hu']}</td>"
                   f"<td>{d['zyx'][0]}</td></tr>" for d in L)
    return f"<table class='mini'><tr><th>mm</th><th>p</th><th>肺葉</th><th>HU</th><th>z</th></tr>{rows}</table>"


cards = []
for i in info:
    j, why = J[i["no"]]
    b64 = base64.b64encode((FIGS / i["fig"]).read_bytes()).decode()
    q6 = "".join(f"<li>{esc(x)}</li>" for x in i["v6q"]) or "<li class='muted'>（無）</li>"
    qe = "".join(f"<li>{esc(x)}</li>" for x in i["en"]) or "<li class='muted'>（無）</li>"
    cards.append(f"""
<section class="card" id="c{i['no']}" data-no="{i['no']}" data-vol="{esc(i['volume'])}">
  <header><h2>#{i['no']:02d} <span class="mono">{esc(i['volume'])}</span></h2>
    <span class="tag s{i['stratum']}">{esc(i['stratum_zh'])}</span></header>
  <div class="meta">
    <div><b>報告</b>：{esc(size_str(i))}；subtype {esc(i['subtype'])}</div>
    <div><b>原生 1.5 mm</b>：{esc(i['nat'])}</div>
    <div><b>5 mm</b>：{esc(i['t5'])}</div>
    <div><b>模型</b>：P(確定) {i['P2']:.3f}　P(可能) {i['P1']:.3f}　P(陰性) {i['P0']:.3f}</div>
  </div>
  <img loading="lazy" src="data:image/png;base64,{b64}" alt="#{i['no']} {esc(i['volume'])}">
  <div class="cols">
    <div><h3>v6 引句</h3><ul>{q6}</ul><h3>英文報告（含 nodule／mass／lesion 的句子）</h3><ul>{qe}</ul></div>
    <div><h3>原生偵測元件</h3>{comps_html(i['comps_nat'])}<h3>5 mm 偵測元件</h3>{comps_html(i['comps_t5'])}</div>
  </div>
  <div class="judge">
    <div class="claude"><b>Claude 初判：{esc(j)}</b>　{esc(why)}<div class="muted small">（看圖和報告的初步判斷，最終以你的判讀為準）</div></div>
    <div class="user"><b>你的判讀</b>：
      {''.join(f'<label><input type="radio" name="j{i["no"]}" value="{v}"> {v}</label>' for v in ["a", "b", "c", "標籤錯", "已偵測/下游", "不確定"])}
      <input type="text" class="note" placeholder="備註" name="n{i['no']}">
    </div>
  </div>
</section>""")

nav = "".join(f"<a href='#c{i['no']}' class='s{i['stratum']}' title='{esc(i['volume'])}'>{i['no']}</a>" for i in info)
page = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>肺結節漏判抽查</title>
<style>
:root{{--bg:#f6f7f9;--fg:#1d2330;--card:#fff;--muted:#6b7280;--line:#e3e6eb;--acc:#2f6fdf;--s1:#e8f0ff;--s2:#fff1e6;--s3:#eaf7ee}}
@media (prefers-color-scheme: dark){{:root{{--bg:#14161a;--fg:#e6e8ec;--card:#1d2026;--muted:#9aa3ae;--line:#2c3038;--acc:#7aa7ff;--s1:#1f2a40;--s2:#3a2a1d;--s3:#1d3326}}}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,"PingFang TC","Noto Sans TC",sans-serif}}
.wrap{{max-width:1240px;margin:0 auto;padding:16px}}
h1{{font-size:22px;margin:8px 0 4px}} .intro{{color:var(--muted);font-size:14px}} .intro li{{margin:2px 0}}
nav{{position:sticky;top:0;z-index:5;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line);display:flex;flex-wrap:wrap;gap:4px;align-items:center}}
nav a{{display:inline-block;min-width:30px;text-align:center;padding:2px 6px;border-radius:6px;text-decoration:none;color:var(--fg);border:1px solid var(--line)}}
nav a.done{{outline:2px solid var(--acc)}} nav button{{margin-left:auto;padding:4px 10px;border-radius:6px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}}
.sS1{{background:var(--s1)}} .sS2{{background:var(--s2)}} .sS3{{background:var(--s3)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:18px 0}}
.card header{{display:flex;gap:10px;align-items:center;flex-wrap:wrap}} .card h2{{font-size:18px;margin:0}}
.tag{{font-size:13px;padding:2px 8px;border-radius:999px}} .mono{{font-family:ui-monospace,Menlo,monospace}}
.meta{{font-size:14px;margin:8px 0}} img{{width:100%;height:auto;border:1px solid var(--line);border-radius:6px;background:#fff}}
.cols{{display:grid;grid-template-columns:3fr 2fr;gap:16px;font-size:13.5px}} @media (max-width:800px){{.cols{{grid-template-columns:1fr}}}}
.cols h3{{font-size:14px;margin:10px 0 4px}} .cols ul{{margin:0;padding-left:18px}}
table.mini{{border-collapse:collapse;font-size:12.5px}} table.mini td,table.mini th{{border:1px solid var(--line);padding:1px 6px;text-align:right}}
.judge{{margin-top:10px;border-top:1px dashed var(--line);padding-top:8px;display:grid;gap:6px}}
.claude{{font-size:14px}} .user label{{margin-right:10px;white-space:nowrap}} .note{{width:min(420px,100%);padding:3px 6px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg)}}
.muted{{color:var(--muted)}} .small{{font-size:12px}}
</style></head><body><div class="wrap">
<h1>肺結節最終模型（f3b）漏判抽查：報告確定、模型判陰性（30 例）</h1>
<ul class="intro">
<li>母體：train OOF 中 v2＝確定、f3b 判陰性 {summ['n_population']} 例；同時有原生 1.5 mm 與 5 mm 偵測的 {summ['n_with_native_and_t5']} 例中分層抽樣（種子 {summ['seed']}）。</li>
<li>第 1 層（5 mm 無、原生 ≥5 mm）只有 2 例，用「5 mm 無、原生 3–5 mm」補 8 例（1'）。第 2 層：兩種解析度都沒偵測。第 3 層：5 mm 有 ≥5 mm 元件、模型仍判陰性。</li>
<li>圖：肺窗 W1500／L−600，病人右側在影像左側。紅實線＝原生 p≥.5；橘虛線＝原生 p≥.3；青色圈＝5 mm 偵測；黃框＝放大範圍；黃細線＝報告肺葉範圍；洋紅＝原生次閾值點。</li>
<li><b>Claude 初判只供參考，最終以你的判讀為準；初判的統計不是結論。</b>你的判讀會存在這個瀏覽器（localStorage），可以按右上角「匯出 CSV」。</li>
</ul>
<nav>{nav}<button id="exp">匯出 CSV</button></nav>
{''.join(cards)}
</div>
<script>
const K='nodule_audit_v1';
let S={{}}; try{{S=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{S={{}}}}
function save(){{try{{localStorage.setItem(K,JSON.stringify(S))}}catch(e){{}} mark();}}
function mark(){{document.querySelectorAll('nav a').forEach(a=>{{const n=a.getAttribute('href').slice(2);a.classList.toggle('done',!!(S[n]&&S[n].j));}});}}
document.querySelectorAll('.card').forEach(c=>{{const n=c.dataset.no;const s=S[n]||{{}};
  c.querySelectorAll('input[type=radio]').forEach(r=>{{if(s.j===r.value)r.checked=true;r.addEventListener('change',()=>{{S[n]=Object.assign(S[n]||{{}},{{j:r.value}});save();}});}});
  const t=c.querySelector('.note'); if(s.n)t.value=s.n; t.addEventListener('input',()=>{{S[n]=Object.assign(S[n]||{{}},{{n:t.value}});save();}});}});
mark();
document.getElementById('exp').onclick=()=>{{let rows=[['no','volume','user_judgment','note']];
  document.querySelectorAll('.card').forEach(c=>{{const n=c.dataset.no,s=S[n]||{{}};rows.push([n,c.dataset.vol,s.j||'',(s.n||'').replace(/"/g,'""')]);}});
  const csv=rows.map(r=>r.map(x=>'"'+x+'"').join(',')).join('\\n');
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+csv],{{type:'text/csv'}}));a.download='nodule_audit_judgments.csv';a.click();}};
</script></body></html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
print("ok", len(info), (OUT / "index.html").stat().st_size / 2**20, "MB")
