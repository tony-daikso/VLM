#!/usr/bin/env python3
"""New token-route arm(s) vs the existing method-4 arms on val600 -> markdown (Chinese names) + success check.

usage (Spark):
  python compare.py --new X1=results/X1_val600 [--new X2=...] [--out compare.md]
  baselines default to <E>/baselines/{T_gt,P_gt,T_unit_gt_pil,T_unit_gt_pil_attr}_val600 (metrics.json from the A6000
  backup; attr_per_case.jsonl rebuilt from the same cached extractions by attr_table.py).
Each arm dir needs metrics.json; attr_per_case.jsonl (from eval_arm.sh / attr_table.py) enables the paired bootstrap.

Success check (per new arm; user's criteria 11-24):
  side (腎水腫側別) >= 70%; level (骨折椎體節段, exact set) >= 25%; macro F1 (owl, strict) >= .64;
  >= 3 of the 5 held-out attributes clearly above A+ (T_unit_gt_pil): one-sided Fisher exact p < .05 on the
  correct / total counts AND paired case bootstrap (10,000 resamples of the 600 cases) one-sided p < .05.
Aggregates only: no ids, no report text.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
E_DEFAULT = HERE.parent
DISEASES = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
            "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis",
            "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除術後", "splenomegaly": "脾腫大",
      "hydronephrosis": "腎水腫", "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化",
      "osteopenia": "骨質減少", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
      "free_air": "腹腔游離氣體", "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "fracture": "骨折"}
ATTRS = [("hydronephrosis", "side", "側別"), ("fracture", "levels", "椎體節段"),
         ("ascites", "hemorrhagic", "出血性"), ("appendicitis", "perforated", "穿孔"),
         ("biliary_ductal_dilation", "site", "部位"), ("fracture", "sites", "骨折部位"),
         ("fracture", "sites_nonvert", "骨折部位－非椎體"), ("fracture", "sites_vert", "骨折部位－椎體"),
         ("bowel_obstruction", "type", "類型"),
         ("hydronephrosis", "grade", "程度"), ("hepatic_steatosis", "grade", "程度"),
         ("splenomegaly", "length_cm", "脾臟長度（±1 cm）"), ("abdominal_aortic_aneurysm", "diameter_cm", "直徑（±0.3 cm）"),
         ("abdominal_aortic_aneurysm", "repaired", "已修補"), ("biliary_ductal_dilation", "cbd_mm", "總膽管徑（±2 mm）"),
         ("ascites", "amount", "量"), ("appendicitis", "appendicolith", "糞石"), ("free_air", "postoperative", "術後"),
         ("gallstones", "calcified", "鈣化"), ("atherosclerosis", "grade", "程度"),
         ("atherosclerosis", "aortoiliac", "主髂動脈"), ("fracture", "vertebral_compression", "椎體壓迫性"),
         ("fracture", "acute", "急性／陳舊")]
HELD_OUT = [("ascites", "hemorrhagic"), ("appendicitis", "perforated"), ("biliary_ductal_dilation", "site"),
            ("fracture", "sites_nonvert"), ("bowel_obstruction", "type")]
# 骨折部位 (11-24): X2/X3 get per-vertebra fracture aux labels -> only the NON-vertebral part (rib / sacrum / pelvis /
# hip_femur / other) is held out and enters the success check; the combined number and the vertebral part are shown.
SITE_TAGS = {("fracture", "sites"): "held-out 合計（僅供參考）",
             ("fracture", "sites_vert"): "椎體部分（X2/X3 有椎體輔助標籤，不算 held-out）",
             ("fracture", "sites_nonvert"): "held-out（判準只用這一項）"}
SIDE, LEVEL = ("hydronephrosis", "side"), ("fracture", "levels")
REF = "A+"
BASELINES = [("T-gt", "T_gt_val600"), ("P_gt", "P_gt_val600"), ("A+", "T_unit_gt_pil_val600"),
             ("T_unit_gt_pil_attr", "T_unit_gt_pil_attr_val600")]
NB = 10000


class Arm:
    def __init__(self, name, d):
        self.name, self.dir = name, Path(d)
        self.m = json.load(open(self.dir / "metrics.json"))
        self.attr = {(r["disease"], r["field"]): r for r in self.m["attributes"]}
        pc = self.dir / "attr_per_case.jsonl"
        self.pc = {}
        if pc.exists():
            for l in open(pc):
                r = json.loads(l)
                self.pc[r.pop("case_id")] = r

    def count(self, k):
        if k not in self.attr:                      # split attributes: from the per-case flags only
            ks = f"{k[0]}.{k[1]}"
            if not self.pc or ks not in next(iter(self.pc.values())):
                return 0, 0
            return sum(r[ks][2] for r in self.pc.values()), sum(r[ks][0] for r in self.pc.values())
        r = self.attr[k]
        n = r["ref_stated"]
        return (round(r["acc"] * n) if n else 0), n

    def pres(self, disease, key="F1"):
        for r in self.m["presence"]:
            if r["definition"] == "owl" and r["mode"] == "strict" and r["disease"] == disease:
                return r[key]
        return float("nan")

    def crit(self):
        return next(r for r in self.m["critical"] if r["disease"] == "ALL")


def pct(k, n):
    return f"{100 * k / n:.1f}%（{k}/{n}）" if n else "—"


def paired_boot(a, b, key, seed=20261124):
    """one-sided p for acc(a) > acc(b) on the attribute `key`, resampling the shared cases; + 95% CI of the diff."""
    ks = f"{key[0]}.{key[1]}"
    ids = sorted(set(a.pc) & set(b.pc))
    if not ids:
        return None
    A = np.array([a.pc[c][ks] for c in ids], float)    # [n, 5]: elig, gen_stated, exact, within, gen_only
    B = np.array([b.pc[c][ks] for c in ids], float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(NB):
        ix = rng.integers(0, len(ids), len(ids))
        na, nb = A[ix, 0].sum(), B[ix, 0].sum()
        if na == 0 or nb == 0:
            continue
        d.append(A[ix, 2].sum() / na - B[ix, 2].sum() / nb)
    d = np.array(d)
    return dict(p=float((d <= 0).mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                n_shared=len(ids))


def fisher_gt(ka, na, kb, nb):
    if not na or not nb:
        return float("nan")
    return float(fisher_exact([[ka, na - ka], [kb, nb - kb]], alternative="greater")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", action="append", default=[], help="NAME=DIR (repeatable)")
    ap.add_argument("--base-root", default=str(E_DEFAULT / "baselines"))
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base = [Arm(n, Path(a.base_root) / d) for n, d in BASELINES]
    new = [Arm(*s.split("=", 1)) for s in a.new]
    arms = base + new
    ref = next(x for x in base if x.name == REF)
    nm = lambda x: f"**{x.name}**" if x in new else x.name  # noqa: E731
    L = ["# 方法四 token-route 組別 vs 既有組別（Qwen 反抽，val600）", "",
         "評估：同一支 evaluate.py（Qwen3.8-27B-FP8，temperature 0，max_tokens 6000）、同一批 600 例、同一份標籤；test 未讀取。", ""]
    # ---- disease level
    L += ["## 疾病層級", "", "| 指標 | " + " | ".join(nm(x) for x in arms) + " |", "|---" * (len(arms) + 1) + "|"]
    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(x) for x in arms) + " |")
    row("Qwen 失敗例數", lambda x: str(x.m["qwen"]["n_failed_or_unlabelled"]))
    row("macro 敏感度", lambda x: f"{x.pres('ALL_macro', 'sens'):.3f}")
    row("macro 特異度", lambda x: f"{x.pres('ALL_macro', 'spec'):.3f}")
    row("macro F1（owl）", lambda x: f"{x.pres('ALL_macro'):.3f}")
    row("micro F1（owl）", lambda x: f"{x.pres('ALL_micro'):.3f}")
    row(f"關鍵錯誤率（/{ref.crit()['ref_pos']:,}）", lambda x: f"{100 * x.crit()['critical_rate']:.1f}%（{x.crit()['critical']}）")
    row(f"漏寫率（/{ref.crit()['ref_pos']:,}）", lambda x: f"{100 * x.crit()['omission_rate']:.1f}%（{x.crit()['omitted']}）")
    st = lambda x, k, nd=3: f"{x.m['style'][k]:.{nd}f}" if k in x.m.get("style", {}) else "—"  # noqa: E731
    row("BLEU-4／ROUGE-L／BERTScore F", lambda x: f"{st(x, 'BLEU-4')}／{st(x, 'ROUGE-L')}／{st(x, 'BERTScore_F')}")
    row("平均字數（生成／參考）", lambda x: f"{st(x, 'mean_words_gen', 1)}／{st(x, 'mean_words_ref', 1)}")
    L += ["", "## 各疾病 F1（owl，strict）", "", "| 疾病 | " + " | ".join(nm(x) for x in arms) + " |",
          "|---" * (len(arms) + 1) + "|"]
    for d in DISEASES:
        row(ZH[d], lambda x, d=d: f"{x.pres(d):.3f}")
    # ---- attributes
    L += ["", "## 21 個屬性逐項對照（Qwen，val600）", "",
          "正確率分母＝參考與生成都陽性、且參考有寫該屬性的病例；生成沒寫算錯（定義同 RESULTS_interim.md）。"
          "粗體列：側別、椎體節段，以及 5 個 held-out 屬性（不給任何監督）。"
          "骨折部位拆成椎體／非椎體（肋骨、薦骨、骨盆、髖股骨、其他）：X2/X3 有逐椎體骨折輔助標籤，椎體部分不再是 held-out，"
          "成功判準只用非椎體部分；合計數字照舊列出。椎體＝參考有椎體時生成也寫了椎體；非椎體＝參考有非椎體部位時，"
          "生成的非椎體部位集合與參考完全相同（生成沒寫算錯）。", "",
          "| 疾病 | 屬性 | 標記 | " + " | ".join(nm(x) for x in arms) + " |", "|---" * (len(arms) + 3) + "|"]
    for d, f, lab in ATTRS:
        k = (d, f)
        tag = SITE_TAGS.get(k) or ("held-out" if k in HELD_OUT else ("重點" if k in (SIDE, LEVEL) else ""))
        cells = [pct(*x.count(k)) for x in arms]
        if tag:
            L.append(f"| **{ZH[d]}** | **{lab}** | {tag} | " + " | ".join(f"**{c}**" for c in cells) + " |")
        else:
            L.append(f"| {ZH[d]} | {lab} | | " + " | ".join(cells) + " |")
    # ---- success check
    L += ["", "## 成功判準（新組別）", "",
          "側別 ≥ 70%；椎體節段 ≥ 25%；macro F1 ≥ .64；5 個 held-out 屬性中至少 3 個明顯高於 A+"
          "（單尾 Fisher exact p < .05，且成對 bootstrap 10,000 次單尾 p < .05，兩者都要成立）。"
          "骨折部位在判準中只用非椎體部分（X2/X3 有椎體輔助標籤）。", ""]
    for x in new:
        ks, ns = x.count(SIDE)
        kl, nl = x.count(LEVEL)
        f1 = x.pres("ALL_macro")
        L += [f"### {x.name}", "", "| 判準 | 結果 | 門檻 | 通過 |", "|---|---|---|---|",
              f"| 腎水腫側別 | {pct(ks, ns)} | ≥ 70% | {'是' if ns and ks / ns >= .70 else '否'} |",
              f"| 骨折椎體節段 | {pct(kl, nl)} | ≥ 25% | {'是' if nl and kl / nl >= .25 else '否'} |",
              f"| macro F1（owl） | {f1:.3f} | ≥ .64 | {'是' if f1 >= .64 else '否'} |"]
        hl = ["", "| held-out 屬性 | A+ | " + x.name + " | 差 | Fisher p（單尾） | bootstrap p（單尾） | 差的 95% CI | 明顯高於 A+ |",
              "|---|---|---|---|---|---|---|---|"]
        n_win = 0
        for k in HELD_OUT:
            al = next(l for d, f, l in ATTRS if (d, f) == k)
            lab = al if al.startswith(ZH[k[0]]) else ZH[k[0]] + al
            ka, na = x.count(k)
            kb, nb = ref.count(k)
            pf = fisher_gt(ka, na, kb, nb)
            bs = paired_boot(x, ref, k) if x.pc and ref.pc else None
            win = (pf < .05) and (bs is not None and bs["p"] < .05)
            n_win += int(win)
            diff = (ka / na if na else float("nan")) - (kb / nb if nb else float("nan"))
            bsp = f"{bs['p']:.4f}" if bs else "無逐例資料"
            ci = f"[{100 * bs['lo']:+.1f}, {100 * bs['hi']:+.1f}] 點" if bs else "—"
            note = "" if bs is None or (pf < .05) == (bs["p"] < .05) else "（兩檢定不一致）"
            hl.append(f"| {lab} | {pct(kb, nb)} | {pct(ka, na)} | {100 * diff:+.1f} 點 | {pf:.4f} | {bsp} | {ci} | "
                      f"{'是' if win else '否'}{note} |")
        L.append(f"| held-out 明顯高於 A+ 的個數 | {n_win}/5 | ≥ 3 | {'是' if n_win >= 3 else '否'} |")
        L += hl
        ok = (ns and ks / ns >= .70) and (nl and kl / nl >= .25) and f1 >= .64 and n_win >= 3
        L += ["", f"**{x.name} 整體：{'全部通過' if ok else '未全部通過'}**", ""]
    txt = "\n".join(L) + "\n"
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
