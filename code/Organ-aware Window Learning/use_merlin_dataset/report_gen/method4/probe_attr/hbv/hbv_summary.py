#!/usr/bin/env python3
"""results.json -> results.md (aggregates only) with the verdict rule below.

verdict (fixed before reading val):
  樣本不足  val labelled n < 20, or (classification) the smallest val class < 10
  有資訊    primary metric beats chance (AUROC / macro AUROC CI lower > .5; regression Spearman CI lower > 0) AND beats the
            OWL disease-probability baseline (paired delta CI: AUROC lower > 0; regression MAE upper < 0)
  弱        beats chance but not the OWL-probability baseline
  無        does not beat chance
"""
import json
import sys

from hbv_common import OUT


def f(v, d=3):
    return f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]"


def fd(v, d=3):
    return f"{v[0]:+.{d}f} [{v[1]:+.{d}f}, {v[2]:+.{d}f}]"


def verdict(r):
    k, v, dl = r["kind"], r["val"], r["deltas"]
    nv = r["n"]["val"]
    small = nv["n"] < 20 or (k != "num" and min(x for kk, x in nv.items() if kk != "n") < 10)
    if k == "num":
        chance = v["probe"]["spearman"][1] > 0
        beats = dl["probe-owl_prob"]["mae"][2] < 0
    else:
        m = "auroc" if k in ("bin", "bin2") else "macro_auroc"
        chance = v["probe"][m][1] > 0.5
        beats = dl["probe-owl_prob"][m][1] > 0
    base = "有資訊" if chance and beats else "弱" if chance else "無"
    return ("樣本不足（" + base + "）") if small else base


def main():
    R = json.load(open(OUT / "results.json"))
    L = ["| 屬性 | n train / val（各類） | probe | 先驗 | OWL 機率 | 量測 | Δ probe−OWL 機率 | 判定 |", "|---|---|---|---|---|---|---|---|"]
    for key, r in R.items():
        k, v, dl = r["kind"], r["val"], r["deltas"]
        nt, nv = r["n"]["train"], r["n"]["val"]
        cls = lambda n: "/".join(str(x) for kk, x in n.items() if kk not in ("n", "mean", "sd"))  # noqa: E731
        ns = f"{nt['n']} / {nv['n']}" + ("" if k == "num" else f"（{cls(nt)} ｜ {cls(nv)}）")
        if k == "num":
            met = lambda x: f"MAE {f(x['mae'], 2)}；ρ {f(x['spearman'], 2)}；±tol {f(x['within_tol'], 2)}"  # noqa: E731
            dd = f"MAE {fd(dl['probe-owl_prob']['mae'], 2)}"
        elif k in ("bin", "bin2"):
            met = lambda x: f"AUROC {f(x['auroc'])}；BA {f(x['bal_acc'])}"  # noqa: E731
            dd = f"AUROC {fd(dl['probe-owl_prob']['auroc'])}"
        else:
            met = lambda x: f"mAUROC {f(x['macro_auroc'])}；acc {f(x['acc'])}" + (  # noqa: E731
                f"；±1 {f(x['within1'])}" if "within1" in x else "")
            dd = f"mAUROC {fd(dl['probe-owl_prob']['macro_auroc'])}"
        mz = met(v["meas"]) + f"<br>probe+量測 {met(v['probe+meas'])}" if "meas" in v else "—"
        L.append(f"| {r['zh']} | {ns} | {met(v['probe'])} | {met(v['prior'])} | {met(v['owl_prob'])} | {mz} | {dd} | "
                 f"{verdict(r)} |")
    txt = "# hbv 屬性 probe（val；95% case bootstrap CI）\n\n" + "\n".join(L) + "\n\n" + " ".join(__doc__.split("\n")[2:]) + "\n"
    (OUT / "results.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
