#!/usr/bin/env python3
"""Extra numbers for the token-route report (Spark, CPU, aggregates only):
(1) side / level / fracture-site split / held-out attributes per arm: k/n, Wilson 95% CI, paired case bootstrap of the
    difference vs A+ (10,000 resamples, 95% CI);
(2) --samples OUT.md: a few cases per held-out attribute where an X arm is judged correct and A+ wrong (or the reverse),
    with the GENERATED sentences of that finding only (no reference text, no case ids in the markdown).
usage: python extra_ci.py --arm X1=results/X1_val600 ... [--samples results/samples_heldout.md]
"""
import argparse
import json
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parent.parent
KEYS = [("hydronephrosis.side", "腎水腫側別"), ("fracture.levels", "骨折椎體節段"), ("fracture.sites_vert", "骨折部位－椎體"),
        ("fracture.sites_nonvert", "骨折部位－非椎體"), ("ascites.hemorrhagic", "腹水出血性"),
        ("appendicitis.perforated", "闌尾炎穿孔"), ("biliary_ductal_dilation.site", "膽管擴張部位"),
        ("bowel_obstruction.type", "腸阻塞類型")]
HELD = KEYS[3:]


def load(d):
    return {json.loads(l)["case_id"]: json.loads(l) for l in open(Path(d) / "attr_per_case.jsonl")}


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def boot_diff(a, b, key, nb=10000, seed=20261124):
    ids = sorted(set(a) & set(b))
    A = np.array([a[c][key] for c in ids], float)
    B = np.array([b[c][key] for c in ids], float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(nb):
        ix = rng.integers(0, len(ids), len(ids))
        na, nb_ = A[ix, 0].sum(), B[ix, 0].sum()
        if na and nb_:
            d.append(A[ix, 2].sum() / na - B[ix, 2].sum() / nb_)
    d = np.array(d)
    return np.percentile(d, 2.5), np.percentile(d, 97.5), (d <= 0).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--ref", default=str(E / "baselines/T_unit_gt_pil_val600"))
    ap.add_argument("--samples", default="")
    a = ap.parse_args()
    ref = load(a.ref)
    arms = [(s.split("=", 1)[0], load(s.split("=", 1)[1])) for s in a.arm]
    L = ["| 屬性 | 組別 | 正確 | 95% CI（Wilson） | 與 A+ 差（成對 bootstrap 95% CI） | 單尾 p |", "|---|---|---|---|---|---|"]
    for key, zh in KEYS:
        for name, d in [("A+", ref)] + arms:
            k = sum(r[key][2] for r in d.values())
            n = sum(r[key][0] for r in d.values())
            lo, hi = wilson(k, n)
            if name == "A+":
                L.append(f"| {zh} | A+ | {k}/{n} = {100 * k / max(n, 1):.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] | — | — |")
            else:
                dl, dh, p = boot_diff(d, ref, key)
                L.append(f"| {zh} | {name} | {k}/{n} = {100 * k / max(n, 1):.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] | "
                         f"[{100 * dl:+.1f}, {100 * dh:+.1f}] 點 | {p:.4f} |")
    print("\n".join(L))
    if a.samples:
        gens = {"A+": {json.loads(l)["case_id"]: json.loads(l)["raw"]
                       for l in open(E / "baselines/gen/T_unit_gt_pil_val600.jsonl")}}
        for name, _ in arms:
            gens[name] = {json.loads(l)["case_id"]: json.loads(l)["raw"] for l in open(E / f"gen/{name}_val600.jsonl")}
        S = ["# held-out 屬性：X 組與 A+ 判定不同的例子（只列生成句，無參考文字、無病例編號）", ""]
        for key, zh in HELD:
            dis = key.split(".")[0]
            for name, d in arms:
                diff = [c for c in sorted(set(d) & set(ref)) if d[c][key][0] and ref[c][key][0]
                        and d[c][key][2] != ref[c][key][2]]
                for c in diff[:3]:
                    pick = lambda t: "\n".join(x for x in t.split("\n") if dis in x.split("]")[0])[:600]  # noqa: E731
                    S += [f"## {zh}｜{name} {'對' if d[c][key][2] else '錯'}、A+ {'對' if ref[c][key][2] else '錯'}", "",
                          f"- {name}：{pick(gens[name][c])}", f"- A+：{pick(gens['A+'][c])}", ""]
        Path(a.samples).write_text("\n".join(S) + "\n")


if __name__ == "__main__":
    main()
