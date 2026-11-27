#!/usr/bin/env python3
"""det5mm step 6: detection-level evaluation, OLD (Dataset913) vs NEW (fine-tuned) detector on the standard 5 mm input.

Cases: eval1k (1,000 train volumes of patients not in batch1_5k; never seen by the fine-tune) and dev (2,384; detection
metrics only). Both detectors' outputs come from nenc_extract.py --thick 5 (comps = 26-connected components of
argmax == nodule on the 1.5 mm C grid; cols k, vol_mm3, eqd_mm, pmax, pmean, hu_mean, hu_max, lobe, ext_max_mm, cz, cy, cx).
  OLD: nodule_enc/cases_t5/<id>.npz      NEW: det5mm/cases_new/<id>.npz
  thin answer: det5mm/labels15/<id>.npz (Dataset913 on the thin 1.5 mm crop, comps = argmax components)
Metrics
  A  report >= 5 mm (確定, labels v3; v2 also given): share with a >= 5 mm detection (any / in lung = lobe > 0), share with a
     detection (any size / >= 5 mm) in a reported lobe (v6 detail.lobes; side only -> that side's lobes; none -> excluded)
  B  absent cases (v6 status absent): detections per case (all / in lung / >= 3 mm in lung / >= 5 mm in lung /
     extrapulmonary >= 10 mm), share with any in-lung >= 5 mm detection
  C  lesion level vs the thin answer: thin lesions = thin argmax components >= 3 mm whose centre is within 3 mm of the TS
     lobe mask (MC); a thin lesion is found when a 5 mm detection centre lies within max(6 mm, (eqd_thin + eqd_det) / 2);
     recall by thin size (3-5, 5-10, >= 10 mm, all >= 3); precision = in-lung 5 mm detections >= 3 mm that lie at any thin
     component (any size, incl. sub-3 mm) by the same rule.
  Patient bootstrap (1,000) for NEW - OLD differences of the case-level shares / means.
usage: python s6_det.py
"""
import json
import os
import re

import numpy as np
import pandas as pd

O = "/media/daikso/Tony/CT-rate/owl18"
D5 = f"{O}/det5mm"
OLD, NEW, THIN = f"{O}/nodule_enc/cases_t5", f"{D5}/cases_new", f"{D5}/labels15"
MC = f"{O}/ft_cache/MC"
RS = 1.5
LOBE = {"LUL": 1, "LLL": 2, "RUL": 3, "RML": 4, "RLL": 5}
SIDE = {"left": [1, 2], "right": [3, 4, 5]}
NB = 1000


def ids(n):
    return [l.strip() for l in open(f"{D5}/lists/{n}") if l.strip()]


def comps(p, key="comps"):
    z = np.load(p)
    return z[key].reshape(-1, 12).astype(float)


def load_v6(tids):
    d = {}
    for fn in (f"{O}/error_analysis/v6_train_compact.jsonl",):
        for l in open(fn):
            j = json.loads(l)
            if j["text_id"] in tids:
                d[j["text_id"]] = (j["ans"]["lung_nodule"].get("d") or j["ans"]["lung_nodule"].get("detail") or {})
    miss = tids - set(d)
    if miss:
        rx = re.compile(r'"text_id":\s*"([0-9a-f]+)"')
        for line in open("/media/daikso/Tony/CT-rate/disease18/full_v6/full_v6_merged.jsonl"):
            m = rx.search(line[:300])
            if m and m.group(1) in miss:
                d[m.group(1)] = json.loads(line)["answer"]["lung_nodule"].get("detail") or {}
    return d


def rep_lobes(det):
    lb = [LOBE[x] for x in (det.get("lobes") or []) if x in LOBE]
    if not lb and det.get("side") in SIDE:
        lb = SIDE[det["side"]]
    return lb


def thin_inlung(c, mc):
    from scipy import ndimage as ndi
    out = []
    for r in c:
        z, y, x = (int(round(v / RS)) for v in r[9:12])
        sl = tuple(slice(max(a - 2, 0), a + 3) for a in (z, y, x))
        out.append(bool((mc[sl] > 0).any()))
    return np.array(out, bool)


def match(ct, cd):
    """ct thin (n,12), cd det (m,12) -> (found per thin, hit per det)"""
    if len(ct) == 0 or len(cd) == 0:
        return np.zeros(len(ct), bool), np.zeros(len(cd), bool)
    d = np.linalg.norm(ct[:, None, 9:12] - cd[None, :, 9:12], axis=2)
    tol = np.maximum(6.0, (ct[:, None, 2] + cd[None, :, 2]) / 2)
    m = d <= tol
    return m.any(1), m.any(0)


def per_case(v, lab_row, lobes):
    import blosc2
    mc = blosc2.unpack_array2(open(f"{MC}/{v}.b2", "rb").read())
    ct = comps(f"{THIN}/{v}.npz")
    il = thin_inlung(ct, mc) if len(ct) else np.zeros(0, bool)
    thin = ct[il & (ct[:, 2] >= 3)]
    r = dict(volume=v, n_thin3=len(thin))
    for nm, path in (("old", OLD), ("new", NEW)):
        c = comps(f"{path}/{v}.npz")
        inl = c[:, 7] > 0
        r[f"{nm}_n"] = len(c)
        r[f"{nm}_n_lung"] = int(inl.sum())
        r[f"{nm}_n_lung3"] = int((inl & (c[:, 2] >= 3)).sum())
        r[f"{nm}_n_lung5"] = int((inl & (c[:, 2] >= 5)).sum())
        r[f"{nm}_n_extra10"] = int((~inl & (c[:, 2] >= 10)).sum())
        r[f"{nm}_any5"] = bool((c[:, 2] >= 5).any())
        r[f"{nm}_lung5"] = bool((inl & (c[:, 2] >= 5)).any())
        if lobes:
            inl_rep = np.isin(c[:, 7], lobes)
            r[f"{nm}_replobe_any"] = bool(inl_rep.any())
            r[f"{nm}_replobe5"] = bool((inl_rep & (c[:, 2] >= 5)).any())
        det = c[inl & (c[:, 2] >= 3)]
        f, _ = match(thin, det)
        _, h = match(ct, det)          # precision against any thin component
        for lo, hi, tag in ((3, 5, "3_5"), (5, 10, "5_10"), (10, 1e9, "10p"), (3, 1e9, "all")):
            k = (thin[:, 2] >= lo) & (thin[:, 2] < hi)
            r[f"{nm}_thin{tag}_n"], r[f"{nm}_thin{tag}_found"] = int(k.sum()), int(f[k].sum())
        r[f"{nm}_det3_n"], r[f"{nm}_det3_hit"] = len(det), int(h.sum())
    return r


def boot(df, pid, fn, seed=0):
    rng = np.random.default_rng(seed)
    up = np.unique(pid)
    g = {p: np.where(pid == p)[0] for p in up}
    out = []
    for _ in range(NB):
        s = rng.choice(up, len(up))
        idx = np.concatenate([g[p] for p in s])
        out.append(fn(df.iloc[idx]))
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    from joblib import Parallel, delayed
    L3 = pd.read_csv(f"{O}/nodule_enc/labels/labels_nodule_v3_train_dev.csv").set_index("volume")
    sets = {"eval1k（train，病人不在 batch1_5k）": ids("eval1k_ids.txt"), "dev": ids("dev_ids.txt")}
    allv = [v for s in sets.values() for v in s]
    v6 = load_v6(set(L3.loc[allv, "text_id"]))
    lob = {v: rep_lobes(v6.get(L3.loc[v, "text_id"], {})) for v in allv}
    fp = f"{D5}/det_eval/per_case.csv"
    os.makedirs(f"{D5}/det_eval", exist_ok=True)
    if os.path.exists(fp):
        P = pd.read_csv(fp)
    else:
        P = pd.DataFrame(Parallel(n_jobs=12, batch_size=16)(delayed(per_case)(v, None, lob[v]) for v in allv))
        P.to_csv(fp, index=False)
    P = P.set_index("volume")
    P["pid"] = L3.loc[P.index, "patient_id"].values
    P["cls_v2"], P["cls_v3"], P["status"] = L3.loc[P.index, "cls_v2"].values, L3.loc[P.index, "cls_v3"].values, L3.loc[P.index, "status"].values
    P["has_lobe"] = [len(lob[v]) > 0 for v in P.index]
    L = ["# det5mm 第 6 步：偵測層評估（標準 5 mm 輸入；舊＝Dataset913，新＝微調）\n",
         "- 定義見 src/s6_det.py 開頭。Δ＝新−舊，[ ]＝病人 bootstrap 95% CI（1,000 次）。肺內＝元件的 TS 肺葉標記 > 0。"]
    rows = []
    for sn, vs in sets.items():
        S = P.loc[[v for v in vs if v in P.index]]
        L.append(f"\n## {sn}（{len(S)} 例）\n")
        L += ["| 指標 | 例數 | 舊 | 新 | Δ [95% CI] |", "|---|---|---|---|---|"]

        def add(name, sub, col, kind="share"):
            if len(sub) == 0:
                return
            f = (lambda d, c=col: float(d[f"new_{c}"].mean() - d[f"old_{c}"].mean()))
            lo, hi = boot(sub, sub.pid.values, f)
            o, n = sub[f"old_{col}"].mean(), sub[f"new_{col}"].mean()
            fmt = (lambda x: f"{x:.1%}") if kind == "share" else (lambda x: f"{x:.3f}")
            dfmt = (lambda x: f"{x * 100:+.1f} 點") if kind == "share" else (lambda x: f"{x:+.3f}")
            L.append(f"| {name} | {len(sub)} | {fmt(o)} | {fmt(n)} | {dfmt(n - o)} [{dfmt(lo)}, {dfmt(hi)}] |")
            rows.append(dict(set=sn, metric=name, n=len(sub), old=o, new=n, d=n - o, d_lo=lo, d_hi=hi))
        for lab in ("v3", "v2"):
            pos = S[S[f"cls_{lab}"] == 2]
            add(f"確定（{lab}）：有 ≥5 mm 偵測", pos, "any5")
            add(f"確定（{lab}）：有肺內 ≥5 mm 偵測", pos, "lung5")
            pl = pos[pos.has_lobe]
            add(f"確定（{lab}）：報告肺葉內有偵測（任何大小；寫了肺葉／側別的 {len(pl)} 例）", pl, "replobe_any")
            add(f"確定（{lab}）：報告肺葉內有 ≥5 mm 偵測", pl, "replobe5")
        ab = S[S.status == "absent"]
        for col, nm in (("n", "absent：每例偵測顆數（全部）"), ("n_lung", "absent：每例肺內偵測顆數"), ("n_lung3", "absent：每例肺內 ≥3 mm"),
                        ("n_lung5", "absent：每例肺內 ≥5 mm（假陽性）"), ("n_extra10", "absent：每例肺外 ≥10 mm")):
            add(nm, ab, col, "mean")
        add("absent：有肺內 ≥5 mm 偵測的例子比例", ab, "lung5")
        L += ["\n病灶層級（對薄切片答案；薄切片病灶＝肺內 ≥3 mm 元件）：\n", "| 項目 | 舊 | 新 |", "|---|---|---|"]
        for tag, nm in (("3_5", "recall 3–5 mm"), ("5_10", "recall 5–10 mm"), ("10p", "recall ≥10 mm"), ("all", "recall 全部 ≥3 mm")):
            cells = []
            for d in ("old", "new"):
                n_, f_ = S[f"{d}_thin{tag}_n"].sum(), S[f"{d}_thin{tag}_found"].sum()
                cells.append(f"{f_ / max(n_, 1):.1%}（{int(f_)}/{int(n_)}）")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
            rows.append(dict(set=sn, metric=nm, n=int(S[f"old_thin{tag}_n"].sum()), old=S[f"old_thin{tag}_found"].sum() / max(S[f"old_thin{tag}_n"].sum(), 1),
                             new=S[f"new_thin{tag}_found"].sum() / max(S[f"new_thin{tag}_n"].sum(), 1)))
        cells = []
        for d in ("old", "new"):
            n_, h_ = S[f"{d}_det3_n"].sum(), S[f"{d}_det3_hit"].sum()
            cells.append(f"{h_ / max(n_, 1):.1%}（{int(h_)}/{int(n_)}）")
            rows.append(dict(set=sn, metric=f"precision {d}", n=int(n_), old=np.nan, new=h_ / max(n_, 1)))
        L.append("| precision（肺內 ≥3 mm 偵測落在薄切片元件上） | " + " | ".join(cells) + " |")
        rr = lambda d, c: float(d[f"new_{c}_found"].sum() / max(d[f"new_{c}_n"].sum(), 1) - d[f"old_{c}_found"].sum() / max(d[f"old_{c}_n"].sum(), 1))
        lo, hi = boot(S, S.pid.values, lambda d: rr(d, "thinall"))
        L.append(f"\nrecall 全部 ≥3 mm 的 Δ（新−舊）95% CI：[{lo * 100:+.1f}, {hi * 100:+.1f}] 點")
    pd.DataFrame(rows).to_csv(f"{D5}/det_eval/results_det.csv", index=False)
    open(f"{D5}/det_eval/results_det.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
