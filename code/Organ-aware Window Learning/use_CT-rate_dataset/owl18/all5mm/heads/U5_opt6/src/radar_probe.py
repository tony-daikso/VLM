#!/usr/bin/env python3
"""Step 1 (baseline 0): 18-class linear probes on the existing RADAR embeddings of CT-RATE.

Follows the spirit of Merlin mw_exp/src/probe.py: one linear head per finding, all findings trained jointly,
class-balanced BCE, NaN (uncertain) labels masked out of the loss.

Inputs (variants):
  whole        whole_emb [256]
  organ_flat   organ_emb of the kept organs flattened [O*256] + O presence flags (absent organ -> zeros)
  whole_organ  whole ++ organ_flat
  organ_gate   one linear head per (organ, finding); a finding's logit is the softmax-gated sum over the organs
               that are present (gate = learned per-finding weights over organs, absent organs masked)
Kept organs: RADAR organs present in >= 50% of the train scans.
Features are z-scored with statistics of the fitting rows only (organ features: present rows only).

Protocol (Merlin RESULTS_BEST rules):
  - rows are filtered by split.csv BEFORE labels are read; only split in {train, dev} is ever loaded.
    test_locked labels are never read and no test_locked score is produced.
  - hyper-parameters (weight decay x number of epochs) are chosen on the train 5-fold OOF macro AUROC (v6 labels).
  - dev is scored once per variant by the model refit on the whole train set with the chosen setting.
  - AUROC 95% CI: bootstrap over patients (1000 resamples). Age-matched AUROC: each positive against the
    negatives within +-2 years (same as Merlin age_shortcut.py). Age / sex are never model inputs.
Main labels = our v6 labels; the same scores are also scored against the official CT-RATE labels (off_*).

Outputs in --out/<variant>/: model_full.pt (refit weights + standardisation + setting), model_folds.pt,
oof_scores.csv, dev_scores.csv, results.csv, report.md, hp_grid.csv; and --out/summary.md.
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from make_labels_split import FINDINGS, ZH

WDS = [0.0, 1e-3, 1e-2, 1e-1]
CKPT = list(range(5, 61, 5))
LR, BS, SEED, N_BOOT, AGE_TOL = 1e-3, 512, 0, 1000, 2.0
VARIANTS = ["whole", "organ_flat", "whole_organ", "organ_gate"]


def auroc(y, p):
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def matched_auc(y, p, age, tol=AGE_TOL):
    ok = ~np.isnan(y) & ~np.isnan(age)
    y, p, age = y[ok], p[ok], age[ok]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    num = den = 0.0
    for i in range(0, len(pos), 256):
        c = pos[i:i + 256]
        near = np.abs(age[c][:, None] - age[neg][None]) <= tol
        d = p[c][:, None] - p[neg][None]
        num += ((d > 0) & near).sum() + 0.5 * ((d == 0) & near).sum()
        den += near.sum()
    return num / den if den else np.nan


def boot_ci(Y, Pr, groups, n_boot=N_BOOT, seed=0):
    """patient-cluster bootstrap; returns per-finding (lo, hi) and macro (lo, hi)."""
    rng = np.random.default_rng(seed)
    _, inv = np.unique(groups, return_inverse=True)
    ng = inv.max() + 1
    out = np.full((n_boot, Y.shape[1]), np.nan)
    rows = np.arange(len(inv))
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, ng, ng), minlength=ng)
        idx = np.repeat(rows, cnt[inv])
        for f in range(Y.shape[1]):
            out[b, f] = auroc(Y[idx, f], Pr[idx, f])
    return np.nanpercentile(out, [2.5, 97.5], axis=0), np.nanpercentile(np.nanmean(out, 1), [2.5, 97.5])


class Feat:
    """builds the model input of a variant; standardisation is fitted on the given rows."""

    def __init__(self, variant, W, E, Pm):
        self.v, self.W, self.E, self.Pm = variant, W, E, Pm   # W [N,256], E [N,O,256], Pm [N,O] float (all on device)

    def fit(self, idx):
        W, E, Pm = self.W[idx], self.E[idx], self.Pm[idx]
        self.wm, self.ws = W.mean(0), W.std(0).clamp(min=1e-6)
        n = Pm.sum(0).clamp(min=1)[:, None]
        self.em = (E * Pm[..., None]).sum(0) / n
        self.es = ((((E - self.em) ** 2) * Pm[..., None]).sum(0) / n).sqrt().clamp(min=1e-6)
        return self

    def stats(self):
        return {k: getattr(self, k).cpu() for k in ("wm", "ws", "em", "es")}

    def __call__(self, idx):
        w = (self.W[idx] - self.wm) / self.ws
        e = (self.E[idx] - self.em) / self.es * self.Pm[idx][..., None]
        p = self.Pm[idx]
        if self.v == "whole":
            return w
        if self.v == "organ_flat":
            return torch.cat([e.flatten(1), p], 1)
        if self.v == "whole_organ":
            return torch.cat([w, e.flatten(1), p], 1)
        return e, p


class Gate(torch.nn.Module):
    def __init__(self, O, D, Fn):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(O, Fn, D))
        self.b = torch.nn.Parameter(torch.zeros(O, Fn))
        self.g = torch.nn.Parameter(torch.zeros(O, Fn))
        self.b0 = torch.nn.Parameter(torch.zeros(Fn))

    def forward(self, x):
        e, p = x
        lo = torch.einsum("nod,ofd->nof", e, self.w) + self.b
        a = torch.softmax(self.g[None].expand(len(e), -1, -1).masked_fill(p[..., None] == 0, -1e4), 1) * p[..., None]
        return (a * lo).sum(1) + self.b0


def make_model(variant, feat, dev):
    if variant == "organ_gate":
        return Gate(feat.E.shape[1], feat.E.shape[2], len(FINDINGS)).to(dev)
    d = {"whole": 256, "organ_flat": feat.E.shape[1] * 257, "whole_organ": 256 + feat.E.shape[1] * 257}[variant]
    return torch.nn.Linear(d, len(FINDINGS)).to(dev)


def fit(variant, feat, Y, tr_idx, wd, epochs, dev, score_idx=None, ckpts=()):
    """trains on tr_idx; returns (model, {epoch: probs on score_idx})."""
    torch.manual_seed(SEED)
    feat.fit(tr_idx)
    model = make_model(variant, feat, dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    Yt = Y[tr_idx]
    valid = ~torch.isnan(Yt)
    npos = (Yt.nan_to_num(0) * valid).sum(0); nneg = valid.sum(0) - npos
    wpos = valid.sum(0) / (2 * npos.clamp(min=1)); wneg = valid.sum(0) / (2 * nneg.clamp(min=1))
    out, n = {}, len(tr_idx)
    g = torch.Generator(device=dev).manual_seed(SEED)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        for i in range(0, n, BS):
            j = perm[i:i + BS]
            y, m = Yt[j], valid[j]
            logit = model(feat(tr_idx[j]))
            w = torch.where(y == 1, wpos, wneg) * m
            loss = (F.binary_cross_entropy_with_logits(logit, y.nan_to_num(0), reduction="none") * w).sum() / m.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step()
        if ep in ckpts and score_idx is not None:
            out[ep] = predict(model, feat, score_idx)
    return model, out


@torch.no_grad()
def predict(model, feat, idx):
    model.eval()
    return torch.cat([torch.sigmoid(model(feat(idx[i:i + 4096]))) for i in range(0, len(idx), 4096)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default="/media/daikso/Tony/A6000/ctrate_radar/ctrate_radar.h5")
    ap.add_argument("--dir", default="/media/daikso/Tony/CT-rate/owl18")
    ap.add_argument("--out", default="/media/daikso/Tony/CT-rate/owl18/radar_probe")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    a = ap.parse_args()
    dev = a.device
    os.makedirs(a.out, exist_ok=True)

    # ---- rows: filter by split first; test_locked / exclude never get their labels read
    spl = pd.read_csv(os.path.join(a.dir, "split.csv"))
    spl = spl[spl["split"].isin(["train", "dev"])].reset_index(drop=True)
    lab = pd.read_csv(os.path.join(a.dir, "labels_disease18.csv"))
    lab = lab[lab["volume"].isin(set(spl["volume"]))].set_index("volume").loc[spl["volume"]]
    assert set(lab["official_split"]) == {"train"}
    Y = lab[FINDINGS].values.astype(np.float32)
    Yoff = lab[["off_" + f for f in FINDINGS]].values.astype(np.float32)
    S, fold, age, pid = spl["split"].values, spl["fold"].values, spl["age"].values.astype(float), spl["patient_id"].values

    with h5py.File(a.h5, "r") as h:
        vn = np.array([x.decode() if isinstance(x, bytes) else x for x in h["volume_name"][:]])
        pos = pd.Series(np.arange(len(vn)), index=vn).loc[spl["volume"]].values
        order = np.argsort(pos)
        W = np.empty((len(pos), 256), np.float32); W[order] = h["whole_emb"][pos[order]]
        Pm = np.empty((len(pos), 36), bool); Pm[order] = h["organ_present"][pos[order]]
        organs = [str(o) for o in h.attrs["organs"]]
        keep = np.where(Pm[S == "train"].mean(0) >= 0.5)[0]
        E = np.empty((len(pos), len(keep), 256), np.float32)
        E[order] = h["organ_emb"][pos[order]][:, keep]
    Pm = Pm[:, keep].astype(np.float32)
    kept = [organs[k] for k in keep]
    print(f"rows train {(S == 'train').sum()} dev {(S == 'dev').sum()}; kept organs {len(kept)}: {kept}", flush=True)

    Wt, Et, Pt, Yt = (torch.from_numpy(x).to(dev) for x in (W, E, Pm, Y))
    tr = np.where(S == "train")[0]; dv = np.where(S == "dev")[0]
    T = lambda x: torch.from_numpy(x).to(dev)
    summary = []
    for v in a.variants:
        t0 = time.time()
        od = os.path.join(a.out, v); os.makedirs(od, exist_ok=True)
        feat = Feat(v, Wt, Et, Pt)
        # ---- 5-fold OOF for every (wd, epoch)
        oof = {(wd, ep): np.full((len(tr), len(FINDINGS)), np.nan, np.float32) for wd in WDS for ep in CKPT}
        fold_models = {}
        for wd in WDS:
            for k in range(5):
                itr, iho = tr[fold[tr] != k], tr[fold[tr] == k]
                m, out = fit(v, feat, Yt, T(itr), wd, max(CKPT), dev, T(iho), CKPT)
                for ep, p in out.items():
                    oof[(wd, ep)][fold[tr] == k] = p
            print(f"{v} wd={wd} done {time.time() - t0:.0f}s", flush=True)
        grid = pd.DataFrame([{"wd": wd, "epochs": ep,
                              "oof_macro_auroc": np.mean([auroc(Y[tr][:, f], p[:, f]) for f in range(len(FINDINGS))])}
                             for (wd, ep), p in oof.items()])
        grid.to_csv(os.path.join(od, "hp_grid.csv"), index=False)
        best = grid.sort_values("oof_macro_auroc", ascending=False).iloc[0]
        wd, ep = float(best["wd"]), int(best["epochs"])
        p_oof = oof[(wd, ep)]
        # ---- fold models at the chosen setting (saved), then refit on all train -> dev
        for k in range(5):
            m, _ = fit(v, feat, Yt, T(tr[fold[tr] != k]), wd, ep, dev)
            fold_models[k] = {"state": {n: t.cpu() for n, t in m.state_dict().items()}, "stats": feat.stats()}
        model, _ = fit(v, feat, Yt, T(tr), wd, ep, dev)
        p_dev = predict(model, feat, T(dv))
        meta = {"variant": v, "wd": wd, "epochs": ep, "lr": LR, "bs": BS, "seed": SEED, "findings": FINDINGS,
                "organs_kept": kept, "organ_index_in_h5": keep.tolist(), "n_train": int(len(tr)),
                "labels": "v6 binary (NaN masked)", "selection": "train 5-fold OOF macro AUROC"}
        torch.save({"state": {n: t.cpu() for n, t in model.state_dict().items()}, "stats": feat.stats(), "meta": meta},
                   os.path.join(od, "model_full.pt"))
        torch.save({"folds": fold_models, "meta": meta}, os.path.join(od, "model_folds.pt"))
        d = pd.DataFrame(p_oof, columns=FINDINGS); d.insert(0, "fold", fold[tr]); d.insert(0, "volume", spl["volume"].values[tr])
        d.to_csv(os.path.join(od, "oof_scores.csv"), index=False, float_format="%.5f")
        d = pd.DataFrame(p_dev, columns=FINDINGS); d.insert(0, "volume", spl["volume"].values[dv])
        d.to_csv(os.path.join(od, "dev_scores.csv"), index=False, float_format="%.5f")

        # ---- metrics
        (ci_o, mci_o), (ci_d, mci_d) = boot_ci(Y[tr], p_oof, pid[tr]), boot_ci(Y[dv], p_dev, pid[dv])
        rows = []
        for f, name in enumerate(FINDINGS):
            rows.append({"finding": name, "zh": ZH[name],
                         "n_pos_train": int(np.nansum(Y[tr][:, f])), "n_pos_dev": int(np.nansum(Y[dv][:, f])),
                         "oof_auroc": auroc(Y[tr][:, f], p_oof[:, f]), "oof_lo": ci_o[0, f], "oof_hi": ci_o[1, f],
                         "dev_auroc": auroc(Y[dv][:, f], p_dev[:, f]), "dev_lo": ci_d[0, f], "dev_hi": ci_d[1, f],
                         "oof_age_matched": matched_auc(Y[tr][:, f], p_oof[:, f], age[tr]),
                         "dev_age_matched": matched_auc(Y[dv][:, f], p_dev[:, f], age[dv]),
                         "dev_age_only_auroc": auroc(np.where(np.isnan(age[dv]), np.nan, Y[dv][:, f]), np.nan_to_num(age[dv])),
                         "oof_auroc_official": auroc(Yoff[tr][:, f], p_oof[:, f]),
                         "dev_auroc_official": auroc(Yoff[dv][:, f], p_dev[:, f])})
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(od, "results.csv"), index=False)
        mac = R.drop(columns=["finding", "zh"]).mean()
        fm = lambda x: f"{x:.3f}"[1:] if 0 <= x < 1 else f"{x:.3f}"
        L = [f"# RADAR probe `{v}` (CT-RATE 18 類，0 號基準)\n",
             f"設定：wd={wd}、epochs={ep}（依 train 5-fold OOF macro AUROC 選）、lr={LR}、bs={BS}、seed={SEED}。"
             f"train {len(tr)} 例、dev {len(dv)} 例。dev 由全 train 重訓的模型評一次；test_locked 未讀。"
             f"CI＝依病人 bootstrap {N_BOOT} 次；年齡配對＝±{AGE_TOL:g} 歲。\n",
             "| 疾病 | train 陽性 | dev 陽性 | OOF AUROC [95% CI] | dev AUROC [95% CI] | OOF 年齡配對 | dev 年齡配對 | dev 只用年齡 | OOF（官方標籤） | dev（官方標籤） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['zh']} | {r['n_pos_train']} | {r['n_pos_dev']} | {fm(r['oof_auroc'])} [{fm(r['oof_lo'])}, {fm(r['oof_hi'])}] | "
                     f"{fm(r['dev_auroc'])} [{fm(r['dev_lo'])}, {fm(r['dev_hi'])}] | {fm(r['oof_age_matched'])} | {fm(r['dev_age_matched'])} | "
                     f"{fm(r['dev_age_only_auroc'])} | {fm(r['oof_auroc_official'])} | {fm(r['dev_auroc_official'])} |")
        L.append(f"| **macro 平均** | | | **{fm(mac['oof_auroc'])}** [{fm(mci_o[0])}, {fm(mci_o[1])}] | **{fm(mac['dev_auroc'])}** [{fm(mci_d[0])}, {fm(mci_d[1])}] | "
                 f"{fm(mac['oof_age_matched'])} | {fm(mac['dev_age_matched'])} | {fm(mac['dev_age_only_auroc'])} | {fm(mac['oof_auroc_official'])} | {fm(mac['dev_auroc_official'])} |")
        if v == "organ_gate":
            g = torch.softmax(model.g.detach().cpu(), 0).numpy()   # [O, F]
            L += ["\n## 各疾病 gate 權重最高的 3 個 RADAR 器官（所有器官都在時）\n", "| 疾病 | 器官（權重） |", "|---|---|"]
            for f, name in enumerate(FINDINGS):
                top = np.argsort(-g[:, f])[:3]
                L.append(f"| {ZH[name]} | " + "、".join(f"{kept[o]} ({g[o, f]:.2f})" for o in top) + " |")
        open(os.path.join(od, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("\n".join(L), flush=True)
        summary.append({"variant": v, "wd": wd, "epochs": ep, **{k: float(mac[k]) for k in
                        ["oof_auroc", "dev_auroc", "oof_age_matched", "dev_age_matched", "oof_auroc_official", "dev_auroc_official"]},
                        "oof_ci": [float(x) for x in mci_o], "dev_ci": [float(x) for x in mci_d], "sec": round(time.time() - t0)})
        json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    L = ["# RADAR probe 0 號基準：各輸入的 macro AUROC（18 類平均）\n",
         "| 輸入 | wd | epochs | OOF macro [95% CI] | dev macro [95% CI] | OOF 年齡配對 | dev 年齡配對 | OOF（官方） | dev（官方） |", "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        L.append(f"| {s['variant']} | {s['wd']} | {s['epochs']} | {s['oof_auroc']:.3f} [{s['oof_ci'][0]:.3f}, {s['oof_ci'][1]:.3f}] | "
                 f"{s['dev_auroc']:.3f} [{s['dev_ci'][0]:.3f}, {s['dev_ci'][1]:.3f}] | {s['oof_age_matched']:.3f} | {s['dev_age_matched']:.3f} | "
                 f"{s['oof_auroc_official']:.3f} | {s['dev_auroc_official']:.3f} |")
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
