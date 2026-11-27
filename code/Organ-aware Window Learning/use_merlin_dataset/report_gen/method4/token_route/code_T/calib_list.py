#!/usr/bin/env python3
"""Two-step generation, step 1b (CPU): aux-head scores -> "Abnormal units:" list, calibrated on val rows OUTSIDE val600.

Scores: sigmoid of the aux-head logits (npz from infer_tr.py --aux-out: case_id, logits [N, 2 layers, 60 units, 14]).
Candidate pairs = the (unit, disease) pairs Y1's list can contain (unit_layout aux source "case" or "unit"; the
"case_bone" non-vertebral bone pairs are never in the list under --aux-fx-other neg).
  case-level diseases (all but hydronephrosis / fracture): the label is shared by all units of the disease, so one
      decision per case: mean probability over those units >= t_d -> all of them listed (= the oracle format);
  unit-level diseases (hydronephrosis: 2 kidneys; fracture: T8-L5): unit p >= t_d, then keep the top-k by p.
Calibration on the calib rows: per disease, grid t in 0.02..0.98 (step 0.01) x k in {1, 2, 3, all} (unit-level only)
maximising the LIST F1 of that disease against the oracle list (pair listed in the oracle line = label 1; label 0 AND
masked pairs are "not listed", because the oracle line only names label-1 pairs: e.g. osteopenia has no 0 labels at
all, so a masked-pairs-left-out objective would list it for every case). Diseases with < MIN_POS positive calib cases
(abdominal aortic aneurysm: 0 of 1,200; 4 in the whole 4,455-case pool, while the enriched val600 has 31) use the
cue at t = 0.5 (case-level; on calib every other case-level disease picked the cue as its source). Score source per disease is part of the calibration: case-level diseases pick aux
(mean over units) or the classifier cue probability of the prompt (aux heads of osteopenia never saw a 0 label and
atherosclerosis almost never, so their aux p is ~1 for everyone); unit-level diseases may add a cue gate g. The layer readout (L14 / L27 / mean) is chosen once, by calib list micro F1. Applied
unchanged to val600. Reported on val600 with both definitions: list F1 (objective) and the score_list_Y1.py
definition (masked pairs left out; Y1 self-list fracture .185).
Lines are written with code_Y1/tr_data.unit_list_line (= Y1 training / oracle format).

  python calib_list.py --root <token_route> --aux <Y?_aux_calib_val600.npz> --name T1 --source Y1
      [--self Y1=infer/val600/Y1/gen_val600.jsonl --self Y1dec=infer/val600/Y1/gen_val600_decode.jsonl]
      --out-prefix infer/val600/T1/prefix_T1_val600.jsonl --md logs/T/list_T1.md --json logs/T/list_T1.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--aux", required=True)
ap.add_argument("--calib", default="infer/calibT/calib1200.jsonl")
ap.add_argument("--val600", default="data/val600.jsonl")
ap.add_argument("--name", required=True)
ap.add_argument("--source", required=True, help="model whose aux heads gave the scores (text only)")
ap.add_argument("--self", action="append", default=[], help="NAME=Y1 generation jsonl with unit_list_pairs")
ap.add_argument("--out-prefix", required=True)
ap.add_argument("--md", required=True)
ap.add_argument("--json", required=True)
a = ap.parse_args()
root = Path(a.root)
sys.path[:0] = [str(root / "code_Y1"), str(root / "code_Y1/m4lib")]
from tr_data import parse_unitlist, unit_list_line  # noqa: E402

DIS = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis",
       "abdominal_aortic_aneurysm", "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis",
       "ascites", "free_air", "gallstones", "biliary_ductal_dilation", "fracture"]
ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除術後", "splenomegaly": "脾腫大",
      "hydronephrosis": "腎水腫", "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化",
      "osteopenia": "骨質減少", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
      "free_air": "腹腔游離氣體", "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "fracture": "骨折"}
lay = json.loads((root / "data/unit_layout.json").read_text())
U = lay["units"]
NU, ND = len(U), len(DIS)
GROUP = {}   # d -> (kind, [units])
for d, dn in enumerate(DIS):
    us = [i for i, u in enumerate(U) if u["aux"].get(dn) in ("case", "unit")]
    kinds = {U[i]["aux"][dn] for i in us}
    assert len(kinds) == 1, (dn, kinds)
    GROUP[d] = (kinds.pop(), us)
TS = np.round(np.arange(0.02, 0.981, 0.01), 2)
KS = [1, 2, 3, 99]
MIN_POS = 5


def rows_of(p):
    return [json.loads(l) for l in open(root / p)]


def labels(rows):
    y = np.full((len(rows), NU, ND), -1, dtype=np.int8)
    for n, r in enumerate(rows):
        assert r["split"] == "val"
        for u, d, v, src in r["aux"]:
            if src == 2 and v == 1:      # --aux-fx-other neg
                continue
            y[n, u, d] = v
    return y


def predict(p, d, t, k, src="aux", cue=None, g=0.0):
    """p [N, U] aux probabilities of disease d, cue [N] classifier probability of d (prompt cue line) -> bool [N, U]
    case-level: src aux -> mean aux p over the disease's units >= t; src cue -> cue >= t (all units listed).
    unit-level: cue >= g (g = 0: no gate) AND unit aux p >= t, then top-k units by aux p."""
    kind, us = GROUP[d]
    out = np.zeros(p.shape, dtype=bool)
    if kind == "case":
        s = p[:, us].mean(1) if src == "aux" else cue
        out[:, us] = (s >= t)[:, None]
    else:
        pu = p[:, us]
        keep = (pu >= t) & (cue >= g)[:, None]
        if k < len(us):
            rank = np.argsort(-pu, 1).argsort(1)
            keep &= rank < k
        out[:, us] = keep
    return out


def counts(pred, y, mode="list"):
    """list: oracle list = label 1, everything else not listed; masked: score_list_Y1.py (masked pairs left out)"""
    if mode == "list":
        return (int((pred & (y == 1)).sum()), int((pred & (y != 1)).sum()), int((~pred & (y == 1)).sum()))
    m = y >= 0
    return (int((pred & (y == 1) & m).sum()), int((pred & (y == 0) & m).sum()), int((~pred & (y == 1) & m).sum()))


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


z = np.load(root / a.aux if not a.aux.startswith("/") else a.aux)
cid = [str(c) for c in z["case_id"]]
lg = z["logits"].astype(np.float64)                 # [N, L, U, 14]
assert lg.shape[2:] == (NU, ND), lg.shape
assert [str(u) for u in z["units"]] == [u["key"] for u in U]
pr = 1 / (1 + np.exp(-lg))
READ = {f"L{int(l)}": pr[:, i] for i, l in enumerate(z["layers"])}
READ["mean"] = pr.mean(1)
idx = {c: i for i, c in enumerate(cid)}
cal, v6 = rows_of(a.calib), rows_of(a.val600)
assert not {r["case_id"] for r in cal} & {r["case_id"] for r in v6}, "calib overlaps val600"
ic, iv = [idx[r["case_id"]] for r in cal], [idx[r["case_id"]] for r in v6]
yc, yv = labels(cal), labels(v6)
sys.path.insert(0, str(root / "code_Y1/m4lib"))
from m4_common import parse_cue  # noqa: E402


def cues(rows):
    out = np.zeros((len(rows), ND))
    for n, r in enumerate(rows):
        c, _ = parse_cue(r["prompt"])
        assert c, r["case_id"]
        out[n] = [c.get(d, 0.0) for d in DIS]     # ~13% of prompts omit 1-3 diseases from the cue line -> 0
    return out


cc, cv = cues(cal), cues(v6)
TG = np.round(np.arange(0.0, 0.981, 0.02), 2)          # cue gate grid (0 = no gate), unit-level diseases
TU = np.round(np.arange(0.0, 0.981, 0.02), 2)          # unit threshold grid when gated

# ---- calibration
best = None
per_read = {}
for rn, P in READ.items():
    pc = P[ic]
    cfg, tot = {}, np.zeros(3, dtype=int)
    for d in range(ND):
        kind, _ = GROUP[d]
        npos = int((yc[:, :, d] == 1).any(1).sum())
        if npos < MIN_POS:
            src = "cue" if kind == "case" else "aux"
            c = counts(predict(pc[:, :, d], d, 0.5, 99, src, cc[:, d]), yc[:, :, d])
            cfg[d] = {"src": src, "t": 0.5, "k": 99, "g": 0.0, "calib_f1": f1(*c), "calib_pos_cases": npos,
                      "fallback": True}
            tot += c
            continue
        cand = []
        if kind == "case":
            for src in ("aux", "cue"):
                for t in TS:
                    c = counts(predict(pc[:, :, d], d, t, 99, src, cc[:, d]), yc[:, :, d])
                    cand.append((f1(*c), -abs(t - 0.5), src, t, 99, 0.0, c))
        else:
            for k in KS:
                for g in TG:
                    for t in (TS if g == 0 else TU):
                        c = counts(predict(pc[:, :, d], d, t, k, "aux", cc[:, d], g), yc[:, :, d])
                        cand.append((f1(*c), -abs(t - 0.5), "aux" if g == 0 else "aux+cue-gate", t, k, g, c))
        cand = [x for x in cand if x[0] == x[0]]
        bf, _, src, t, k, g, c = max(cand, key=lambda x: (x[0], x[1]))
        cfg[d] = {"src": src, "t": float(t), "k": int(k), "g": float(g), "calib_f1": bf, "calib_pos_cases": npos,
                  "fallback": False}
        tot += c
    mf = f1(*tot)
    per_read[rn] = mf
    if best is None or mf > best[1]:
        best = (rn, mf, cfg)
rn, calib_micro, cfg = best
print(f"[calib] {a.name}: readout {rn} calib micro F1 {calib_micro:.3f} (all readouts {per_read})")


# ---- apply to val600
def table(pred, y, mode="list"):
    per, tot = {}, np.zeros(3, dtype=int)
    for d in range(ND):
        c = counts(pred[:, :, d], y[:, :, d], mode)
        per[DIS[d]] = {"f1": f1(*c), "tp": c[0], "fp": c[1], "fn": c[2], "pos": c[0] + c[2]}
        tot += c
    up = {}
    for u in range(NU):
        c = counts(pred[:, u, :], y[:, u, :], mode)
        if c[0] + c[2] >= 5:
            up[U[u]["key"]] = f1(*c)
    m = y >= 0 if mode == "masked" else np.ones(y.shape, dtype=bool)
    exact = int(sum(((pred[n] == (y[n] == 1)) | ~m[n]).all() for n in range(len(y))))
    # kidney / vertebra exact-set agreement on cases with an oracle positive (list-only proxy of side / level)
    H, F = DIS.index("hydronephrosis"), DIS.index("fracture")
    side = [bool((pred[n, GROUP[H][1], H] == (y[n, GROUP[H][1], H] == 1)).all())
            for n in range(len(y)) if (y[n, GROUP[H][1], H] == 1).any()]
    lev = [bool((pred[n, GROUP[F][1], F] == (y[n, GROUP[F][1], F] == 1)).all())
           for n in range(len(y)) if (y[n, GROUP[F][1], F] == 1).any()]
    return {"micro_f1": f1(*tot), "tp": int(tot[0]), "fp": int(tot[1]), "fn": int(tot[2]),
            "unit_macro_f1": float(np.mean(list(up.values()))), "n_units_macro": len(up), "exact_list": exact,
            "n": len(y), "per_disease": per, "kidney_set_exact": [sum(side), len(side)],
            "vert_set_exact": [sum(lev), len(lev)]}


pv = READ[rn][iv]
pred = np.zeros((len(v6), NU, ND), dtype=bool)
for d in range(ND):
    pred[:, :, d] = predict(pv[:, :, d], d, cfg[d]["t"], cfg[d]["k"], cfg[d]["src"], cv[:, d], cfg[d]["g"])
# calib-set lists with the chosen cfg (in-sample)
pc_all = np.zeros((len(cal), NU, ND), dtype=bool)
for d in range(ND):
    pc_all[:, :, d] = predict(READ[rn][ic][:, :, d], d, cfg[d]["t"], cfg[d]["k"], cfg[d]["src"], cc[:, d], cfg[d]["g"])
Path(a.out_prefix).parent.mkdir(parents=True, exist_ok=True)
n_none = 0
with open(a.out_prefix, "w") as f:
    for n, r in enumerate(v6):
        line = unit_list_line(lay, pred[n].astype(np.int8))
        back, bad = parse_unitlist(line, lay)
        assert bad == 0 and back == {(int(u), int(d)) for u, d in zip(*np.nonzero(pred[n]))}
        n_none += line.endswith(" none")
        f.write(json.dumps({"case_id": r["case_id"], "unit_list": line, "source": f"{a.name} ({a.source} aux, {rn})"})
                + "\n")
preds = {f"{a.name}": (pred, n_none)}
for s in a.self:
    nm, p = s.split("=", 1)
    g = {json.loads(l)["case_id"]: json.loads(l) for l in open(root / p if not p.startswith("/") else p)}
    ps = np.zeros((len(v6), NU, ND), dtype=bool)
    for n, r in enumerate(v6):
        for u, d in g[r["case_id"]].get("unit_list_pairs", []):
            ps[n, u, d] = True
    preds[f"{nm} 自生"] = (ps, sum(not g[r["case_id"]].get("unit_list_pairs") for r in v6))
po = np.stack([yv[n] == 1 for n in range(len(v6))])
preds["oracle"] = (po, int(sum(not po[n].any() for n in range(len(v6)))))
res = {"name": a.name, "source": a.source, "readout": rn, "calib_n": len(cal), "calib_list_micro_f1": calib_micro,
       "readout_calib_micro_f1": per_read, "min_pos": MIN_POS,
       "cfg": {DIS[d]: cfg[d] for d in range(ND)},
       "calib": {"list": table(pc_all, yc, "list"), "masked": table(pc_all, yc, "masked")},
       "val600": {k: {"n_none": nn, "list": table(pp, yv, "list"), "masked": table(pp, yv, "masked")}
                  for k, (pp, nn) in preds.items()}}
Path(a.json).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(a.json, "w"), ensure_ascii=False, indent=1)


# ---- markdown (aggregates only)
def fm(x):
    return "—" if x != x else f"{x:.3f}"


V = res["val600"]
names = list(V)
L = [f"# {a.name} 清單校準（{a.source} aux heads → Abnormal units 清單）", "",
     f"校準集：val 中 val600 以外的 {len(cal)} 例（seed 20261125）。目標＝每個疾病的清單 F1（對 oracle 清單：oracle 行只寫標籤 1 "
     "的 (單元, 疾病) 對，標籤 0 與遮罩對都算「沒列」）。病例層級疾病：該疾病所有單元的平均機率 ≥ t → 整組單元列出；"
     "單元層級（腎水腫兩腎、骨折 T8–L5）：單元機率 ≥ t，再取前 k 個。校準集陽性病例 < 5 的疾病（腹主動脈瘤：校準集 0 例）固定用分類器機率 ≥ 0.5（校準集上其餘病例層級疾病都選了 cue）。"
     f"讀出層：{rn}（校準清單 micro F1：{', '.join(f'{k} {v:.3f}' for k, v in per_read.items())}）。test 未讀取。", "",
     "分數來源（每個疾病在校準集上選）：aux＝aux head 機率；cue＝prompt 內 14 類分類器機率（推論時本來就有）；"
     "aux+cue 門檻＝分類器機率 ≥ g 才列，再用 aux 機率 ≥ t 取前 k 個單元。",
     "", "| 疾病 | 類型 | 分數來源 | 閾值 t | cue 門檻 g | top-k | 校準集陽性病例 | 校準 F1 |",
     "|---|---|---|---|---|---|---|---|"]
for d in range(ND):
    kind = GROUP[d][0]
    c = cfg[d]
    L.append(f"| {ZH[DIS[d]]} | {'單元層級' if kind == 'unit' else '病例層級（整組單元）'} | {c['src']} | {c['t']:.2f}"
             f"{'（陽性不足，固定）' if c['fallback'] else ''} | "
             f"{c['g']:.2f} | {'—' if kind == 'case' else ('不限' if c['k'] == 99 else c['k'])} | {c['calib_pos_cases']} | "
             f"{fm(c['calib_f1'])} |")
for mode, title, note in (
        ("list", "val600 清單 F1（對 oracle 清單；標籤 0 與遮罩都算沒列＝校準目標）", ""),
        ("masked", "val600 清單 F1（score_list_Y1.py 定義：遮罩對不計；Y1 自生骨折 .185 用此定義）", "")):
    L += ["", f"## {title}", "", "| 指標 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    L.append("| micro F1（所有對） | " + " | ".join(fm(V[k][mode]["micro_f1"]) for k in names) + " |")
    L.append("| 單元 macro F1（陽性 ≥ 5） | " + " | ".join(fm(V[k][mode]["unit_macro_f1"]) for k in names) + " |")
    L.append("| 整份清單完全一致 | " + " | ".join(f"{V[k][mode]['exact_list']}/{V[k][mode]['n']}" for k in names) + " |")
    if mode == "list":
        L.append("| 清單為 none | " + " | ".join(str(V[k]["n_none"]) for k in names) + " |")
        L.append("| 腎臟集合完全一致（oracle 有腎水腫單元） | " + " | ".join(
            f"{V[k][mode]['kidney_set_exact'][0]}/{V[k][mode]['kidney_set_exact'][1]}" for k in names) + " |")
        L.append("| 椎體集合完全一致（oracle 有骨折椎體） | " + " | ".join(
            f"{V[k][mode]['vert_set_exact'][0]}/{V[k][mode]['vert_set_exact'][1]}" for k in names) + " |")
    for d in DIS:
        L.append(f"| {ZH[d]}（陽性對 {V[a.name][mode]['per_disease'][d]['pos']}） | "
                 + " | ".join(fm(V[k][mode]["per_disease"][d]["f1"]) for k in names) + " |")
Path(a.md).parent.mkdir(parents=True, exist_ok=True)
Path(a.md).write_text("\n".join(L) + "\n")
print(f"[val600] " + " | ".join(f"{k}: list micro {V[k]['list']['micro_f1']:.3f} fx {V[k]['list']['per_disease']['fracture']['f1']:.3f}"
                                f" / masked micro {V[k]['masked']['micro_f1']:.3f} fx {V[k]['masked']['per_disease']['fracture']['f1']:.3f}"
                                for k in names))
