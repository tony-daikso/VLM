#!/usr/bin/env python3
"""Two-step generation, mixed-list arms (CPU, val600 only): merge two existing "Abnormal units:" lists per case.

  M1 = T2 list (Y2 aux L27 + cue) with ALL hydronephrosis pairs replaced by the hydronephrosis pairs of Y1's own
       greedy list (infer/val600/Y1/gen_val600.jsonl, field unit_list_pairs) of the same case;
  M2 = Y1's own greedy list with ALL fracture pairs replaced by the fracture pairs of the T2 list.
  -> M1 and M2 differ only in the other 12 diseases (T2: classifier cue; M2: Y1 self).
Replacement is per disease column over every unit (so a pair on a unit outside the usual kidney / T8-L5 group would be
replaced as well; counted in the md). Y1 items that did not parse (unit_list_unparsed) are dropped, as in the scoring
of Y1's own list. Lines are written with code_Y1/tr_data.unit_list_line (= T prefix / oracle / Y1 training format) and
round-trip checked with parse_unitlist. List scoring = calib_list.py table() unchanged (list F1 with both definitions,
kidney / vertebra exact-set counts); T2 and Y1 self columns must reproduce logs/T/list_T2_val600.json.

  python mix_list.py --root <token_route> [--t2 infer/val600/T2/prefix_T2_val600.jsonl]
      [--y1 infer/val600/Y1/gen_val600.jsonl] --out-dir infer/val600 --md logs/M/list_M_val600.md
      --json logs/M/list_M_val600.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--t2", default="infer/val600/T2/prefix_T2_val600.jsonl")
ap.add_argument("--y1", default="infer/val600/Y1/gen_val600.jsonl")
ap.add_argument("--val600", default="data/val600.jsonl")
ap.add_argument("--out-dir", default="infer/val600")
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
GROUP = {}
for d, dn in enumerate(DIS):
    us = [i for i, u in enumerate(U) if u["aux"].get(dn) in ("case", "unit")]
    kinds = {U[i]["aux"][dn] for i in us}
    assert len(kinds) == 1, (dn, kinds)
    GROUP[d] = (kinds.pop(), us)
H, F = DIS.index("hydronephrosis"), DIS.index("fracture")


def rp(p):
    return root / p if not str(p).startswith("/") else Path(p)


def labels(rows):   # = calib_list.py labels()
    y = np.full((len(rows), NU, ND), -1, dtype=np.int8)
    for n, r in enumerate(rows):
        assert r["split"] == "val"
        for u, d, v, src in r["aux"]:
            if src == 2 and v == 1:      # --aux-fx-other neg
                continue
            y[n, u, d] = v
    return y


def counts(pred, y, mode="list"):   # = calib_list.py counts()
    if mode == "list":
        return (int((pred & (y == 1)).sum()), int((pred & (y != 1)).sum()), int((~pred & (y == 1)).sum()))
    m = y >= 0
    return (int((pred & (y == 1) & m).sum()), int((pred & (y == 0) & m).sum()), int((~pred & (y == 1) & m).sum()))


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")


def table(pred, y, mode="list"):   # = calib_list.py table()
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
    side = [bool((pred[n, GROUP[H][1], H] == (y[n, GROUP[H][1], H] == 1)).all())
            for n in range(len(y)) if (y[n, GROUP[H][1], H] == 1).any()]
    lev = [bool((pred[n, GROUP[F][1], F] == (y[n, GROUP[F][1], F] == 1)).all())
           for n in range(len(y)) if (y[n, GROUP[F][1], F] == 1).any()]
    return {"micro_f1": f1(*tot), "tp": int(tot[0]), "fp": int(tot[1]), "fn": int(tot[2]),
            "unit_macro_f1": float(np.mean(list(up.values()))), "n_units_macro": len(up), "exact_list": exact,
            "n": len(y), "per_disease": per, "kidney_set_exact": [sum(side), len(side)],
            "vert_set_exact": [sum(lev), len(lev)]}


v6 = [json.loads(l) for l in open(rp(a.val600))]
cids = [r["case_id"] for r in v6]
yv = labels(v6)
t2 = {json.loads(l)["case_id"]: json.loads(l)["unit_list"] for l in open(rp(a.t2))}
y1 = {json.loads(l)["case_id"]: json.loads(l) for l in open(rp(a.y1))}
assert set(t2) == set(cids) and set(y1) >= set(cids)

P_T2 = np.zeros((len(v6), NU, ND), dtype=bool)
P_Y1 = np.zeros((len(v6), NU, ND), dtype=bool)
y1_unparsed = y1_canon_same = 0
for n, c in enumerate(cids):
    s, bad = parse_unitlist(t2[c], lay)
    assert bad == 0, c
    for u, d in s:
        P_T2[n, u, d] = True
    r = y1[c]
    for u, d in r.get("unit_list_pairs", []):
        P_Y1[n, u, d] = True
    y1_unparsed += int(bool(r.get("unit_list_unparsed")))
    y1_canon_same += unit_list_line(lay, P_Y1[n].astype(np.int8)) == (r.get("unit_list") or "").strip()

M1 = P_T2.copy()
M1[:, :, H] = P_Y1[:, :, H]
M2 = P_Y1.copy()
M2[:, :, F] = P_T2[:, :, F]
# the arms really differ only where intended
assert (M1[:, :, F] == M2[:, :, F]).all() and (M1[:, :, H] == M2[:, :, H]).all()
out_group = {"Y1 腎水腫": int(P_Y1[:, [u for u in range(NU) if u not in GROUP[H][1]], H].sum()),
             "T2 骨折": int(P_T2[:, [u for u in range(NU) if u not in GROUP[F][1]], F].sum())}

stats = {}
for name, P, base in (("M1", M1, P_T2), ("M2", M2, P_Y1)):
    od = rp(a.out_dir) / name
    od.mkdir(parents=True, exist_ok=True)
    nn = nch = 0
    with open(od / f"prefix_{name}_val600.jsonl", "w") as f:
        for n, c in enumerate(cids):
            line = unit_list_line(lay, P[n].astype(np.int8))
            back, bad = parse_unitlist(line, lay)
            assert bad == 0 and back == {(int(u), int(d)) for u, d in zip(*np.nonzero(P[n]))}
            nn += line.endswith(" none")
            nch += not (P[n] == base[n]).all()
            src = ("M1 (T2 list, hydronephrosis pairs from Y1 self greedy)" if name == "M1"
                   else "M2 (Y1 self greedy list, fracture pairs from T2)")
            f.write(json.dumps({"case_id": c, "unit_list": line, "source": src}) + "\n")
    stats[name] = {"n_none": nn, "n_changed_vs_base": nch, "base": "T2" if name == "M1" else "Y1 self"}
    print(f"[{name}] wrote {od / f'prefix_{name}_val600.jsonl'}: none {nn}, cases changed vs base {nch}")
n_diff_12 = int(sum(not (M1[n] == M2[n]).all() for n in range(len(v6))))

po = yv == 1
preds = {"M1": M1, "M2": M2, "T2": P_T2, "Y1 自生": P_Y1, "oracle": po}
res = {"val600": {k: {"n_none": int(sum(not p[n].any() for n in range(len(v6)))), "list": table(p, yv, "list"),
                      "masked": table(p, yv, "masked")} for k, p in preds.items()},
       "stats": stats, "y1_unparsed_rows": y1_unparsed, "y1_canonical_line_identical": y1_canon_same,
       "pairs_outside_group": out_group, "cases_M1_ne_M2": n_diff_12}
# sanity: T2 / Y1 columns must reproduce logs/T/list_T2_val600.json
ref = rp("logs/T/list_T2_val600.json")
if ref.exists():
    R = json.loads(ref.read_text())["val600"]
    for k in ("T2", "Y1 自生"):
        for mode in ("list", "masked"):
            for d in DIS:
                assert abs(R[k][mode]["per_disease"][d]["f1"] - res["val600"][k][mode]["per_disease"][d]["f1"]) < 1e-9 \
                    or R[k][mode]["per_disease"][d]["f1"] != R[k][mode]["per_disease"][d]["f1"], (k, mode, d)
            assert R[k]["list"]["kidney_set_exact"] == res["val600"][k]["list"]["kidney_set_exact"]
            assert R[k]["list"]["vert_set_exact"] == res["val600"][k]["list"]["vert_set_exact"]
    res["sanity_vs_list_T2"] = "T2 and Y1 self per-disease F1 + exact-set counts identical"
    print("[sanity] T2 / Y1 self reproduce logs/T/list_T2_val600.json")
Path(rp(a.json)).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(rp(a.json), "w"), ensure_ascii=False, indent=1)


def fm(x):
    return "—" if x != x else f"{x:.3f}"


V = res["val600"]
names = list(V)
L = ["# 混合清單 M1／M2（val600，只做推論；清單合併檢查）", "",
     "- M1＝T2 清單，所有腎水腫項目換成同一例 Y1 自生 greedy 清單的腎水腫項目。",
     "- M2＝Y1 自生 greedy 清單，所有骨折項目換成同一例 T2 清單的骨折項目。",
     "- M1 與 M2 只差在其餘 12 個疾病（T2＝分類器 cue；M2＝Y1 自生）。"
     f"兩者清單不同的病例：{n_diff_12}/600。",
     f"- 改動病例數：M1 對 T2 {stats['M1']['n_changed_vs_base']}/600；M2 對 Y1 自生 {stats['M2']['n_changed_vs_base']}/600。",
     f"- Y1 自生清單有無法解析項目的列：{y1_unparsed}（丟棄，同 Y1 自生清單的計分）；"
     f"Y1 原始清單行與 unit_list_line 重寫後逐字相同：{y1_canon_same}/600（M2 一律用 unit_list_line 重寫，格式同 T 前綴檔）。",
     f"- 標準單元組以外的項目：Y1 腎水腫 {out_group['Y1 腎水腫']}、T2 骨折 {out_group['T2 骨折']}。",
     "- 計分程式＝calib_list.py 的 table()，T2 與 Y1 自生欄位與 list_T2_val600.json 完全相同（已斷言）。test 未讀取。"]
for mode, title in (("masked", "清單 F1（score_list_Y1.py 定義：遮罩對不計；T 報告主表用此定義）"),
                    ("list", "清單 F1（對 oracle 清單；標籤 0 與遮罩都算沒列＝校準目標）")):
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
        L.append(f"| {ZH[d]}（陽性對 {V['T2'][mode]['per_disease'][d]['pos']}） | "
                 + " | ".join(fm(V[k][mode]["per_disease"][d]["f1"]) for k in names) + " |")
Path(rp(a.md)).write_text("\n".join(L) + "\n")
print("[list] " + " | ".join(f"{k}: masked hyd {V[k]['masked']['per_disease']['hydronephrosis']['f1']:.3f} "
                              f"fx {V[k]['masked']['per_disease']['fracture']['f1']:.3f} kidney "
                              f"{V[k]['list']['kidney_set_exact']} vert {V[k]['list']['vert_set_exact']}" for k in names))
