"""Compare pbt_wall5 stage files (built from crop_int16) with airway_emb_5mm/stage5 (built from raw) on overlap ids.
Checks: hu / lobe / lobe15 arrays bit-identical, bbox, shape, vs, zooms_native, sim record, densitometry json.
usage: python src/pbt5_verify_stage.py --ids-file lists/verify_ids.txt --mine stage_verify  -> logs/verify_stage.csv + summary"""
import argparse
import json
from pathlib import Path

import numpy as np
import blosc2

A = Path("/media/daikso/Tony/CT-rate/owl18/pbt_wall5/seg")
REF = Path("/media/daikso/Tony/CT-rate/owl18/airway_emb_5mm/stage5")


def un(b):
    return blosc2.unpack_array2(np.asarray(b).tobytes())


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p + k + "."))
        else:
            out[p + k] = v
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--ids-file", required=True)
ap.add_argument("--mine", default="stage_verify")
ap.add_argument("--ref", default=str(REF))
ap.add_argument("--out", default="verify_stage.csv")
a = ap.parse_args()
ids = [l.strip() for l in open(a.ids_file) if l.strip()]
rows = []
for cid in ids:
    pm, pr = A / a.mine / f"{cid}.npz", Path(a.ref) / f"{cid}.npz"
    if not (pm.exists() and pr.exists()):
        rows.append(dict(id=cid, status="missing"))
        continue
    m, r = np.load(pm), np.load(pr)
    row = dict(id=cid, status="ok")
    for k in ("hu", "lobe", "lobe15"):
        x, y = un(m[k]), un(r[k])
        row[f"{k}_same_shape"] = x.shape == y.shape
        row[f"{k}_ndiff"] = int((x != y).sum()) if x.shape == y.shape else -1
        row[f"{k}_maxabs"] = int(np.abs(x.astype(np.int32) - y.astype(np.int32)).max()) if x.shape == y.shape else -1
    for k in ("bbox", "shape", "vs", "zooms_native"):
        row[f"{k}_eq"] = bool(np.array_equal(m[k], r[k]))
    row["zooms_native_maxdiff"] = float(np.abs(m["zooms_native"] - r["zooms_native"]).max())
    row["sim_eq"] = json.loads(str(m["sim"])) == json.loads(str(r["sim"]))
    dm, dr = flat(json.loads(str(m["dens"]))), flat(json.loads(str(r["dens"])))
    diffs = [abs(dm[k] - dr[k]) / max(abs(dr[k]), 1e-9) for k in dr if isinstance(dr[k], (int, float)) and k in dm]
    row["dens_keys_eq"] = set(dm) == set(dr)
    row["dens_max_reldiff"] = float(max(diffs)) if diffs else float("nan")
    row["identical"] = all(row[f"{k}_ndiff"] == 0 for k in ("hu", "lobe", "lobe15")) and all(row[f"{k}_eq"] for k in ("bbox", "shape", "vs", "zooms_native")) \
        and row["sim_eq"] and row["dens_keys_eq"] and row["dens_max_reldiff"] == 0
    rows.append(row)
import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(A / "logs" / a.out, index=False)
ok = df[df.status == "ok"]
print(df.to_string(max_cols=30))
print(f"\nSUMMARY n={len(ok)} identical={int(ok.identical.sum())} hu_ndiff_total={int(ok.hu_ndiff.sum())} "
      f"lobe_ndiff_total={int(ok.lobe_ndiff.sum())} lobe15_ndiff_total={int(ok.lobe15_ndiff.sum())} "
      f"bbox_eq={int(ok.bbox_eq.sum())} zooms_eq={int(ok.zooms_native_eq.sum())} sim_eq={int(ok.sim_eq.sum())} "
      f"dens_max_reldiff={ok.dens_max_reldiff.max():.3g}")
