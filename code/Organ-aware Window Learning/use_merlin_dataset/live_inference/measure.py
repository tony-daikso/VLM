"""Site measurements + A+ report measurement inputs for one job (original feature scripts, single id).
  aaa_geom.py  -> abd_eq_rmax (mm; robust max abdominal aortic equivalent diameter)   -> aorta_max_diameter_cm (train calib)
  sp_geom.py   -> sp_cc_main_cm, sp_ml                                               -> spleen_length_cm (train calib), volume
  bd_hu.py     -> liver_hu, spleen_hu (= analysis_biliary hu_all_final.csv columns used by build_jsonl.load_hu)
  hs_hu.py     -> liver_vox (liver volume; 3 mm voxels = 0.027 mL)
  L1 HU        -> cg_l1hu.py (geom15 hu_body on the 1.5 mm Dataset292 seg15 of frac_one/sub-pipeline; L2 fallback when L1
                  sclerotic/cement; no report-based fracture rule live: no report exists)
Writes JOB/work/measurements.json (site contract incl. _notes) and JOB/work/measure_report.json ({"measure": {...},
"hu": {...}} for report/build_one_prompt.py; aortoiliac wall HU needs the ath crops: absent until wired).
usage: python measure.py JOB_DIR
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common_live import AC, MODELS, PY, Job, write_json  # noqa: E402

SCRIPTS = {"aaa_geom": AC / "aaa/aaa_geom.py", "sp_geom": AC / "splenomegaly/sp_geom.py", "bd_hu": AC / "biliary/bd_hu.py",
           "hs_hu": AC / "steatosis/hs_hu.py"}
L1HU = Path.home() / "OWL/cg10k_best/cg_l1hu.py"


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def run_scripts(job: Job):
    import pandas as pd
    d = job.sub("feat")
    (d / "ids.txt").write_text(job.cid + "\n")
    out = {}
    for n, s in SCRIPTS.items():
        csv = d / f"{s.stem}.csv"
        if not csv.exists():
            t = time.time()
            r = subprocess.run([str(PY), "-W", "ignore", str(s), str(d / "ids.txt"), str(job.base / "prep"), str(job.base / "masks"),
                                str(csv), "1"], capture_output=True, text=True, cwd=str(s.parent))
            job.timing(f"measure:{n}", time.time() - t, rc=r.returncode)
            if r.returncode != 0 or not csv.exists():
                out[n] = {"_error": (r.stderr or r.stdout)[-300:]}
                continue
        df = pd.read_csv(csv)
        row = df[df.study_id.astype(str) == job.cid]
        out[n] = row.iloc[0].to_dict() if len(row) else {}
    return out


def l1_hu(job: Job):
    import pandas as pd
    seg = job.work / "frac/v15/seg15"
    if not (seg / f"{job.cid}.npz").exists():
        return None, "no 1.5 mm vertebra segmentation (fracture sub-pipeline not run)"
    d = job.sub("feat", "l1hu")
    q = d / "no_reports.csv"
    pd.DataFrame({"EXAMID": [job.cid], "fx_cat": ["not_mentioned"], "fx_quote": [""]}).to_csv(q, index=False)
    sd = d / "seg15"
    sd.mkdir(exist_ok=True)
    if not (sd / f"{job.cid}.npz").exists():
        (sd / f"{job.cid}.npz").symlink_to(seg / f"{job.cid}.npz")
    t = time.time()
    r = subprocess.run([str(PY), "-W", "ignore", str(L1HU), str(sd), str(q), str(d), "1"], capture_output=True, text=True)
    job.timing("measure:l1hu", time.time() - t, rc=r.returncode)
    p = d / "osteo_hu_label.csv"
    if r.returncode != 0 or not p.exists():
        return None, "cg_l1hu failed: " + (r.stderr or r.stdout)[-200:]
    row = pd.read_csv(p).set_index("study_id").loc[job.cid]
    return row, None


def run(job: Job):
    t0 = time.time()
    S = run_scripts(job)
    cal = json.loads((MODELS / "report_prompt/measure_calibration.json").read_text())
    a, sp, bd, hs = S.get("aaa_geom", {}), S.get("sp_geom", {}), S.get("bd_hu", {}), S.get("hs_hu", {})
    m, notes = {}, {}
    mm = _num(a.get("abd_eq_rmax"))
    if mm is not None:
        c = cal["aaa_cm"]
        m["aorta_max_diameter_cm"] = round(c["a"] * mm / 10 + c["b"], 1)
        m["aorta_max_diameter_raw_mm"] = round(mm, 1)
        notes["aorta_max_diameter_cm"] = f"TotalSegmentator 主動脈最大等效徑，經 train 報告數值線性校正（MAE {c['mae_train']:.2f} cm）"
    cc = _num(sp.get("sp_cc_main_cm"))
    if cc is not None:
        c = cal["spleen_cm"]
        m["spleen_length_cm"] = round(c["a"] * cc + c["b"], 1)
        m["spleen_cc_raw_cm"] = round(cc, 1)
        notes["spleen_length_cm"] = f"脾臟上下徑經 train 校正（MAE {c['mae_train']:.2f} cm）"
    if _num(sp.get("sp_ml")) is not None:
        m["spleen_volume_ml"] = round(_num(sp["sp_ml"]), 0)
    lh, sh = _num(bd.get("liver_hu")), _num(bd.get("spleen_hu"))
    if lh is not None:
        m["liver_hu_mean"] = round(lh, 1)
    if sh is not None:
        m["spleen_hu_mean"] = round(sh, 1)
    if lh is not None or sh is not None:
        notes["liver_hu_mean"] = "肝／脾 CT 值 = production 特徵腳本 bd_hu（TS fast 3 mm 遮罩內中位數，整數 HU；與 A+ 報告 prompt 同一來源）"
    if lh is not None and sh is not None:
        m["liver_minus_spleen_hu"] = round(lh - sh, 1)
        notes["liver_minus_spleen_hu"] = "< -10 HU 提示脂肪肝（參考）"
    if _num(hs.get("liver_vox")) is not None:
        m["liver_volume_ml"] = round(_num(hs["liver_vox"]) * 0.027, 0)
    row, why = l1_hu(job)
    if row is not None and _num(row.get("hu")) is not None:
        m["bone_hu"] = round(float(row["hu"]), 0)
        m["bone_hu_level"] = str(row.get("level_used"))
        notes["bone_hu"] = "椎體海綿骨中位 HU（1.5 mm 椎體分割，正中矢狀切面）；≤110 骨質疏鬆、≤160 篩檢（專案定義）"
    elif why:
        notes["bone_hu"] = f"未量測：{why}"
    m["_notes"] = notes
    write_json(job.work / "measurements.json", m)
    rep = {"measure": {k: _num(v) for k, v in (("abd_eq_rmax", a.get("abd_eq_rmax")), ("sp_cc_main_cm", sp.get("sp_cc_main_cm")),
                                               ("sp_ml", sp.get("sp_ml"))) if _num(v) is not None},
           "hu": {k: v for k, v in (("liver_hu", lh), ("spleen_hu", sh)) if v is not None}}
    write_json(job.work / "measure_report.json", rep)
    job.timing("measure_total", time.time() - t0)
    print(json.dumps({k: v for k, v in m.items() if k != "_notes"}, ensure_ascii=False), flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    run(Job(ap.parse_args().job_dir))


if __name__ == "__main__":
    main()
