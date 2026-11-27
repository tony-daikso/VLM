#!/usr/bin/env python3
"""H_trunk pilot inference (Spark GB10): all5mm vol5 (5 mm sim, via a5_prep.load_vol5) -> tmp NIfTI ->
TotalSegmentator 2.18.0 task trunk_cavities (343; 1 abdominal_cavity, 2 thoracic_cavity, 3 pericardium, 4 mediastinum;
resample 1.5 mm, no fast) -> masks/<id>.nii.gz (uint8, on the vol5 grid).  Input only from vol5; temp NIfTI deleted per case.
Per-case timings -> logs/infer_times.csv (append; done cases skipped).  Failures -> logs/failed.jsonl.
usage: TOTALSEG_HOME_DIR=... python h_infer.py --ids pilot_cases.csv [--limit N]"""
import argparse, csv, datetime as dt, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

H = Path(os.environ.get("H_ROOT", Path.home() / "Desktop/Tony/hiatal_hernia_5mm/H_trunk"))
VOL5 = Path(os.environ.get("VOL5", Path.home() / "Desktop/Tony/all5mm/vol5"))
sys.path.insert(0, str(Path.home() / "Desktop/Tony/all5mm/src"))
from a5_prep import load_vol5  # noqa: E402


def say(m):
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=str(H / "pilot_cases.csv"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import nibabel as nib, torch
    from totalsegmentator.python_api import totalsegmentator
    import importlib.metadata as im
    ids = [r["case_id"] for r in csv.DictReader(open(a.ids))]
    if a.limit:
        ids = ids[:a.limit]
    (H / "masks").mkdir(exist_ok=True); (H / "tmp_nii").mkdir(exist_ok=True); (H / "logs").mkdir(exist_ok=True)
    tf = H / "logs" / "infer_times.csv"
    new = not tf.exists()
    fh = open(tf, "a", newline=""); w = csv.writer(fh)
    if new:
        w.writerow(["case_id", "t_load_s", "t_ts_s", "t_save_s", "t_total_s", "shape", "zooms", "labels", "vox_1", "vox_2", "vox_3", "vox_4", "finished"])
    say(f"TS {im.version('TotalSegmentator')} nnunetv2 {im.version('nnunetv2')} torch {torch.__version__} "
        f"cuda {torch.cuda.is_available()} {torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}; {len(ids)} ids")
    n_ok = n_fail = 0
    for i, cid in enumerate(ids):
        out = H / "masks" / f"{cid}.nii.gz"
        if out.exists():
            continue
        src = VOL5 / f"{cid}.npz"
        if not src.exists():
            src = VOL5 / f"{cid}.nii.gz"
        tmp = H / "tmp_nii" / f"{cid}_0000.nii.gz"
        t0 = time.time()
        try:
            img = load_vol5(src)
            nib.save(img, tmp)
            t1 = time.time()
            seg = totalsegmentator(str(tmp), None, ml=True, task="trunk_cavities", device="gpu", quiet=True)
            t2 = time.time()
            s = np.asarray(seg.dataobj).astype(np.uint8)
            assert s.shape == img.shape, (s.shape, img.shape)
            assert np.allclose(seg.affine, img.affine, atol=1e-3), "affine mismatch"
            o = nib.Nifti1Image(s, img.affine); o.set_qform(img.affine, code=1); o.set_sform(img.affine, code=1)
            nib.save(o, str(out) + ".part.nii.gz"); os.replace(str(out) + ".part.nii.gz", out)
            t3 = time.time()
            cnt = np.bincount(s.ravel(), minlength=5)
            w.writerow([cid, f"{t1-t0:.2f}", f"{t2-t1:.2f}", f"{t3-t2:.2f}", f"{t3-t0:.2f}", "x".join(map(str, s.shape)),
                        "x".join(f"{z:.3f}" for z in img.header.get_zooms()), ";".join(str(v) for v in np.nonzero(cnt)[0]),
                        *[int(c) for c in cnt[1:5]], dt.datetime.now().isoformat(timespec="seconds")]); fh.flush()
            n_ok += 1
            say(f"{i+1}/{len(ids)} {cid} ok load {t1-t0:.1f}s ts {t2-t1:.1f}s total {t3-t0:.1f}s labels {np.nonzero(cnt)[0].tolist()}")
        except Exception as e:
            n_fail += 1
            with open(H / "logs" / "failed.jsonl", "a") as f:
                f.write(json.dumps({"case_id": cid, "err": repr(e), "tb": traceback.format_exc()[-2000:]}) + "\n")
            say(f"{i+1}/{len(ids)} {cid} FAILED {e!r}")
        finally:
            if tmp.exists():
                tmp.unlink()
    say(f"done ok={n_ok} failed={n_fail}")


if __name__ == "__main__":
    main()
