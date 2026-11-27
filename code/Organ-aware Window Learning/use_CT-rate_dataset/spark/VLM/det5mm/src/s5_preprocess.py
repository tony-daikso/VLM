"""det5mm step 5b: resumable equivalent of `nnUNetv2_preprocess -d 951 -plans_name nnUNetResEncUNetLPlans -c 3d_fullres`.
Same calls as DefaultPreprocessor.run + preprocess_dataset (run_case_save per case with the moved Dataset913 plans and the
preprocessed dataset.json; gt_segmentations copy), but cases already saved are skipped instead of rmtree-ing the folder.
Each case is written to a tmp name and renamed (.pkl last) so a killed run never leaves a half case that looks done.
usage: python s5_preprocess.py [--workers 8] [--wait]   (--wait: keep picking up new raw cases until DONE_s3.json)
"""
import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

D = Path(os.environ.get("DET5", str(Path.home() / "Desktop/Tony/VLM/det5mm")))
os.environ.update(nnUNet_raw=str(D / "nnUNet_raw"), nnUNet_preprocessed=str(D / "nnUNet_preprocessed"), nnUNet_results=str(D / "nnUNet_results"))
DS, PL, CFG = "Dataset951_CTRATE5mmNod", "nnUNetResEncUNetLPlans", "3d_fullres"
RAW, PRE = D / "nnUNet_raw" / DS, D / "nnUNet_preprocessed" / DS
_G = {}


def _init():
    os.nice(5)
    import torch
    torch.set_num_threads(1)
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pm = PlansManager(str(PRE / f"{PL}.json"))
    cm = pm.get_configuration(CFG)
    _G.update(pm=pm, cm=cm, dj=json.load(open(PRE / "dataset.json")), pp=cm.preprocessor_class(verbose=False),
              out=PRE / cm.data_identifier)


def one(k):
    t = time.time()
    try:
        tmpd = _G["out"] / ".tmp"
        tmpd.mkdir(exist_ok=True)
        _G["pp"].run_case_save(str(tmpd / k), [str(RAW / "imagesTr" / f"{k}_0000.nii.gz")], str(RAW / "labelsTr" / f"{k}.nii.gz"),
                               _G["pm"], _G["cm"], _G["dj"])
        for suf in (".b2nd", "_seg.b2nd", ".pkl"):
            os.replace(tmpd / f"{k}{suf}", _G["out"] / f"{k}{suf}")
        shutil.copy(RAW / "labelsTr" / f"{k}.nii.gz", PRE / "gt_segmentations" / f"{k}.nii.gz")
        return k, None, time.time() - t
    except Exception as e:  # noqa: BLE001
        import traceback
        return k, (repr(e) + traceback.format_exc()[-400:])[:900], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--wait", action="store_true")
    a = ap.parse_args()
    say = lambda m: print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {m}", flush=True)
    _init()
    out = _G["out"]
    out.mkdir(parents=True, exist_ok=True)
    (PRE / "gt_segmentations").mkdir(exist_ok=True)
    say(f"preprocess {DS} {PL} {CFG} -> {out}")
    pool = mp.get_context("spawn").Pool(a.workers, initializer=_init)
    t0, n, tsum, fails = time.time(), 0, 0.0, set()
    while not (D / "STOP").exists():
        ready = sorted(p.name[:-len(".nii.gz")] for p in (RAW / "labelsTr").glob("*.nii.gz") if not p.name.endswith(".tmp.nii.gz"))
        todo = [k for k in ready if not (out / f"{k}.pkl").exists() and k not in fails]
        for k, err, s in pool.imap_unordered(one, todo):
            if err:
                fails.add(k)
                say(f"FAILED {k} {err[:300]}")
                continue
            n += 1
            tsum += s
            if n % 200 == 0:
                say(f"preprocessed {n} this run; mean {tsum / n:.1f} s/case/worker")
        if not a.wait or ((D / "logs" / "DONE_s3.json").exists() and not todo):
            break
        time.sleep(60)
    pool.close(); pool.join()
    shutil.rmtree(out / ".tmp", ignore_errors=True)
    n_raw = len(list((RAW / "labelsTr").glob("*.nii.gz")))
    n_pre = len(list(out.glob("*.pkl")))
    s = dict(n_raw=n_raw, n_pre=n_pre, this_run=n, failed=sorted(fails), seconds=round(time.time() - t0),
             mean_s_per_case_worker=round(tsum / max(n, 1), 2), finished=f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    say(f"finished {s}")
    if n_pre == n_raw and (D / "logs" / "DONE_s3.json").exists():
        (D / "logs" / "DONE_s5.json").write_text(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
