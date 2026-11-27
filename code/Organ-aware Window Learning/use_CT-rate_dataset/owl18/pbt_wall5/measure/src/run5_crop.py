"""pbt_wall5 measure, rebuild path (Spark CPU).  airway_emb_5mm/stage5 + stagethin were deleted by their owner on 11-19 15:17-15:25
(CT-rate, Spark and nano5), after 647 cases had been measured from them.  The 5 mm-sim image is therefore rebuilt IN MEMORY with
pbt_wall5/seg/src/pbt5_prep.py (copied verbatim here as pbt5_prep_ref.py, md5 45c7e04bb3d37548b8027e167dca05b9; it imports
ae5_prep_ref.py = airway_emb_5mm/src/ae5_prep.py, md5 8b02844869bab6b05fb763983d63418d) -- the seg agent verified that this path
(pbt_wall/masks/crop_int16 + owl18/masks lobe crop -> canonical -> det5mm thick_slab -> resample_vs) reproduces stage5 bit for bit
(pbt_wall5/seg/logs/verify_stage.csv: hu_maxabs 0 on 26 ids).  Only the steps needed here are run (no densitometry / lobe15).
The segmentation is still airway_emb_5mm/seg5/<id>.b2 (predicted on that very image; never regenerated here).
Inputs are staged into <stage>/{crop|raw,masks,seg5,seg_thin}/ (fetch5.py: raw CT-RATE from HF + masks/seg from CT-rate; or
feed5.sh: crops) and deleted after use; a case starts when <stage>/READY_<id> exists.
Variants: 5mm (stage5-equivalent + seg5) -> work/feat ; with --qc also thinvs (thin crop on VS + seg_thin), img5 (5 mm + seg_thin),
seg5 (thin + seg5) -> work/feat_{thinvs,img5,seg5}.
usage: python run5_crop.py --stage DIR --out DIR --ids LIST [--workers 5] [--qc-ids LIST] [--loop-hours 8]"""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wallmeas as W
import pbt5_prep_ref as P
R = P.R

VS = (0.703125, 0.703125, 1.0)
MAXS, MAXA = 2500, 250
G = {}


def build(cid):
    """= pbt5_prep._prep up to resample_vs (crop path only); returns hv5, hvt, lbv (VS grid) + native zooms."""
    import nibabel as nib
    from totalsegmentator.alignment import as_closest_canonical
    if os.path.exists(f"{G['stage']}/crop/{cid}.nii.gz"):
        got, why = P.from_crop(cid)
        if got is None:
            raise ValueError(f"crop not usable: {why}")
    else:                      # raw CT-RATE volume (HF download by fetch5.py) -> ae5 raw path (pbt5_prep.from_raw, verified identical)
        got = P.from_raw(cid)
    hu_s, lab_s, aff, zooms, bbox, src = got
    lung_s = (lab_s >= 10) & (lab_s <= 14)
    img_c = as_closest_canonical(nib.Nifti1Image(hu_s.astype(np.int32), aff))
    lob_c = as_closest_canonical(nib.Nifti1Image(np.where(lung_s, lab_s - 9, 0).astype(np.uint8), aff))
    del hu_s, lab_s, lung_s
    h = np.asarray(img_c.dataobj).astype(np.int16)
    lb = np.asarray(lob_c.dataobj).astype(np.uint8)
    zc = np.array(img_c.header.get_zooms()[:3], float)
    x5, _ = R.thick_slab(np.ascontiguousarray(h.transpose(2, 1, 0)), float(zc[2]), 5.0, 0.5)
    h5 = np.clip(x5, -32768, 32767).astype(np.int16).transpose(2, 1, 0).copy()
    del x5
    hv5, lbv = R.resample_vs(h5, lb, zc)
    hvt = None
    if G["qc"] and cid in G["qc"]:
        hvt, _ = R.resample_vs(h, lb, zc)
    return hv5, hvt, lbv, zc, src


def meas(cid, hu, seg, lobe, var, extra):
    out = G["out"]
    suf = "" if var == "5mm" else "_" + var
    A = np.diag(list(VS) + [1.0])
    xs, br, meta, tmm = W.measure_case(W.Grid(np.ascontiguousarray(hu), A), W.Grid(np.ascontiguousarray(seg), A),
                                       W.Grid(np.ascontiguousarray(lobe), A), max_sections=MAXS, max_artery=MAXA)
    X = pd.DataFrame({k: v_ for k, v_ in xs.items() if np.ndim(v_) == 1})
    os.makedirs(f"{out}/work/xs{suf}", exist_ok=True); os.makedirs(f"{out}/work/feat{suf}", exist_ok=True)
    X.to_parquet(f"{out}/work/xs{suf}/{cid}.parquet", index=False)
    f = W.case_features(xs, meta)
    o = dict(volume=cid, status="ok", variant=var, feat=f, meta=meta, tm=tmm, shape=list(hu.shape), zooms=list(VS),
             caps=dict(max_sections=MAXS, max_artery=MAXA), **extra)
    p = f"{out}/work/feat{suf}/{cid}.json"
    json.dump(o, open(p + ".tmp", "w"), default=float)
    os.replace(p + ".tmp", p)
    return f


def one(cid):
    import blosc2
    st = G["stage"]
    t0 = time.time()
    try:
        if os.path.exists(f"{G['out']}/work/feat/{cid}.json") and not (G["qc"] and cid in G["qc"]):
            return dict(volume=cid, status="skip")
        hv5, hvt, lbv, zc, src = build(cid)
        tb = time.time() - t0
        seg5 = blosc2.unpack_array2(open(f"{st}/seg5/{cid}.b2", "rb").read())
        assert seg5.shape == hv5.shape == lbv.shape, (seg5.shape, hv5.shape)
        extra = dict(zooms_native=[float(x) for x in zc], src="rebuild_" + src, sim=dict(R.SIM, native_zooms=zc.tolist()))
        f = meas(cid, hv5, seg5, lbv, "5mm", extra) if not os.path.exists(f"{G['out']}/work/feat/{cid}.json") else {}
        if hvt is not None:
            segt = blosc2.unpack_array2(open(f"{st}/seg_thin/{cid}.b2", "rb").read())
            meas(cid, hvt, segt, lbv, "thinvs", extra)
            meas(cid, hv5, segt, lbv, "img5", extra)
            meas(cid, hvt, seg5, lbv, "seg5", extra)
        for q in (f"{st}/crop/{cid}.nii.gz", f"{st}/masks/{cid}.nii.gz", f"{st}/seg5/{cid}.b2", f"{st}/seg_thin/{cid}.b2",
                  str(P.ct_path(cid))):
            if os.path.exists(q):
                os.remove(q)
        return dict(volume=cid, status="ok", n_xs=f.get("n_xs"), build_s=round(tb, 1), case_s=round(time.time() - t0, 1))
    except Exception as e:
        return dict(volume=cid, status="fail", err=repr(e)[:300], tb=traceback.format_exc()[-600:], case_s=time.time() - t0)


def init(stage, out, qc):
    os.nice(10)
    import torch
    torch.set_num_threads(2)
    P.CROPD = Path(stage) / "crop"
    P.MASKS = Path(stage) / "masks"
    P.CTD = Path(stage) / "raw" / "dataset"        # HF local_dir layout
    P.HDD_LOCK = Path(stage) / "local.lock"        # local NVMe copy: the shared CT-rate HDD lock does not apply
    G.update(stage=stage, out=out, qc=set(qc))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ids", required=True)
    ap.add_argument("--qc-ids", default=""); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--loop-hours", type=float, default=8.0); ap.add_argument("--log", default="run5_crop")
    a = ap.parse_args()
    assert a.workers <= 6
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    assert not any(i.startswith(("test", "valid")) for i in ids)
    qc = [l.strip() for l in open(a.qc_ids) if l.strip()] if a.qc_ids else []
    import multiprocessing as mp
    logp = f"{a.out}/logs/{a.log}.csv"
    os.makedirs(f"{a.out}/logs", exist_ok=True)
    pool = mp.get_context("fork").Pool(a.workers, initializer=init, initargs=(a.stage, a.out, qc), maxtasksperchild=8)
    t_start, fails = time.time(), set()
    while True:
        ready = [i for i in ids if i not in fails and os.path.exists(f"{a.stage}/masks/{i}.nii.gz") and os.path.exists(f"{a.stage}/seg5/{i}.b2")
                 and (i not in qc or os.path.exists(f"{a.stage}/seg_thin/{i}.b2"))
                 and os.path.exists(f"{a.stage}/READY_{i}")]
        for r in pool.imap_unordered(one, ready):
            if r["status"] == "skip":
                for q in (f"{a.stage}/crop/{r['volume']}.nii.gz", f"{a.stage}/masks/{r['volume']}.nii.gz", f"{a.stage}/seg5/{r['volume']}.b2",
                          f"{a.stage}/seg_thin/{r['volume']}.b2", f"{a.stage}/READY_{r['volume']}"):
                    if os.path.exists(q):
                        os.remove(q)
                continue
            try:
                os.remove(f"{a.stage}/READY_{r['volume']}")
            except OSError:
                pass
            print(json.dumps(r, default=str)[:400], flush=True)
            if r["status"] != "ok":
                fails.add(r["volume"])
            pd.DataFrame([{k: v for k, v in r.items() if k != "tb"}]).to_csv(logp, mode="a", header=not os.path.exists(logp), index=False)
        if os.path.exists(f"{a.stage}/FEED_DONE") and not ready:
            break
        if time.time() - t_start > a.loop_hours * 3600:
            break
        if not ready:
            time.sleep(15)
    pool.close(); pool.join()
    print("finished; fails", len(fails), flush=True)
