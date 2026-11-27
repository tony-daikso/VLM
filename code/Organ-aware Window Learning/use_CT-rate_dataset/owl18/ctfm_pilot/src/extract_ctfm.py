"""CT-FM (project-lighter/ct_fm_feature_extractor, SegResEncoder, IDC 148k CT, no CT-RATE) features for CT-RATE.

Runs on A6000. CT + TS mask bytes are streamed from the CT-rate host over ssh (ONE reader at a time: global lock,
the CTDATA exFAT HDD is shared with other jobs). CPU workers: sitk read -> DICOMOrient LPS (= MONAI "SPL" array
order z,y,x) -> linear resample to the CT-FM pretraining spacing (x,y,z) = (1,1,3) mm -> HU clip [-1024,2048] -> [0,1]
-> CropForeground (>0) ; TS-fast mask nearest-resampled onto the same grid (physical space).
GPU (main): SegResEncoder forward (fp16, eval BN; gaussian sliding window 96x256x256 overlap .125, stitched per stage), stage maps s3 (128ch, /4), s4 (256, /8),
s5 (512, /16). Pooled per case (fp16 npz, NOT normalised):
  g_mean_s3/s4/s5, g_max_s5             global mean / max over the (unpadded) volume
  u_mean_s4 [U,256], u_mean_s5 [U,512]  mask-fraction-weighted mean per unit (UNITS below), u_w_s5 [U] weights
  lung_max_s4 / lung_max_s5 / lung_std_s5   over cells with lung fraction >= 0.5 (fallback: weighted mean / 0)
Only split.csv (volume, split) is read; ids outside train/dev refused unless --allow-test-locked. Resumable.
usage: python extract_ctfm.py --ids a.txt,b.txt --out feats --workers 4 [--allow-test-locked] [--tag x]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path.home() / "Desktop/Tony/VLM/ctrate_owl18"
WEIGHTS = Path.home() / "Desktop/Tony/models/ct_fm_feature_extractor"
HOST = "daikso@192.168.0.189"
CT = "/media/daikso/CTDATA/CT-RATE/dataset"
MASKS = "/media/daikso/Tony/A6000/ctrate_radar/masks"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ControlMaster=auto", "-o", "ControlPath=/tmp/ctfm-cm-%r@%h:%p",
       "-o", "ControlPersist=600", HOST]
SPACING = (1.0, 1.0, 3.0)          # sitk (x, y, z)
MAXZ, MAXXY = 224, 512             # safety caps (672 mm, 512 mm), centre crop
UNITS = {"lung": [10, 11, 12, 13, 14], "lung_R": [12, 13, 14], "lung_L": [10, 11],
         "lobe_LU": [10], "lobe_LL": [11], "lobe_RU": [12], "lobe_RM": [13], "lobe_RL": [14],
         "heart": [51], "aorta": [52], "trachea": [16], "esophagus": [15], "pulm_vein": [53]}
_G = {}


def ct_path(vol):
    sp, n, s, _ = vol.split("_")
    return f"{CT}/{'train_fixed' if sp == 'train' else 'valid_fixed'}/{sp}_{n}/{sp}_{n}_{s}/{vol}.nii.gz"


def fetch(remote, local):
    with open(local, "wb") as fh:
        r = subprocess.run(SSH + ["cat", remote], stdout=fh, stderr=subprocess.PIPE, timeout=600)
    if r.returncode != 0:
        raise IOError(f"ssh cat {remote}: rc={r.returncode} {r.stderr[:200]!r}")


def _init(lock, tmp):
    import SimpleITK as sitk
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(3)
    _G.update(lock=lock, tmp=Path(tmp))


def _prep(cid):
    import SimpleITK as sitk
    tm = {}
    d = _G["tmp"] / f"{cid}_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    fc, fm = d / "ct.nii.gz", d / "mask.nii.gz"
    try:
        t = time.time()
        with _G["lock"]:
            tm["wait"] = time.time() - t
            t = time.time()
            fetch(ct_path(cid), fc)
            tm["read"] = time.time() - t
        fetch(f"{MASKS}/{cid}.nii.gz", fm)       # masks live on the other disk (sda), outside the lock
        t = time.time()
        img = sitk.DICOMOrient(sitk.ReadImage(str(fc)), "LPS")
        osp, osz = img.GetSpacing(), img.GetSize()
        if min(osp) <= 0 or max(np.array(osz) * np.array(osp)) > 3000:
            raise ValueError(f"bad geometry size={osz} spacing={osp}")
        nsz = [max(1, int(round(osz[i] * osp[i] / SPACING[i]))) for i in range(3)]
        r = sitk.ResampleImageFilter()
        r.SetOutputSpacing(SPACING); r.SetSize(nsz); r.SetOutputDirection(img.GetDirection())
        r.SetOutputOrigin(img.GetOrigin()); r.SetTransform(sitk.Transform()); r.SetDefaultPixelValue(-1024)
        r.SetInterpolator(sitk.sitkLinear)
        res = r.Execute(img)
        m = sitk.Cast(sitk.ReadImage(str(fm)), sitk.sitkUInt8)
        mr = sitk.Resample(m, res, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        a = sitk.GetArrayFromImage(res).astype(np.float32)          # z, y, x  (S, P, L)
        mk = sitk.GetArrayFromImage(mr)
        a = np.clip((a + 1024.0) / 3072.0, 0.0, 1.0)
        fg = np.where(a > 0)
        if len(fg[0]) == 0:
            raise ValueError("empty foreground")
        sl = tuple(slice(int(x.min()), int(x.max()) + 1) for x in fg)
        a, mk = a[sl], mk[sl]
        caps = (MAXZ, MAXXY, MAXXY)
        sl2 = tuple(slice((n - c) // 2, (n - c) // 2 + c) if n > c else slice(0, n) for n, c in zip(a.shape, caps))
        a, mk = a[sl2], mk[sl2]
        tm["cpu"] = time.time() - t
        info = dict(orig_size=list(osz), orig_spacing=[float(s) for s in osp], shape=list(a.shape))
        return cid, None, a.astype(np.float16), mk, info, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:400], None, None, None, tm
    finally:
        for f in (fc, fm):
            f.unlink(missing_ok=True)
        try:
            d.rmdir()
        except OSError:
            pass


ROI, OVERLAP = (96, 256, 256), 0.125   # whole-volume conv needs >48 GB (cuDNN) -> gaussian sliding window, stitched per stage


def _Stages(m):
    import torch

    class S(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return tuple(self.m(x)[2:5])
    return S(m)


def load_model(dev):
    import torch
    from monai.networks.nets.segresnet_ds import SegResEncoder
    from safetensors.torch import load_file
    m = SegResEncoder(**json.load(open(WEIGHTS / "config.json")))
    res = m.load_state_dict(load_file(str(WEIGHTS / "model.safetensors")), strict=True)
    return _Stages(m).eval().to(dev).half()



def embed(model, a, mk, dev):
    import torch
    import torch.nn.functional as F
    Z, Y, X = a.shape
    pz, py, px = [max(r - n, (-n) % 16) for n, r in zip(a.shape, ROI)]   # >= ROI and multiple of 16 (ROI is)
    x = torch.from_numpy(a).to(dev).float()
    valid = torch.ones_like(x)
    x = F.pad(x, (0, px, 0, py, 0, pz))[None, None]
    valid = F.pad(valid, (0, px, 0, py, 0, pz))[None, None]
    mkt = F.pad(torch.from_numpy(mk.astype(np.int64)).to(dev), (0, px, 0, py, 0, pz))
    from monai.inferers import sliding_window_inference
    with torch.inference_mode():
        outs = sliding_window_inference(x.half(), ROI, 1, model, overlap=OVERLAP, mode="gaussian")
    o3, o4, o5 = [o.float()[0] for o in outs]
    out = {}
    v = {s: F.avg_pool3d(valid, s, s)[0, 0] for s in (4, 8, 16)}
    for name, o, s in (("s3", o3, 4), ("s4", o4, 8), ("s5", o5, 16)):
        w = v[s]
        assert o.shape[1:] == w.shape, (o.shape, w.shape)
        out[f"g_mean_{name}"] = ((o * w).sum((1, 2, 3)) / w.sum()).cpu().numpy()
    out["g_max_s5"] = o5.masked_fill(v[16][None] <= 0, -1e4).amax((1, 2, 3)).cpu().numpy()
    U = len(UNITS)
    um4, um5, uw5, uw4 = np.zeros((U, 256), np.float32), np.zeros((U, 512), np.float32), np.zeros(U, np.float32), np.zeros(U, np.float32)
    for ui, labs in enumerate(UNITS.values()):
        b = torch.zeros_like(mkt, dtype=torch.float32)
        for L in labs:
            b += (mkt == L).float()
        b = b[None, None]
        for o, s, um, uw in ((o4, 8, um4, uw4), (o5, 16, um5, uw5)):
            w = F.avg_pool3d(b, s, s)[0, 0]
            sw = float(w.sum())
            uw[ui] = sw
            if sw > 0:
                um[ui] = ((o * w).sum((1, 2, 3)) / sw).cpu().numpy()
        if ui == 0:   # lung: max / std over cells mostly inside the lung
            for o, s, key in ((o4, 8, "s4"), (o5, 16, "s5")):
                w = F.avg_pool3d(b, s, s)[0, 0]
                sel = w >= 0.5
                if int(sel.sum()) >= 2:
                    f = o[:, sel]
                    out[f"lung_max_{key}"] = f.amax(1).cpu().numpy()
                    if key == "s5":
                        out["lung_std_s5"] = f.std(1).cpu().numpy()
                else:
                    out[f"lung_max_{key}"] = (um4[0] if key == "s4" else um5[0]).copy()
                    if key == "s5":
                        out["lung_std_s5"] = np.zeros(512, np.float32)
    out.update(u_mean_s4=um4, u_mean_s5=um5, u_w_s5=uw5, u_w_s4=uw4)
    return {k: (v_.astype(np.float16) if v_.dtype == np.float32 and k not in ("u_w_s5", "u_w_s4") else v_) for k, v_ in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow-test-locked", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    import torch
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    logd = ROOT / "ctfm" / "logs"; logd.mkdir(parents=True, exist_ok=True)
    sp = pd.read_csv(ROOT / "data" / "split.csv", usecols=["volume", "split"])
    split_of = dict(zip(sp.volume, sp.split))
    ids = []
    for f in a.ids.split(","):
        ids += [l.strip() for l in open(f) if l.strip()]
    ok_sp = ("train", "dev", "test_locked") if a.allow_test_locked else ("train", "dev")
    bad = [i for i in ids if split_of.get(i) not in ok_sp]
    assert not bad, f"{len(bad)} ids not in {ok_sp}: {bad[:3]}"
    todo = [i for i in ids if not (out / f"{i}.npz").exists()]
    if a.limit:
        todo = todo[:a.limit]
    sfx = f"_{a.tag}" if a.tag else ""
    donef = logd / f"DONE{sfx}.json"; donef.unlink(missing_ok=True)
    say = lambda m: print(f"[{dt.datetime.now():%m-%d %H:%M:%S}] {m}", flush=True)
    say(f"ids {len(ids)}, todo {len(todo)}, workers {a.workers}, out {out}")
    dev = "cuda"
    torch.backends.cudnn.benchmark = False
    model = load_model(dev)
    tmp = ROOT / "ctfm" / "tmp"; tmp.mkdir(exist_ok=True)
    ctx = mp.get_context("spawn")
    lock = ctx.Lock()
    pool = ctx.Pool(a.workers, initializer=_init, initargs=(lock, str(tmp)))
    t0, n_ok, n_fail, recent = time.time(), 0, 0, []
    failf = logd / f"failed{sfx}.jsonl"
    with open(logd / f"extract_log{sfx}.csv", "a") as lf:
        for cid, err, arr, mk, info, tm in pool.imap_unordered(_prep, todo):
            stage = "prep"
            if err is None:
                stage = "gpu"
                try:
                    t = time.time()
                    torch.cuda.reset_peak_memory_stats()
                    feats = embed(model, arr, mk, dev)
                    if not all(np.all(np.isfinite(v)) for v in feats.values()):
                        raise ValueError("non-finite features")
                    np.savez(out / f"{cid}.tmp.npz", **feats, shape=np.array(info["shape"]),
                             orig_spacing=np.array(info["orig_spacing"]), orig_size=np.array(info["orig_size"]))
                    os.replace(out / f"{cid}.tmp.npz", out / f"{cid}.npz")
                    lf.write(f"{cid},{tm.get('wait', 0):.2f},{tm.get('read', 0):.2f},{tm.get('cpu', 0):.2f},{time.time() - t:.2f},"
                             f"{torch.cuda.max_memory_allocated() / 2**30:.1f},{'x'.join(map(str, info['shape']))}\n"); lf.flush()
                    n_ok += 1
                except Exception as e:  # noqa: BLE001
                    err = repr(e)[:400]
                    torch.cuda.empty_cache()
            if err is not None:
                n_fail += 1
                with open(failf, "a") as ff:
                    ff.write(json.dumps({"id": cid, "stage": stage, "err": err}) + "\n")
                say(f"FAILED {cid} [{stage}] {err}")
            recent = (recent + [time.time()])[-200:]
            k = n_ok + n_fail
            if k % 50 == 0 or k == len(todo):
                rate = (recent[-1] - recent[0]) / max(len(recent) - 1, 1)
                eta = dt.datetime.now() + dt.timedelta(seconds=rate * (len(todo) - k))
                say(f"{k}/{len(todo)} ok {n_ok} fail {n_fail}; {rate:.2f} s/case; ETA {eta:%m-%d %H:%M}")
    pool.close(); pool.join()
    summ = dict(n_ids=len(ids), ok=n_ok, failed=n_fail, sec=round(time.time() - t0), n_files=sum((out / f"{i}.npz").exists() for i in ids))
    say(f"finished {summ}")
    if summ["n_files"] == len(ids):
        donef.write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
