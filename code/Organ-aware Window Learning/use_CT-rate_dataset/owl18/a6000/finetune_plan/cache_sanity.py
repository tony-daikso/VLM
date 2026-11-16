"""Sanity check of the cache layout on real data (20 train scans already copied; no CTDATA access, no labels):
run the full TS Dataset297 network on the cached 3 mm body crop A (int16 HU, (z,y,x) canonical RAS order) and compare
its argmax with the cached TS mask M3 (Dice per structure group). High Dice = orientation / spacing / HU are right.
usage: python cache_sanity.py SAMPLES_DIR"""
import sys, os, glob, json, time, numpy as np, torch, torch.nn.functional as F, blosc2
sys.path.insert(0, os.path.expanduser("~/Desktop/Tony/VLM/OWL/mw_exp/src"))
from encoder import NnUNetEncoder
torch.cuda.set_per_process_memory_fraction(10 / 47.5, 0)
TS = os.path.expanduser("~/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres")
enc = NnUNetEncoder(TS); net = enc.network.eval(); nm = enc.norm
G = {"lung": [10, 11, 12, 13, 14], "heart": [51], "aorta": [52], "vertebrae": list(range(26, 51)), "ribs": list(range(92, 116)), "liver": [5]}
out = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*_A.b2")):
    cid = os.path.basename(f)[:-5]
    a = blosc2.unpack_array2(open(f, "rb").read()).astype(np.float32)
    m = blosc2.unpack_array2(open(f.replace("_A.b2", "_M3.b2"), "rb").read())
    x = (np.clip(a, nm["percentile_00_5"], nm["percentile_99_5"]) - nm["mean"]) / nm["std"]
    sh = x.shape; ps = [max(int(np.ceil(s / 16) * 16), p) for s, p in zip(sh, enc.patch_size)]
    xt = torch.zeros(1, 1, *ps); xt[0, 0, :sh[0], :sh[1], :sh[2]] = torch.from_numpy(x)
    t = time.time()
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            lg = net(xt.cuda())
    except torch.OutOfMemoryError:  # full decoder on the larger crops exceeds the 10 GiB cap: skip (encoder-only use is unaffected)
        torch.cuda.empty_cache(); print(json.dumps({"id": cid, "shape": list(sh), "skipped": "oom_decoder"}), flush=True); continue
    lg = lg[0] if isinstance(lg, (list, tuple)) else lg
    p = lg[0].argmax(0)[:sh[0], :sh[1], :sh[2]].cpu().numpy()
    r = {"id": cid, "shape": list(sh), "s": round(time.time() - t, 2)}
    for g, ls in G.items():
        A_, B_ = np.isin(p, ls), np.isin(m, ls)
        r[g] = round(2 * (A_ & B_).sum() / max(1, A_.sum() + B_.sum()), 3) if B_.sum() else None
    print(json.dumps(r), flush=True); out.append(r)
for g in G:
    v = [r[g] for r in out if r[g] is not None]
    print(g, "mean Dice %.3f min %.3f n %d" % (np.mean(v), np.min(v), len(v)))
