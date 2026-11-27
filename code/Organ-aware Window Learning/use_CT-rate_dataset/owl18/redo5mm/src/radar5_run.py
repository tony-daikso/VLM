"""5 mm REDO of the RADAR embeddings (= CT-rate/scripts/run_ctrate.py extraction step, unchanged model / mask mapping / orientation /
saved keys), input = redo5mm/native5 simulated 5 mm cache instead of the downloaded native CT; the existing TS mask (on the same
5 mm grid, slab-centre native slice) is used, TotalSegmentator is NOT rerun.
  native5 img (z,y,x canonical RAS, 5 x 1 x 1 mm) -> nibabel image with the stored affine -> to_radar_orientation (LAS) ->
  lut(TS total -> RADAR 36 groups) -> radar_on_merlin.Extractor(ckpt radar_plus_merlin_image_only.pth, amp).run(image, spacing, mask)
  (RADAR REF_SPACING = 1 x 1 x 5 mm, so its own resample is ~identity) -> <out>/embeddings/<id>.npz (+ sim5mm record).
A CPU thread pool prefetches/decodes cases so the GPU is not idle.  Resumable.  --shard i/n for several GPUs.
usage: RADAR_ON_MERLIN=... NATIVE5=... python radar5_run.py --out <dir> --ids-file ids.txt [--shard 0/1] [--device cuda:0] [--limit N]"""
import argparse, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, nibabel as nib, torch  # noqa: E402

RADAR_ON_MERLIN = os.environ.get("RADAR_ON_MERLIN", "/media/daikso/Tony/A6000/RADAR_ON_MERLIN")
sys.path.insert(0, RADAR_ON_MERLIN)
from radar_on_merlin.extractor import Extractor, SkipCase  # noqa: E402
from radar_on_merlin.organs import build_lut  # noqa: E402

N5 = os.environ.get("NATIVE5", "/media/daikso/Tony/CT-rate/owl18/redo5mm/native5")
RADAR_AXCODES = ("L", "A", "S")


def to_radar_orientation(nii, mask=None):   # copied from CT-rate/scripts/run_ctrate.py
    src = nib.io_orientation(nii.affine)
    ornt = nib.orientations.ornt_transform(src, nib.orientations.axcodes2ornt(RADAR_AXCODES))
    las = nii.as_reoriented(ornt)
    image = np.ascontiguousarray(las.dataobj, dtype=np.float32)
    spacing = tuple(float(s) for s in las.header.get_zooms()[:3])
    if mask is not None:
        mask = np.ascontiguousarray(nib.orientations.apply_orientation(mask, ornt))
    return image, spacing, mask, "".join(nib.orientations.ornt2axcodes(src))


def load(cid):
    import blosc2
    meta = json.load(open(f"{N5}/meta/{cid}.json"))
    assert meta["spacing_zyx"][0] == 5.0
    I = blosc2.unpack_array2(open(f"{N5}/img/{cid}.b2", "rb").read())
    M = blosc2.unpack_array2(open(f"{N5}/msk/{cid}.b2", "rb").read())
    aff = np.array(meta["affine_xyz_ras"], dtype=float)
    nii = nib.Nifti1Image(np.ascontiguousarray(I.transpose(2, 1, 0)).astype(np.float32), aff)
    image, spacing, ts, src = to_radar_orientation(nii, np.ascontiguousarray(M.transpose(2, 1, 0)))
    return cid, image, spacing, ts, src, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--ids-file", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", default=os.path.join(RADAR_ON_MERLIN, "ckpt", "radar_plus_merlin_image_only.pth"))
    ap.add_argument("--class-map", default=os.environ.get("TS_CLASS_MAP", "/media/daikso/Tony/A6000/ctrate_radar/masks/class_map.json"))
    ap.add_argument("--prefetch", type=int, default=4)
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    ids = [l.strip() for l in open(a.ids_file) if l.strip()][i::n]
    emb = os.path.join(a.out, "embeddings"); os.makedirs(emb, exist_ok=True); os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    todo = [c for c in ids if not os.path.exists(os.path.join(emb, f"{c}.npz")) and os.path.exists(f"{N5}/meta/{c}.json")]
    if a.limit:
        todo = todo[:a.limit]
    cm = json.load(open(a.class_map))
    lut = build_lut({int(k): v for k, v in cm["class_map"].items()})
    ext = Extractor(a.ckpt, device=a.device, mask_source="totalseg", amp=True)
    case_meta = {"mask_source": "totalseg", "amp": ext.amp, "ts_version": cm.get("totalsegmentator_version", ""), "ts_fast": cm.get("fast", True),
                 "ckpt": os.path.basename(a.ckpt), "hu_window": np.array(ext.hu_window), "radar_axcodes": "LAS",
                 "sim5mm": "native5: det5mm thick_slab T=5 slabs, 1 mm in-plane; TS mask at slab-centre native slice"}
    log = open(os.path.join(a.out, "logs", f"radar5_shard{i}of{n}.log"), "a")
    say = lambda m: (print(time.strftime("%F %T"), m, flush=True), log.write(time.strftime("%F %T ") + m + "\n"), log.flush())
    say(f"{len(ids)} ids in shard, {len(todo)} to do, device {ext.device}")
    t0 = time.time(); k = 0
    with ThreadPoolExecutor(a.prefetch) as pool:
        futs = [pool.submit(load, c) for c in todo[:a.prefetch * 2]]
        nxt = len(futs)
        while futs:
            f = futs.pop(0)
            if nxt < len(todo):
                futs.append(pool.submit(load, todo[nxt])); nxt += 1
            t = time.time()
            try:
                cid, image, spacing, ts, src, meta = f.result()
                mask = lut[np.clip(ts, 0, len(lut) - 1)]
                out = ext.run(image, spacing, mask)
                out["spacing"] = np.array(spacing, dtype=np.float32); out["source_axcodes"] = np.array(src)
                for kk, v in case_meta.items():
                    out[kk] = np.array(v)
                tmp = os.path.join(emb, f".{cid}.tmp.npz"); np.savez_compressed(tmp, **out); os.replace(tmp, os.path.join(emb, f"{cid}.npz"))
                k += 1
                say(f"[{k}/{len(todo)}] {cid} {int(out['organ_present'].sum())} organs, {int(out['n_forward'])} forwards, {time.time() - t:.1f}s "
                    f"(avg {(time.time() - t0) / k:.2f} s/case)")
            except SkipCase as e:
                say(f"SKIPPED {e}")
            except Exception:
                say("FAILED " + traceback.format_exc()[-400:])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    say(f"finished {k} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
