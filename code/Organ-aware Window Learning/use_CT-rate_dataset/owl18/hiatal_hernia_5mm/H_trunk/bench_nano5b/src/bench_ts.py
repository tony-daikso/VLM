# H_trunk nano5b benchmark: TotalSegmentator trunk_cavities (task 343) on 5 mm CT-RATE NIfTI (vol5 only)
# mode cli  : one TotalSegmentator CLI call per case (new python process + model load every case)
# mode api  : python_api.totalsegmentator() looped in one process (no re-import; TS still re-inits the nnU-Net predictor
#             and its worker pools on every call)
# mode pred : TS pipeline re-implemented with the model loaded ONCE: TS as_closest_canonical + change_spacing(1.5 mm, order 1)
#             -> nnUNetPredictor.predict_single_npy_array (same settings as TS: step 0.5, gaussian, no TTA, fold 0)
#             -> TS change_spacing back to the input grid (order 0 = TS default) + undo_canonical
# usage: python bench_ts.py --mode cli|api|pred --ids ids.txt --tag TAG [--shard k/n] [--nr 6 --ns 4]
import argparse, csv, os, re, resource, subprocess, sys, time
from pathlib import Path

B = Path("/work/u3254574/Tony/hiatal_hernia_5mm/H_trunk/bench")


def cpu():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


class Pred:
    def __init__(self, nr):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        torch.set_num_threads(1)
        self.nr = nr
        mf = Path(os.environ["TOTALSEG_HOME_DIR"]) / "nnunet/results/Dataset343_mediastinum_1786subj/nnUNetTrainer__nnUNetPlans__3d_fullres"
        self.p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device("cuda"), verbose=False, verbose_preprocessing=False, allow_tqdm=False)
        self.p.initialize_from_trained_model_folder(str(mf), use_folds=[0], checkpoint_name="checkpoint_final.pth")
        self.rw = self.p.plans_manager.image_reader_writer_class()
        self.tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"htrunk_{os.getpid()}"
        self.tmp.mkdir(parents=True, exist_ok=True)

    def __call__(self, fi, fo):
        import nibabel as nib, numpy as np
        from totalsegmentator.alignment import as_closest_canonical, undo_canonical
        from totalsegmentator.resampling import change_spacing
        tt = {}
        t = time.time()
        img_orig = nib.load(fi)
        img = as_closest_canonical(nib.Nifti1Image(img_orig.get_fdata(), img_orig.affine))   # as TS: float64 copy
        rsp = change_spacing(img, [1.5, 1.5, 1.5], order=1, dtype=np.int32, nr_cpus=self.nr)
        f = self.tmp / "s01_0000.nii.gz"
        nib.save(rsp, f)
        data, props = self.rw.read_images([str(f)])
        tt["rin"] = time.time() - t
        t = time.time()
        seg = self.p.predict_single_npy_array(data, props, None, None, False)
        tt["pred"] = time.time() - t
        t = time.time()
        fs = self.tmp / "s01.nii.gz"
        self.rw.write_seg(seg.astype(np.uint8), str(fs), props)
        sp = nib.load(fs)
        sp = nib.Nifti1Image(np.asanyarray(sp.dataobj).astype(np.uint8), sp.affine)
        out = change_spacing(sp, [1.5, 1.5, 1.5], img.shape, order=0, dtype=np.uint8, nr_cpus=self.nr,
                             force_affine=img.affine)   # as TS default (higher_order_resampling_LEGACY=False): nearest
        out = undo_canonical(out, img_orig)
        nib.save(nib.Nifti1Image(np.asanyarray(out.dataobj).astype(np.uint8), img_orig.affine), fo)
        tt["rout"] = time.time() - t
        return tt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["cli", "api", "pred"])
    ap.add_argument("--ids", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--nr", type=int, default=6)
    ap.add_argument("--ns", type=int, default=4)
    a = ap.parse_args()
    k, n = map(int, a.shard.split("/"))
    ids = [l.strip() for l in open(a.ids) if l.strip()][k::n]
    out = B / f"out_{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    logf = B / f"times_{a.tag}_s{k}.csv"
    TS = str(Path(sys.executable).parent / "TotalSegmentator")
    t = time.time()
    if a.mode == "api":
        from totalsegmentator.python_api import totalsegmentator
    if a.mode == "pred":
        pred = Pred(a.nr)
    print(f"setup {a.mode} {time.time() - t:.1f}s", flush=True)

    with open(logf, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "mode", "start", "end", "wall_s", "cpu_s", "cores_used", "resamp_in_s", "predict_s", "resamp_out_s"])
        for cid in ids:
            fi, fo = B / "nii" / f"{cid}.nii.gz", out / f"{cid}.nii.gz"
            t0, c0 = time.time(), cpu()
            rs, pr = [], []
            if a.mode == "cli":
                r = subprocess.run([TS, "-i", str(fi), "-o", str(fo), "--task", "trunk_cavities", "--ml",
                                    "-nr", str(a.nr), "-ns", str(a.ns)], capture_output=True, text=True)
                txt = r.stdout + r.stderr
                if r.returncode != 0:
                    print(cid, "FAILED", txt[-2000:], flush=True)
            elif a.mode == "api":
                import io, contextlib
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    totalsegmentator(str(fi), str(fo), ml=True, task="trunk_cavities", nr_thr_resamp=a.nr, nr_thr_saving=a.ns)
                txt = buf.getvalue()
            else:
                tt = pred(fi, fo)
                txt = f"Resampled in {tt['rin']:.2f}s Predicted in {tt['pred']:.2f}s Resampled in {tt['rout']:.2f}s"
            # TS prints "Resampled in X.XXs" (input), "Predicted in X.XXs", "Resampled in X.XXs" (back to input grid)
            rs = re.findall(r"Resampled in ([\d.]+)s", txt)
            pr = re.findall(r"Predicted in ([\d.]+)s", txt)
            t1, c1 = time.time(), cpu()
            row = [cid, a.mode, f"{t0:.1f}", f"{t1:.1f}", f"{t1 - t0:.2f}", f"{c1 - c0:.1f}", f"{(c1 - c0) / (t1 - t0):.2f}",
                   rs[0] if rs else "", pr[0] if pr else "", rs[1] if len(rs) > 1 else ""]
            w.writerow(row)
            fh.flush()
            print(*row, flush=True)
    print("DONE", a.tag, k, flush=True)


if __name__ == "__main__":   # required: nnU-Net / TS start worker processes (spawn) inside python_api
    main()
