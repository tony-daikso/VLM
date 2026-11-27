#!/usr/bin/env python3
"""G 組 偵測頭 2：TotalSegmentator 其他肺相關任務跑在 vol5 上（GPU，CT-rate 3080），純 5 mm。

任務（凍結的外部模型，權重放在 G_dethead/ts_home）：
  pleural_pericard_effusion（Dataset315）：肋膜積液、心包膜積液 → 排除相似病灶用的體積特徵
  lung_nodules（Dataset913）：肺結節 → 個數／體積
  （lung_vessels＝TS 2.18 的 task 117＝原版 Dataset117；它的 5 mm 微調版 d117_5mm_full 已是本組的血管頭，見報告，可選擇性跑對照）
5 mm 規則：輸入影像＝all5mm vol5（g_common.load_vol5_mask：z＝5 mm assert、與 5 mm mask 同網格 assert）；
裁切 ROI＝all5mm 5 mm TS mask 的肺葉 10–14（直接把這份 mask 當 crop 傳給 nnUNet_predict_image，不讓 TS 自己再跑粗分割），
crop_addon 20 體素（＝TS 在沒有 crop_model 時的預設）。輸出 mask 在 vol5 網格（assert 形狀與 affine），存 work/ts_out/<task>/。
usage: python g_ts_run.py --ids-file f --tasks pleural_pericard_effusion,lung_nodules --out feats.jsonl"""
import os
import sys
import argparse, json, time
G_ = "/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/G_dethead"
os.environ["TOTALSEG_HOME_DIR"] = G_ + "/ts_home"
for _k in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):      # = totalsegmentator.config.setup_nnunet(), before nnunetv2 import
    os.environ[_k] = G_ + "/ts_home/nnunet/results"
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_common as GC  # noqa: E402

CFG = {
    "pleural_pericard_effusion": dict(task_id=315, trainer="nnUNetTrainer", resample=None, folds=None),
    "lung_nodules": dict(task_id=913, trainer="nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring", resample=[1.5, 1.5, 1.5], folds=[0]),
    "lung_vessels": dict(task_id=117, trainer="nnUNetTrainerSkeletonRecall", resample=[0.703125, 0.703125, 1.0], folds=[0]),
}


def feats_from(task, seg, zooms, lung):
    from scipy import ndimage as ndi
    vml = float(np.prod(zooms)) / 1000.0
    f = {}
    if task == "pleural_pericard_effusion":
        # TS class map (2.18): 1 lung_pleural, 2 pleural_effusion, 3 pericardial_effusion
        f["ts_pleff_ml"] = float((seg == 2).sum() * vml); f["ts_periff_ml"] = float((seg == 3).sum() * vml)
        f["ts_lungpl_ml"] = float((seg == 1).sum() * vml)
    elif task == "lung_nodules":
        # TS class map (2.18): 1 lung, 2 lung_nodules
        lab, n = ndi.label(seg == 2)
        s = np.bincount(lab.ravel())[1:] * vml if n else np.zeros(0)
        f["ts_nod_n"] = int(n); f["ts_nod_ml"] = float(s.sum()); f["ts_nod_max_ml"] = float(s.max()) if n else 0.0
        f["ts_nod_n_gt01"] = int((s > 0.1).sum())
    elif task == "lung_vessels":
        # task 117 class map: 1 lung_airways (lumen), 2 airway wall, 3 arteries, 4 veins (as Dataset117)
        n = max(lung.sum(), 1)
        for c, nm in ((1, "lum"), (2, "wall"), (3, "art"), (4, "vein")):
            f[f"ts117_{nm}_frac"] = float(((seg == c) & lung).sum() / n)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True); ap.add_argument("--tasks", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--save-masks", type=int, default=1)
    a = ap.parse_args()
    GC.install_guard()
    try:
        os.nice(10)
    except Exception:
        pass
    import nibabel as nib
    import torch
    from totalsegmentator.nnunet import nnUNet_predict_image
    import pandas as pd
    sp = pd.read_csv(GC.O + "/split.csv", index_col="volume")
    okids = set(sp.index[sp.split.isin(["train", "dev"])])
    ids = [l.strip() for l in open(a.ids_file) if l.strip()]
    assert all(i in okids for i in ids), "refused non train/dev id"
    tasks = a.tasks.split(",")
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            d = json.loads(l)
            if "error" not in d:
                done.add(d["volume"])
    todo = [i for i in ids if i not in done][: (a.limit or None)]
    print(time.strftime("%F %T"), len(todo), "todo", tasks, torch.cuda.get_device_name(), flush=True)
    t00 = time.time()
    with open(a.out, "a") as fh:
        for n, cid in enumerate(todo, 1):
            rec = {"volume": cid}
            try:
                t0 = time.time()
                H, M, zooms, aff, lin = GC.load_vol5_mask(cid)
                img = nib.Nifti1Image(H, aff); img.set_qform(aff, 1); img.set_sform(aff, 1)
                lung = (M >= 10) & (M <= 14)
                crop = nib.Nifti1Image(lung.astype(np.uint8), aff)
                rec["lineage"] = lin; rec["t_load"] = round(time.time() - t0, 2)
                for t in tasks:
                    c = CFG[t]
                    t1 = time.time()
                    seg_img, _, _ = nnUNet_predict_image(img, None, c["task_id"], model="3d_fullres", folds=c["folds"], trainer=c["trainer"],
                                                         tta=False, multilabel_image=True, resample=c["resample"], crop=crop, crop_path=None,
                                                         task_name=t, nora_tag="None", preview=False, nr_threads_resampling=2,
                                                         nr_threads_saving=1, crop_addon=[20, 20, 20], output_type="nifti",
                                                         statistics=False, quiet=True, verbose=False, test=0, skip_saving=True,
                                                         device=torch.device("cuda"))
                    seg = np.asarray(seg_img.dataobj).astype(np.uint8)
                    assert seg.shape == H.shape and np.abs(np.asarray(seg_img.affine) - aff).max() < 1e-3, (cid, t, "output grid")
                    rec[f"t_{t}"] = round(time.time() - t1, 2)
                    rec.update(feats_from(t, seg, zooms, lung))
                    if a.save_masks:
                        od = f"{G_}/work/ts_out/{t}"; os.makedirs(od, exist_ok=True)
                        nib.save(nib.Nifti1Image(seg, aff), f"{od}/{cid}.nii.gz")
                rec["sec"] = round(time.time() - t0, 2)
            except Exception as e:  # noqa: BLE001
                rec = {"volume": cid, "error": repr(e)[:400]}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            if n % 10 == 0 or n <= 3:
                el = time.time() - t00
                print(time.strftime("%F %T"), n, f"{el / n:.1f} s/case", f"ETA {(len(todo) - n) * el / n / 3600:.1f} h", flush=True)
            if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(a.out)), "STOP_TS")):
                break
    print(time.strftime("%F %T"), "finished", flush=True)


if __name__ == "__main__":
    main()
