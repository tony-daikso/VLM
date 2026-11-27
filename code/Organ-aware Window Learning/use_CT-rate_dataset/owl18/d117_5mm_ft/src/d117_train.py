"""d117_5mm_ft step 3: fine-tune Dataset117 (TS lung_vessels, nnUNetTrainerSkeletonRecall) on Dataset952_CTRATE5mmAirway
(simulated 5.0 mm input: s5 phase 0 / p5 random phase, NO other thickness -> thin-slice Dataset117 teacher label with ignore = 5).

Trainer nnUNetTrainer_D117FT = TotalSegmentator's nnUNetTrainerSkeletonRecall (CE + Dice + Skeleton-Recall, its DA incl.
mirroring, deep supervision) with
  - __init__ adapted to nnunetv2 2.8.1 (TS 2.18 passes unpack_dataset positionally)
  - SkeletonTransform: skeleton computed on labelled foreground only (ignore voxels excluded; TS uses seg > 0)
  - initial_lr D1_LR (default 1e-3; Dataset117 was trained with 1e-2), poly decay
  - epochs from the GPU budget (det5mm s5_train logic, copied): after epoch 3 the mean of epochs 2-3 sets
    num_epochs = clip(fit before D1_DEADLINE, D1_MIN_EPOCHS, D1_MAX_EPOCHS); early stop if the deadline approaches
  - checkpoint_latest every 2 epochs (resumable), checkpoint_best by EMA pseudo dice on the monitor set
  - logs/train_progress.csv every epoch
Split: train = lists/ids_train.txt x {s5, p5}, val = lists/ids_monitor.txt x {s5, p5} (QC cases never used).
Pretrained: Dataset117 fold_0 checkpoint_final.pth, ALL weights (same 5 output channels; ignore is not an output).
usage: python d117_train.py  (env D1_DEADLINE unix time, D1_MAX_EPOCHS, D1_MIN_EPOCHS, D1_LR, D1_GPU_RATE_NTD, D1_JOB_START)"""
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import totalsegmentator.custom_trainers as TSC
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

D = Path(os.environ.get("D1N", "/work/u3254574/Tony/d117_5mm_ft"))
DS = "Dataset952_CTRATE5mmAirway"
PRE = Path(os.environ["nnUNet_preprocessed"]) / DS
TASK = Path(os.environ["TASK117"])
PRETRAINED = TASK / "fold_0" / "checkpoint_final.pth"
T_START = float(os.environ.get("D1_JOB_START", time.time()))
RATE = float(os.environ.get("D1_GPU_RATE_NTD", "30"))
IGN = 5


def _skel_apply(self, data_dict, **params):
    """= TS SkeletonTransform.apply but the skeleton is taken on labelled foreground only (seg > 0 and seg != ignore)."""
    from skimage.morphology import skeletonize, dilation
    seg_all = data_dict["segmentation"].numpy()
    bin_seg = (seg_all > 0) & (seg_all != IGN)
    seg_all_skel = np.zeros_like(bin_seg, dtype=np.int16)
    if not np.sum(bin_seg[0]) == 0:
        skel = skeletonize(bin_seg[0])
        skel = (skel > 0).astype(np.int16)
        if self.do_tube:
            skel = dilation(dilation(skel))
        skel *= seg_all[0].astype(np.int16)
        skel[skel == IGN] = 0
        seg_all_skel[0] = skel
    data_dict["skel"] = torch.from_numpy(seg_all_skel)
    return data_dict


TSC.SkeletonTransform.apply = _skel_apply


class DLSkel28(TSC.nnUNetDataLoaderSkel):
    """nnunetv2 2.8.1-compatible version of TS nnUNetDataLoaderSkel (TS 2.18 uses the removed self.data_shape).
    Same sampling / cropping as nnunetv2 2.8.1 nnUNetDataLoader.generate_train_batch; the TS transform pipeline adds 'skel'
    (full resolution); unlike TS (whose skel is not downsampled, so DeepSupervisionWrapper's zip only keeps the
    full-resolution term) the skeleton is downsampled to every deep-supervision scale exactly like the segmentation."""
    ds_scales = None

    def generate_train_batch(self):
        from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
        from threadpoolctl import threadpool_limits
        from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
        keys = self.get_indices()
        D_, S_, K_ = [], [], []
        with torch.no_grad(), threadpool_limits(limits=1, user_api=None):
            for j, i in enumerate(keys):
                force_fg = self.get_do_oversample(j)
                data, seg, seg_prev, props = self._data.load_case(i)
                lbs, ubs = self.get_bbox(data.shape[1:], force_fg, props["class_locations"])
                bbox = [[a, b] for a, b in zip(lbs, ubs)]
                d = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                sg = torch.from_numpy(crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                t = self.transforms(**{"image": d, "segmentation": sg})
                sk = t["skel"]
                if isinstance(t["segmentation"], list):
                    sk = DownsampleSegForDSTransform(self.ds_scales)(segmentation=sk)["segmentation"]
                D_.append(t["image"]); S_.append(t["segmentation"]); K_.append(sk)
        data_all = torch.stack(D_)
        if isinstance(S_[0], list):
            seg_all = [torch.stack([x[k] for x in S_]) for k in range(len(S_[0]))]
            skel_all = [torch.stack([x[k] for x in K_]) for k in range(len(K_[0]))]
        else:
            seg_all, skel_all = torch.stack(S_), torch.stack(K_)
        return {"data": data_all, "target": seg_all, "skel": skel_all, "keys": keys}


class nnUNetTrainer_D117FT(TSC.nnUNetTrainerSkeletonRecall):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        nnUNetTrainer.__init__(self, plans, configuration, fold, dataset_json, device)
        self.weight_srec = 1
        self.initial_lr = float(os.environ.get("D1_LR", "1e-3"))
        self.max_epochs = int(os.environ.get("D1_MAX_EPOCHS", "200"))
        self.min_epochs = int(os.environ.get("D1_MIN_EPOCHS", "20"))
        self.deadline = float(os.environ.get("D1_DEADLINE", "0"))
        self.save_every = int(os.environ.get("D1_SAVE_EVERY", "2"))
        self.num_epochs = self.max_epochs
        st = Path(self.output_folder) / "d1_epochs.json"
        if st.exists():
            self.num_epochs = json.load(open(st))["num_epochs"]
        self._t_last = time.time()

    def get_dataloaders(self):
        """= TS nnUNetTrainerSkeletonRecall.get_dataloaders with DLSkel28 (fork-based augmenter workers)."""
        from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
        from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
        from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        ps = self.configuration_manager.patch_size
        dss = self._get_deep_supervision_scales()
        rot, dummy2d, init_ps, mirror_axes = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        lm = self.label_manager
        trt = self.get_training_transforms(ps, rot, dss, mirror_axes, dummy2d, use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
                                           is_cascaded=self.is_cascaded, foreground_labels=lm.foreground_labels,
                                           regions=lm.foreground_regions if lm.has_regions else None, ignore_label=lm.ignore_label)
        vat = self.get_validation_transforms(dss, is_cascaded=self.is_cascaded, foreground_labels=lm.foreground_labels,
                                             regions=lm.foreground_regions if lm.has_regions else None, ignore_label=lm.ignore_label)
        ds_tr, ds_val = self.get_tr_and_val_datasets()
        kw = dict(oversample_foreground_percent=self.oversample_foreground_percent, sampling_probabilities=None, pad_sides=None,
                  probabilistic_oversampling=self.probabilistic_oversampling)
        dl_tr = DLSkel28(ds_tr, self.batch_size, init_ps, ps, lm, transforms=trt, **kw)
        dl_val = DLSkel28(ds_val, self.batch_size, ps, ps, lm, transforms=vat, **kw)
        dl_tr.ds_scales = dl_val.ds_scales = dss
        n = get_allowed_n_proc_DA()
        if n == 0:
            gtr, gva = SingleThreadedAugmenter(dl_tr, None), SingleThreadedAugmenter(dl_val, None)
        else:
            gtr = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None, num_processes=n, num_cached=max(6, n // 2), seeds=None,
                                               pin_memory=self.device.type == "cuda", wait_time=0.002)
            gva = NonDetMultiThreadedAugmenter(data_loader=dl_val, transform=None, num_processes=max(1, n // 2),
                                               num_cached=max(3, n // 4), seeds=None, pin_memory=self.device.type == "cuda", wait_time=0.002)
        _ = next(gtr)
        _ = next(gva)
        return gtr, gva

    def _set_epochs(self, n, why):
        n = int(max(min(n, self.max_epochs), self.current_epoch))
        if n != self.num_epochs:
            self.print_to_log_file(f"D1: num_epochs {self.num_epochs} -> {n} ({why})")
        self.num_epochs = n
        self.lr_scheduler.max_steps = n
        json.dump(dict(num_epochs=n, why=why, at_epoch=self.current_epoch, time=f"{dt.datetime.now():%F %T}"),
                  open(Path(self.output_folder) / "d1_epochs.json", "w"))

    def run_training(self):
        """= nnUNetTrainer.run_training (2.8.1) but re-reads self.num_epochs every epoch (det5mm fix)."""
        self.on_train_start()
        while self.current_epoch < self.num_epochs:
            if (D / "STOP").exists():
                self.print_to_log_file("D1: STOP file -> saving checkpoint_latest and leaving")
                self.save_checkpoint(os.path.join(self.output_folder, "checkpoint_latest.pth"))
                return
            self.on_epoch_start()
            self.on_train_epoch_start()
            outs = [self.train_step(next(self.dataloader_train)) for _ in range(self.num_iterations_per_epoch)]
            self.on_train_epoch_end(outs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                vo = [self.validation_step(next(self.dataloader_val)) for _ in range(self.num_val_iterations_per_epoch)]
                self.on_validation_epoch_end(vo)
            self.on_epoch_end()
        self.on_train_end()

    def on_epoch_start(self):
        self._t_ep0 = time.time()
        super().on_epoch_start()

    def on_epoch_end(self):
        ep = self.current_epoch
        super().on_epoch_end()
        lg = self.logger
        now = time.time()
        self._durs = getattr(self, "_durs", []) + [now - self._t_ep0]
        if self.deadline > 0:
            dur = np.array(self._durs)
            if ep == 2 and len(dur) >= 3 and not (Path(self.output_folder) / "d1_epochs.json").exists():
                per = float(np.mean(dur[1:3]))
                fit = ep + 1 + int((self.deadline - now) // per)
                self._set_epochs(max(min(fit, self.max_epochs), self.min_epochs),
                                 f"budget: {per:.1f} s/epoch, {(self.deadline - now) / 3600:.2f} h left -> {fit} epochs fit")
            elif ep >= 3 and len(dur) >= 2:
                per = float(np.mean(dur[-5:]))
                if now + 1.15 * per > self.deadline and self.num_epochs > ep + 1:
                    self._set_epochs(ep + 1, f"deadline reached ({per:.1f} s/epoch); LR not fully decayed")
        el = now - T_START
        row = dict(time=f"{dt.datetime.now():%F %T}", epoch=ep, num_epochs=self.num_epochs, epoch_s=round(self._durs[-1], 1),
                   lr=round(self.optimizer.param_groups[0]["lr"], 7), train_loss=round(float(lg.get_value("train_losses", step=-1)), 4),
                   val_loss=round(float(lg.get_value("val_losses", step=-1)), 4),
                   dice=[round(float(x), 4) for x in lg.get_value("dice_per_class_or_region", step=-1)],
                   ema_fg_dice=round(float(lg.get_value("ema_fg_dice", step=-1)), 4),
                   job_gpu_h=round(el / 3600, 3), job_ntd=round(el / 3600 * RATE, 1))
        f = D / "logs" / "train_progress.csv"
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


def setup_splits():
    PP = PRE / "nnUNetPlans_3d_fullres"
    rd = lambda n: [l.strip() for l in open(D / "lists" / n) if l.strip()]
    ok = lambda v: all((PP / f"{v}_{t}{s}").exists() for t in ("s5", "p5") for s in (".pkl", ".b2nd", "_seg.b2nd"))
    tr_ids, va_ids = rd("ids_train.txt"), rd("ids_monitor.txt")
    if os.environ.get("D1_SMOKE"):          # benchmark only: whatever monitor cases are built, as train and val
        tr_ids = va_ids = rd("bench_mon.txt")
    tr = [f"{v}_{t}" for v in tr_ids if ok(v) for t in ("s5", "p5")]
    va = [f"{v}_{t}" for v in va_ids if ok(v) for t in ("s5", "p5")]
    miss = [v for v in tr_ids + va_ids if not ok(v)]
    (D / "logs" / "excluded_from_training.txt").write_text("".join(f"{v}\n" for v in miss))
    qc = set(rd("ids_qc.txt"))
    assert not ({k.rsplit("_", 1)[0] for k in tr + va} & qc)
    assert len(tr) >= int(os.environ.get("D1_MIN_TRAIN", "4000")), f"only {len(tr)} train cases built"
    json.dump([dict(train=sorted(tr), val=sorted(va))], open(PRE / "splits_final.json", "w"), indent=1)
    print(f"splits: train {len(tr)} val {len(va)} (missing volumes {len(miss)})", flush=True)


def load_pretrained_all(tr):
    ck = torch.load(PRETRAINED, map_location="cpu", weights_only=False)
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in ck["network_weights"].items()}
    net = tr.network._orig_mod if hasattr(tr.network, "_orig_mod") else tr.network
    own = net.state_dict()
    miss = [k for k in own if k not in sd]
    shp = [k for k in own if k in sd and own[k].shape != sd[k].shape]
    assert not miss and not shp, (miss[:5], shp[:5])
    net.load_state_dict(sd, strict=True)
    tr.print_to_log_file(f"D1: loaded ALL {len(sd)} tensors from {PRETRAINED} (trainer {ck.get('trainer_name')})")


def main():
    from batchgenerators.utilities.file_and_folder_operations import load_json
    setup_splits()
    plans = load_json(str(PRE / "nnUNetPlans.json"))
    dj = load_json(str(PRE / "dataset.json"))
    out = Path(os.environ["nnUNet_results"]) / DS / "nnUNetTrainer_D117FT__nnUNetPlans__3d_fullres" / "fold_0"
    plans["continue_training"] = (out / "checkpoint_latest.pth").exists()     # nnunetv2 2.8 trainer pops this key
    tr = nnUNetTrainer_D117FT(plans, "3d_fullres", 0, dj, torch.device("cuda"))
    assert Path(tr.output_folder) == out, tr.output_folder
    latest, final = out / "checkpoint_latest.pth", out / "checkpoint_final.pth"
    if final.exists():
        print("checkpoint_final exists; nothing to do")
        return
    if latest.exists():
        tr.load_checkpoint(str(latest))
        tr.print_to_log_file(f"D1: resumed from {latest} at epoch {tr.current_epoch}")
        st = out / "d1_epochs.json"
        if st.exists():
            tr.num_epochs = json.load(open(st))["num_epochs"]
            tr.lr_scheduler.max_steps = tr.num_epochs
    else:
        tr.initialize()
        load_pretrained_all(tr)
    tr.print_to_log_file(f"D1: lr {tr.initial_lr}, epochs {tr.num_epochs} (max {tr.max_epochs}, min {tr.min_epochs}), deadline "
                         f"{dt.datetime.fromtimestamp(tr.deadline):%F %T}, DA procs {os.environ.get('nnUNet_n_proc_DA')}")
    tr.run_training()
    if final.exists():
        (D / "logs" / "DONE_train.json").write_text(json.dumps(dict(epochs=tr.num_epochs, finished=f"{dt.datetime.now():%F %T}",
                                                                     out=str(out)), indent=1))


if __name__ == "__main__":
    main()
