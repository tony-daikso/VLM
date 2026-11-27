"""nod5 det5mm_ft step 5 (nano5b, 1x H100): fine-tune Dataset913 (TS lung_nodules) on Dataset952 (C5 = 5 mm image cropped with
the 5 mm lung mask, one input per volume -> cleaned thin answer moved to the C5 grid). Copy of det5mm/src/s5_train.py; changes:
dataset / paths from env (NOD5_DS, DET5), fixed epoch count (D5_MAX_EPOCHS=175, D5_DEADLINE=0 -> no budget logic; poly LR
horizon = 175), GPU rate 25 NT (H100). Everything else (trainer, lr 1e-3, no mirroring, all 913 weights incl. heads) unchanged.

Trainer nnUNetTrainer_D5FT = Dataset913's trainer (nnUNetTrainer_MOSAIC_1k_QuarterLR_NoMirroring = nnUNetTrainerNoMirroring
with initial_lr 2.5e-3) except
  - initial_lr 1e-3 (fine-tuning from a converged model: 0.4x the original 2.5e-3, poly decay as usual)
  - epochs set by the GPU budget: after epoch 3 (epoch 1 includes torch.compile warm-up) the mean time of epochs 2-3
    gives num_epochs = clip(epochs that fit before D5_DEADLINE, D5_MIN_EPOCHS, D5_MAX_EPOCHS); the poly LR horizon
    (lr_scheduler.max_steps) follows. If later epochs run slower and the deadline approaches, training stops early
    (num_epochs shrinks; the LR is then not fully decayed - logged).
  - checkpoint_latest every D5_SAVE_EVERY epochs (resumable: rerun = continue), checkpoint_best by EMA pseudo dice
  - progress rows to logs/train_progress.csv every epoch; logs/progress.md every 2 h (loss, pseudo dice, GPU h, NTD)
  - no final full-case validation (evaluation is done downstream with nenc_extract on held-out cases)
Pretrained: Dataset913 fold_0 checkpoint_final.pth, ALL weights incl. the segmentation heads (same 3 output classes;
the ignore label is not an output channel).
usage: python s5_train.py            (env: D5_DEADLINE unix time, D5_MAX_EPOCHS, D5_MIN_EPOCHS, D5_GPU_RATE_NTD)
"""
import csv
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerNoMirroring import nnUNetTrainerNoMirroring

D = Path(os.environ.get("DET5", "/work/u3254574/Tony/nod5/det5mm_ft"))
DS = os.environ.get("NOD5_DS", "Dataset952_CTRATE5mmC5Nod")
PRE = Path(os.environ["nnUNet_preprocessed"]) / DS
PRETRAINED = Path(os.environ["NE_TASK"]) / "fold_0" / "checkpoint_final.pth"
T_START = float(os.environ.get("D5_JOB_START", time.time()))
NGPU = int(os.environ.get("D5_NGPU", "1"))
RATE = float(os.environ.get("D5_GPU_RATE_NTD", "25"))
SPENT0 = float(os.environ.get("D5_SPENT_BEFORE_NTD", "0"))


class nnUNetTrainer_D5FT(nnUNetTrainerNoMirroring):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = float(os.environ.get("D5_LR", "1e-3"))
        self.max_epochs = int(os.environ.get("D5_MAX_EPOCHS", "175"))
        self.min_epochs = int(os.environ.get("D5_MIN_EPOCHS", "30"))
        self.deadline = float(os.environ.get("D5_DEADLINE", "0"))
        self.save_every = int(os.environ.get("D5_SAVE_EVERY", "2"))
        self.num_epochs = self.max_epochs
        st = Path(self.output_folder) / "d5_epochs.json"
        if st.exists():
            self.num_epochs = json.load(open(st))["num_epochs"]
        self._t_last_md = time.time()

    def _set_epochs(self, n, why):
        n = int(max(min(n, self.max_epochs), self.current_epoch))   # current_epoch = epochs finished
        if n != self.num_epochs:
            self.print_to_log_file(f"D5: num_epochs {self.num_epochs} -> {n} ({why})")
        self.num_epochs = n
        self.lr_scheduler.max_steps = n
        json.dump(dict(num_epochs=n, why=why, at_epoch=self.current_epoch, time=f"{dt.datetime.now():%F %T}"),
                  open(Path(self.output_folder) / "d5_epochs.json", "w"))

    def run_training(self):
        """= nnUNetTrainer.run_training (2.8.1) but the loop re-reads self.num_epochs every epoch (the base class fixes
        range(current_epoch, num_epochs) at start, so a budget-reduced num_epochs would overrun the poly LR horizon)."""
        self.on_train_start()
        while self.current_epoch < self.num_epochs:
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(self.num_iterations_per_epoch):
                train_outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(train_outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        self.on_train_end()

    def on_epoch_start(self):
        self._t_ep0 = time.time()
        super().on_epoch_start()

    def on_epoch_end(self):
        ep = self.current_epoch
        super().on_epoch_end()                       # increments current_epoch, saves checkpoints
        lg = self.logger
        now = time.time()
        t_ep = now - self._t_ep0                     # own timing (nnunetv2 2.8 MetaLogger has no my_fantastic_logging)
        self._durs = getattr(self, "_durs", []) + [t_ep]
        if self.deadline > 0:
            dur = np.array(self._durs)
            if ep == 2 and len(dur) >= 3 and not (Path(self.output_folder) / "d5_epochs.json").exists():
                per = float(np.mean(dur[1:3]))
                fit = ep + 1 + int((self.deadline - now) // per)
                self._set_epochs(max(min(fit, self.max_epochs), self.min_epochs), f"budget: {per:.1f} s/epoch (epochs 2-3), "
                                 f"{(self.deadline - now) / 3600:.2f} h left -> {fit} epochs fit")
            elif ep >= 3 and len(dur) >= 2:
                per = float(np.mean(dur[-5:]))
                if now + 1.15 * per > self.deadline and self.num_epochs > ep + 1:
                    self._set_epochs(ep + 1, f"deadline reached ({per:.1f} s/epoch recent); LR not fully decayed")
        # progress row
        el = now - T_START
        row = dict(time=f"{dt.datetime.now():%F %T}", epoch=ep, num_epochs=self.num_epochs, epoch_s=round(t_ep, 1),
                   lr=round(self.optimizer.param_groups[0]["lr"], 7), train_loss=round(float(lg.get_value("train_losses", step=-1)), 4),
                   val_loss=round(float(lg.get_value("val_losses", step=-1)), 4),
                   dice=[round(float(x), 4) for x in lg.get_value("dice_per_class_or_region", step=-1)],
                   ema_fg_dice=round(float(lg.get_value("ema_fg_dice", step=-1)), 4),
                   job_gpu_h=round(el / 3600 * NGPU, 3), job_ntd=round(el / 3600 * NGPU * RATE, 1),
                   total_ntd=round(SPENT0 + el / 3600 * NGPU * RATE, 1))
        f = D / "logs" / "train_progress.csv"
        new = not f.exists()
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        if now - self._t_last_md > 7200 or ep in (0, 2):
            self._t_last_md = now
            with open(D / "logs" / "progress.md", "a") as fh:
                fh.write(f"- {row['time']} epoch {ep + 1}/{self.num_epochs}：{row['epoch_s']} s/epoch，train loss {row['train_loss']}，"
                         f"val loss {row['val_loss']}，val pseudo dice（lung, nodule）{row['dice']}，EMA {row['ema_fg_dice']}，lr {row['lr']}；"
                         f"本 job 約 {row['job_gpu_h']} GPU 小時（{row['job_ntd']} 元），累計約 {row['total_ntd']} 元\n")


def load_pretrained_all(tr):
    ck = torch.load(PRETRAINED, map_location="cpu", weights_only=False)
    sd = ck["network_weights"]
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
    net = tr.network._orig_mod if hasattr(tr.network, "_orig_mod") else tr.network
    own = net.state_dict()
    miss = [k for k in own if k not in sd]
    shp = [k for k in own if k in sd and own[k].shape != sd[k].shape]
    assert not miss and not shp, (miss[:5], shp[:5])
    net.load_state_dict(sd, strict=True)
    tr.print_to_log_file(f"D5: loaded ALL {len(sd)} tensors (incl. seg heads) from {PRETRAINED} (trainer {ck.get('trainer_name')})")


def main():
    from batchgenerators.utilities.file_and_folder_operations import load_json
    plans = load_json(str(PRE / "nnUNetResEncUNetLPlans.json"))
    dj = load_json(str(PRE / "dataset.json"))
    out = Path(os.environ["nnUNet_results"]) / DS / "nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres" / "fold_0"
    plans["continue_training"] = (out / "checkpoint_latest.pth").exists()     # nnunetv2 2.8 trainer pops this key
    tr = nnUNetTrainer_D5FT(plans, "3d_fullres", 0, dj, torch.device("cuda"))
    assert Path(tr.output_folder) == out, tr.output_folder
    latest = Path(tr.output_folder) / "checkpoint_latest.pth"
    final = Path(tr.output_folder) / "checkpoint_final.pth"
    if final.exists():
        print("checkpoint_final exists; nothing to do")
        return
    if latest.exists():
        tr.load_checkpoint(str(latest))
        tr.print_to_log_file(f"D5: resumed from {latest} at epoch {tr.current_epoch}")
        st = Path(tr.output_folder) / "d5_epochs.json"
        if st.exists():
            tr.num_epochs = json.load(open(st))["num_epochs"]
            tr.lr_scheduler.max_steps = tr.num_epochs
    else:
        tr.initialize()
        load_pretrained_all(tr)
    tr.print_to_log_file(f"D5: lr {tr.initial_lr}, epochs {tr.num_epochs} (max {tr.max_epochs}, min {tr.min_epochs}), deadline "
                         f"{dt.datetime.fromtimestamp(tr.deadline):%F %T}, save_every {tr.save_every}, DA procs {os.environ.get('nnUNet_n_proc_DA')}")
    tr.run_training()
    (D / "logs" / "DONE_train.json").write_text(json.dumps(dict(epochs=tr.num_epochs, finished=f"{dt.datetime.now():%F %T}",
                                                                 out=str(tr.output_folder)), indent=1))


if __name__ == "__main__":
    main()
