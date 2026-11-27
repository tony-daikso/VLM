#!/usr/bin/env python3
"""fibrosis_mil_ts diagnostics (CT-rate 3080, folds 1-4 only; fold 0 / dev / test never touched):
frozen det5mm encoder features under stem variants -> per-case mean over 48 instances -> per-stage GAP -> 5-fold LR AUROC
for 明顯 vs 陰性 (250 + 250 cases).  Also stem-output statistics (border vs interior)."""
import sys
sys.argv = [sys.argv[0], "--mode", "diag", "--root", "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil_ts/smoke",
            "--ckpt", "/media/daikso/Tony/CT-rate/owl18/det5mm/from_nano5/nnUNet_results/Dataset951_CTRATE5mmNod/"
                      "nnUNetTrainer_D5FT__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.pth", "--cfg", "diag"]
sys.path.insert(0, "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil_ts/src")
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
import fmts_train as T
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
FM = "/media/daikso/Tony/CT-rate/owl18/fibrosis_mil"
C = pd.read_csv(FM + "/work/cohort_full.csv"); C = C[(C.split == "train") & (C.fold != 0)]
r = np.random.default_rng(0)
pos = C[C.fib3 == 2].sample(250, random_state=1); neg = C[C.fib3 == 0].sample(250, random_state=2)
S = pd.concat([pos, neg]); y = (S.fib3 == 2).values.astype(int)
inst = np.linspace(0, 191, 48).round().astype(int)
X = torch.from_numpy(np.stack([np.load(f"{FM}/work/patches/{v}.npy")[inst] for v in S.volume]))   # [500,48,3,96,96]
dev = torch.device("cuda")

def probe(F):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    p = cross_val_predict(m, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return roc_auc_score(y, p)

def run(name, enc, pre):
    enc = enc.to(dev).eval(); enc.return_skips = True
    feats = None; st = []
    with torch.no_grad():
        for i in range(0, len(S), 1):
            xb = X[i:i + 1].to(dev)
            x = pre(xb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                sk = enc(x)
            g = [s.float().mean((2, 3, 4)).view(len(xb), 48, -1).mean(1).cpu().numpy() for s in sk]
            feats = g if feats is None else [np.r_[a, b] for a, b in zip(feats, g)]
            if i == 0:
                s0 = enc.stem(x).float()                     # stem output stats: border vs interior
                inner = s0[:, :, 1:-1, 1:-1, 1:-1]
                st = dict(stem_out_std_all=float(s0.std()), stem_out_std_interior=float(inner.std()),
                          interior_std_over_channels=float(inner.std((2, 3, 4)).mean()),
                          last_stage_inst_std=float(sk[-1].float().mean((2, 3, 4)).std(0).mean()))
    aucs = [round(probe(f), 3) for f in feats]
    print(name, "probe AUROC per stage 0..5:", aucs, st, flush=True)

import os
ONLY = os.environ.get("ONLY", "")
base, info = T.build_encoder()
import copy
pre0 = lambda xb: T.prep(xb, False)
0 if ONLY else run("A_pretrained_exact", copy.deepcopy(base), pre0)
# B: stem padding replicate (no extreme border) - HU-space edge replicate
e = copy.deepcopy(base); pc = e.stem.convs[0].conv
class Rep(nn.Module):
    def __init__(s, c): super().__init__(); s.c = c
    def forward(s, x):
        with torch.autocast("cuda", enabled=False):
            return s.c.conv(Fn.pad(x.float(), s.c.pad, mode="replicate"))
e.stem.convs[0].conv = Rep(pc); e.stem.convs[0].all_modules[0] = e.stem.convs[0].conv
0 if ONLY else run("B_replicate_pad", e, pre0)
# C: replicate pad + normal eps (proper instance norm on the stem)
e2 = copy.deepcopy(e); e2.stem.convs[0].norm.eps = 1e-5
0 if ONLY else run("C_replicate_pad_eps1e-5", e2, pre0)
# D: exact padding, normal eps
e3 = copy.deepcopy(base); e3.stem.convs[0].norm.eps = 1e-5
0 if ONLY else run("D_exactpad_eps1e-5", e3, pre0)
# E: simple handcrafted: mean HU histogram per case (reference)
hu = X.float() * (1224 / 255) - 1024
H = np.stack([np.histogram(h.numpy().ravel(), bins=40, range=(-1024, 200))[0] for h in hu]) / (hu[0].numel())
print("E_HU_histogram probe AUROC:", round(probe(H), 3))
import torchvision
m = torchvision.models.resnet18(); m.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))); m.fc = nn.Identity()
m = m.to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255; STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
R = []
with torch.no_grad():
    for i in range(len(S)):
        x = (X[i].to(dev).float() - MEAN) / STD
        with torch.autocast("cuda", dtype=torch.bfloat16):
            R.append(m(x).float().mean(0).cpu().numpy())
print("F_ResNet18_ImageNet_frozen probe AUROC:", round(probe(np.stack(R)), 3))
