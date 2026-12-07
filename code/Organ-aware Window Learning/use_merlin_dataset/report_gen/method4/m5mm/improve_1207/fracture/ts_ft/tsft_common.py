import json, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pandas as pd
M5 = "/mnt/home/tony.tu/Tony/merlin_m4"
RES = f"{M5}/ts_home/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres/"
MEAN, STD, LO, HI = -50.38697721419439, 503.39235619144, -1004.0, 1588.0
CANVAS = (176, 160, 160)  # z,y,x, multiples of 16
LAB = f"{M5}/oof5_split/labels/labels_cs_fracture_trval.csv"
FOLDS = f"{M5}/oof5/folds.csv"
PREP = f"{M5}/ts5/prep"
NF = [32, 64, 128, 256, 320]

def load_ts_encoder(pretrained=True):
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    net = PlainConvUNet(1, 5, NF, nn.Conv3d, [[3,3,3]]*5, [[1,1,1],[2,2,2],[2,2,2],[2,2,2],[2,2,2]], [2]*5, 118, [2]*4, True,
                        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps":1e-5,"affine":True},
                        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace":True}, deep_supervision=True)
    if pretrained:
        ck = torch.load(RES + "fold_0/checkpoint_final.pth", map_location="cpu", weights_only=False)
        print("load", net.load_state_dict(ck["network_weights"], strict=True))
    return net

class TSCls(nn.Module):
    """TS nnU-Net encoder -> multi-scale (stage 2,3,4) GAP+GMP -> linear. Decoder dropped unless aux."""
    def __init__(self, pretrained=True, aux=False, drop=0.2):
        super().__init__()
        net = load_ts_encoder(pretrained)
        self.encoder = net.encoder
        self.decoder = net.decoder if aux else None
        d = sum(NF[2:]) * 2
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(d, 1)
    def forward(self, x, want_seg=False):
        skips = self.encoder(x)
        feats = []
        for s in skips[2:]:
            feats += [s.mean((2,3,4)), s.amax((2,3,4))]
        logit = self.head(self.drop(torch.cat(feats, 1))).squeeze(1)
        if want_seg and self.decoder is not None:
            return logit, self.decoder(skips)
        return logit

def read_case(cid, train):
    hu = np.load(f"{PREP}/{cid}.npz")["hu"]  # z,y,x int16
    x = np.clip(hu.astype(np.float32), LO, HI)
    x = (x - MEAN) / STD
    out = np.full(CANVAS, (-1024 - MEAN) / STD, np.float32)
    sl_in, sl_out = [], []
    for n, c in zip(x.shape, CANVAS):
        if n > c:
            st = np.random.randint(0, n - c + 1) if train else (n - c) // 2
            sl_in.append(slice(st, st + c)); sl_out.append(slice(0, c))
        else:
            st = np.random.randint(0, c - n + 1) if train else (c - n) // 2
            sl_in.append(slice(0, n)); sl_out.append(slice(st, st + n))
    out[tuple(sl_out)] = x[tuple(sl_in)]
    if train:
        if np.random.rand() < .5: out = out[:, :, ::-1]  # L-R flip (NoMirroring trainer: mild; spine/rib symmetric)
        out = out * np.random.uniform(.95, 1.05) + np.random.uniform(-.05, .05)
    return np.ascontiguousarray(out)

class DS(torch.utils.data.Dataset):
    def __init__(self, ids, y, train): self.ids, self.y, self.train = list(ids), np.asarray(y, np.float32), train
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        return torch.from_numpy(read_case(self.ids[i], self.train))[None], torch.tensor(self.y[i])

def get_split(fold):
    lab = pd.read_csv(LAB)[["study_id", "y_cs"]]
    f = pd.read_csv(FOLDS)
    d = f.merge(lab, on="study_id")
    d = d[(d.split == "train") & d.y_cs.notna()]
    return d[d.fold != fold], d[d.fold == fold]
