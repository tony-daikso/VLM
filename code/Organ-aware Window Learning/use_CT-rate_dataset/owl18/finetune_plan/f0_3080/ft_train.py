"""CT-RATE 18-class end-to-end fine-tune of a 3D encoder (gs15_ft recipe generalised), 5-fold OOF + dev scores.

arch ts   : TotalSegmentator Dataset297 (3 mm 'total') nnU-Net encoder (InstanceNorm), nnU-Net CT normalisation, 1 window.
arch ctfm : CT-FM SegResEncoder (project-lighter, IDC 148k CT; no CT-RATE), HU [-1024,2048] -> [0,1]; BatchNorm kept in
            eval mode (running stats frozen, affine trained).
input C   : lung crop 1.5 mm (cache C/, lobe labels MC/).   input A: full chest 3 mm (cache A/, TS mask M3/ -> lobes).
Stages < --train-from run under no_grad (tf2 = gs15 'tf2'); trained stages (except the last) use activation checkpointing.
Head: last two stages -> [global mean | global max | 5 lobe-masked means] each -> concat -> LayerNorm -> Dropout .3 -> Linear 18.
Loss: BCE masked on uncertain labels (NaN), class bias initialised at log prior. AdamW (enc lr, head 10x), OneCycle pct .15,
bf16 autocast, batch --bs with --accum gradient accumulation, grad clip 1.
Train aug (GPU): random crop position (CPU), L-R flip, axial rotation +-10 deg & scale +-10 % (p .5), HU x(1+-.02) +-10, noise.
Eval: tiles of the crop size covering the volume (1 per axis unless the volume is > crop + 16 voxels, then 2), logits averaged.
Rules: labels csv must hold train/dev rows only (asserted; test_locked never read). Folds = csv 'fold' (split.csv, patient
grouped). Best epoch per fold = macro AUROC on an inner 12 % patient-grouped holdout of the training folds (train only).
Per fold: OOF scores for its held-out fold + scores for all dev rows (dev never used for any choice).
Outputs (logits): OUT/oof_fold{k}.csv, OUT/dev_fold{k}.csv, OUT/model_fold{k}.pt (trained params + head + cfg), OUT/log_fold{k}.jsonl;
after all folds: OUT/oof_train.csv, OUT/dev_scores.csv (mean over folds), OUT/summary.json.  Resume: finished folds skipped.
Stop: touch OUT/STOP (stops after the current epoch, fold left unfinished).
usage: python ft_train.py --arch ts --input C --labels L.csv --cache DIR --out DIR [--folds 0,1,2,3,4] [--epochs 8] [--vram-gb 10]
"""
import argparse, json, math, os, sys, time
for _i, _a in enumerate(sys.argv):  # cuDNN workspace cap must be in the environment before torch / cuDNN initialise
    if _a == "--cudnn-ws-mb" and _i + 1 < len(sys.argv) and int(sys.argv[_i + 1]) > 0:
        os.environ["CUDNN_CONV_WSCAP_DBG"] = sys.argv[_i + 1]
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--arch", required=True, choices=["ts", "ctfm"]); ap.add_argument("--input", required=True, choices=["C", "A"])
ap.add_argument("--labels", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=1); ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--wd", type=float, default=1e-4)
ap.add_argument("--train-from", type=int, default=2); ap.add_argument("--crop", default="")
ap.add_argument("--vram-gb", type=float, default=10); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="smoke: first N train rows / N//4 dev rows")
ap.add_argument("--max-steps", type=int, default=0, help="smoke: stop each epoch after N optimizer steps")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ts", default=os.path.expanduser("~/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/"
                                                   "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"))
ap.add_argument("--encoder-src", default=os.path.expanduser("~/Desktop/Tony/VLM/OWL/mw_exp/src"), help="dir with encoder.py (NnUNetEncoder)")
ap.add_argument("--cudnn-ws-mb", type=int, default=0, help="cap cuDNN conv workspace (MiB) via CUDNN_CONV_WSCAP_DBG; 0 = off")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
FINDINGS = ["medical_material", "arterial_wall_calcification", "cardiomegaly", "pericardial_effusion", "coronary_artery_wall_calcification",
            "hiatal_hernia", "lymphadenopathy", "emphysema", "atelectasis", "lung_nodule", "lung_opacity", "pulmonary_fibrotic_sequela",
            "pleural_effusion", "mosaic_attenuation_pattern", "peribronchial_thickening", "consolidation", "bronchiectasis",
            "interlobular_septal_thickening"]
NF = len(FINDINGS)
TS = a.ts
CTFM = os.path.expanduser("~/Desktop/Tony/models/ct_fm_feature_extractor")
CROP = tuple(int(v) for v in a.crop.split(",")) if a.crop else ((176, 144, 208) if a.input == "C" else (128, 128, 160))
dev = torch.device("cuda"); torch.backends.cudnn.benchmark = False
torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30)), 0)
STOP = os.path.join(a.out, "STOP")
say = lambda m: print(f"[{time.strftime('%m-%d %H:%M:%S')}] {m}", flush=True)

# ---------------- data
lab = pd.read_csv(a.labels)
assert set(lab.split) <= {"train", "dev"}, "labels must hold train/dev rows only"
tr = lab[lab.split == "train"].reset_index(drop=True); dv = lab[lab.split == "dev"].reset_index(drop=True)
if a.limit:
    tr = tr.head(a.limit).reset_index(drop=True); dv = dv.head(max(2, a.limit // 4)).reset_index(drop=True)
CDIRS = a.cache.split(",")  # several cache roots allowed (e.g. nvme + Passport); each volume is read from the first root that has it


def croot(v):
    for d in CDIRS:
        if os.path.exists(f"{d}/meta/{v}.json"): return d
    return None


have = lambda v: croot(v) is not None
miss_t, miss_d = int((~tr.volume.map(have)).sum()), int((~dv.volume.map(have)).sum())
assert miss_t == 0 and miss_d == 0, f"cache missing: train {miss_t}, dev {miss_d}"
Yt = tr[FINDINGS].values.astype(np.float32); Yd = dv[FINDINGS].values.astype(np.float32)
fold = tr.fold.values.astype(int)


class DS(torch.utils.data.Dataset):
    def __init__(s, vols, train):
        s.v, s.train = list(vols), train

    def __len__(s):
        return len(s.v)

    def load(s, v):
        import blosc2
        cr = croot(v)
        x = blosc2.unpack_array2(open(f"{cr}/{a.input}/{v}.b2", "rb").read())
        if a.input == "C":
            m = blosc2.unpack_array2(open(f"{cr}/MC/{v}.b2", "rb").read())
        else:
            m3 = blosc2.unpack_array2(open(f"{cr}/M3/{v}.b2", "rb").read())
            m = np.zeros_like(m3)
            for i, l in enumerate([10, 11, 12, 13, 14]):
                m[m3 == l] = i + 1
        return x, m

    def __getitem__(s, i):
        x, m = s.load(s.v[i])
        rng = np.random.default_rng() if s.train else None
        if s.train:
            st = [int(rng.integers(0, max(0, n - c) + 1)) for n, c in zip(x.shape, CROP)]
            return torch.from_numpy(crop_pad(x, st, -1024)), torch.from_numpy(crop_pad(m, st, 0))
        pos = []
        for n, c in zip(x.shape, CROP):
            pos.append([max(0, (n - c) // 2)] if n <= c + 16 else [0, n - c])
        tiles = [(z, y, xx) for z in pos[0] for y in pos[1] for xx in pos[2]]
        return (torch.from_numpy(np.stack([crop_pad(x, t, -1024) for t in tiles])), torch.from_numpy(np.stack([crop_pad(m, t, 0) for t in tiles])))


def crop_pad(x, st, fill):
    o = np.full(CROP, fill, x.dtype)
    sl = tuple(slice(s, min(s + c, n)) for s, c, n in zip(st, CROP, x.shape))
    src = x[sl]
    off = [max(0, (c - n) // 2) if n < c else 0 for c, n in zip(CROP, x.shape)]
    o[off[0]:off[0] + src.shape[0], off[1]:off[1] + src.shape[1], off[2]:off[2] + src.shape[2]] = src
    return o


# ---------------- model
def build_stages():
    if a.arch == "ts":
        sys.path.insert(0, a.encoder_src)
        from encoder import NnUNetEncoder
        e = NnUNetEncoder(TS, device="cpu")
        assert getattr(e.encoder, "stem", None) is None, "encoder has a stem: not handled"
        stages = list(e.encoder.stages); ch = [int(c) for c in e.encoder.output_channels]
        n = e.norm
        norm = lambda h: (h.clamp(n["percentile_00_5"], n["percentile_99_5"]) - n["mean"]) / n["std"]
        for p in e.encoder.parameters(): p.requires_grad_(True)
    else:
        from monai.networks.nets.segresnet_ds import SegResEncoder
        from safetensors.torch import load_file
        import json as _j
        e = SegResEncoder(**_j.load(open(f"{CTFM}/config.json"))); e.load_state_dict(load_file(f"{CTFM}/model.safetensors"), strict=True)
        L = list(e.layers)  # stage i = [downsample_{i-1}] + blocks_i (stage 0 = conv_init + blocks_0) -> taps = block outputs
        stages = [nn.Sequential(e.conv_init, L[0]["blocks"])] + [nn.Sequential(L[i - 1]["downsample"], L[i]["blocks"]) for i in range(1, len(L))]
        ch = [32 * 2 ** i for i in range(len(L))]
        norm = lambda h: (h.clamp(-1024, 2048) + 1024) / 3072
    return stages, ch, norm


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        st, ch, s.norm = build_stages()
        s.stages = nn.ModuleList(st); s.tf = a.train_from
        for i, m in enumerate(s.stages):
            for p in m.parameters(): p.requires_grad_(i >= s.tf)
        d = (ch[-2] + ch[-1]) * 7
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.3), nn.Linear(d, NF))

    def train(s, mode=True):
        super().train(mode)
        for m in s.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()
        return s

    def feats(s, x, m):  # x [B,1,Z,Y,X] float HU, m [B,Z,Y,X] lobe labels
        h = s.norm(x); taps = []
        n = len(s.stages)
        for i, st in enumerate(s.stages):
            if i < s.tf:
                with torch.no_grad(): h = st(h)
            elif s.training and i < n - 1:
                h = checkpoint(st, h, use_reentrant=False)
            else:
                h = st(h)
            if i >= n - 2: taps.append(h)
        oh = F.one_hot(m.long(), 6)[..., 1:].permute(0, 4, 1, 2, 3).float()  # [B,5,Z,Y,X]
        out = []
        for f in taps:
            f = f.float()
            w = F.adaptive_avg_pool3d(oh, f.shape[2:])                 # lobe fraction per cell
            lm = torch.einsum("bczyx,blzyx->blc", f, w) / w.sum((2, 3, 4)).clamp(min=1e-3)[..., None]
            out += [f.mean((2, 3, 4)), f.amax((2, 3, 4)), lm.flatten(1)]
        return torch.cat(out, 1)

    def forward(s, x, m):
        return s.head(s.feats(x, m))


def gpu_aug(x, m):
    """x [B,Z,Y,X] int16 HU, m [B,Z,Y,X] uint8 -> float x [B,1,...], m [B,...] (labels)."""
    x = x.to(dev, non_blocking=True).float(); m = m.to(dev, non_blocking=True).float()
    B = x.shape[0]
    flip = torch.rand(B, device=dev) < .5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x); m = torch.where(flip[:, None, None, None], m.flip(-1), m)
    x = x * (1 + 0.04 * (torch.rand(B, 1, 1, 1, device=dev) - .5)) + 20 * (torch.rand(B, 1, 1, 1, device=dev) - .5)
    x = x + torch.randn_like(x) * (15 * torch.rand(B, 1, 1, 1, device=dev))
    x, m = x[:, None], m[:, None]
    do = torch.rand(B, device=dev) < .5
    if do.any():
        ang = (torch.rand(B, device=dev) - .5) * 2 * math.radians(10); sc = 1 + (torch.rand(B, device=dev) - .5) * .2
        th = torch.zeros(B, 3, 4, device=dev); th[:, 0, 0] = 1  # grid coords (x, y, z) -> rotate in the axial x-y plane
        c, s_ = torch.cos(ang) / sc, torch.sin(ang) / sc
        th[:, 0, 0], th[:, 0, 1], th[:, 1, 0], th[:, 1, 1], th[:, 2, 2] = c, -s_, s_, c, 1 / sc
        th[~do] = torch.eye(3, 4, device=dev)
        g = F.affine_grid(th, x.shape, align_corners=False)
        x = F.grid_sample(x + 1024, g, mode="bilinear", padding_mode="zeros", align_corners=False) - 1024
        m = F.grid_sample(m, g, mode="nearest", padding_mode="zeros", align_corners=False)
    return x, m[:, 0]


def aucs(Y, P):
    from sklearn.metrics import roc_auc_score
    r = []
    for f in range(Y.shape[1]):
        ok = ~np.isnan(Y[:, f]); y = Y[ok, f]
        r.append(roc_auc_score(y, P[ok, f]) if 0 < y.sum() < len(y) else np.nan)
    return np.array(r)


@torch.no_grad()
def predict(net, vols):
    net.eval(); out = np.zeros((len(vols), NF), np.float32)
    dl = torch.utils.data.DataLoader(DS(vols, False), batch_size=1, num_workers=a.workers, pin_memory=False, collate_fn=lambda b: b[0])
    for i, (x, m) in enumerate(dl):
        lg = []
        for t in range(x.shape[0]):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg.append(net(x[t:t + 1, None].to(dev).float(), m[t:t + 1].to(dev).float()).float())
        out[i] = torch.cat(lg).mean(0).cpu().numpy()
    return out


def trained_state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()
            if k.startswith("head.") or (k.startswith("stages.") and int(k.split(".")[1]) >= net.tf)}


def run_fold(k):
    torch.manual_seed(a.seed * 100 + k); np.random.seed(a.seed * 100 + k)
    ti = np.where(fold != k)[0]; oi = np.where(fold == k)[0]
    pats = tr.patient_id.values[ti]; up = np.unique(pats)
    hold_p = set(np.random.default_rng(5 + k).permutation(up)[:max(1, int(round(.12 * len(up))))])
    hmask = np.array([p in hold_p for p in pats]); fit_i, hold_i = ti[~hmask], ti[hmask]
    say(f"fold {k}: fit {len(fit_i)} holdout {len(hold_i)} oof {len(oi)} dev {len(dv)}")
    net = Net().to(dev)
    prior = np.nanmean(Yt[fit_i], 0).clip(1e-3, 1 - 1e-3)
    with torch.no_grad(): net.head[-1].bias.copy_(torch.from_numpy(np.log(prior / (1 - prior))).float())
    enc_p = [p for i, st in enumerate(net.stages) if i >= net.tf for p in st.parameters()]
    groups = [{"params": list(net.head.parameters()), "lr": a.lr * 10}] + ([{"params": enc_p, "lr": a.lr}] if enc_p else [])
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    spe = math.ceil(len(fit_i) / (a.bs * a.accum))
    if a.max_steps: spe = min(spe, a.max_steps)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=a.epochs * spe, pct_start=0.15)
    Ytt = torch.from_numpy(Yt)
    ds = DS(tr.volume.values[fit_i], True)
    best, best_ep, best_sd = -1, -1, None
    logf = open(f"{a.out}/log_fold{k}.jsonl", "a")
    for ep in range(a.epochs):
        if os.path.exists(STOP): say("STOP"); return False
        net.train(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        perm = np.random.permutation(len(fit_i))
        sub = torch.utils.data.Subset(ds, perm.tolist())
        dl = torch.utils.data.DataLoader(sub, batch_size=a.bs, num_workers=a.workers, pin_memory=False, drop_last=True, persistent_workers=False)
        ls, n_step, opt_steps = [], 0, 0
        opt.zero_grad(set_to_none=True)
        for j, (x, m) in enumerate(dl):
            idx = fit_i[perm[j * a.bs:(j + 1) * a.bs]]
            y = Ytt[idx].to(dev); msk = ~torch.isnan(y); y = torch.nan_to_num(y)
            xa, ma = gpu_aug(x, m)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(xa, ma)
            loss = (F.binary_cross_entropy_with_logits(lg.float(), y, reduction="none") * msk).sum() / msk.sum().clamp(min=1)
            (loss / a.accum).backward(); ls.append(loss.item()); n_step += 1
            if n_step % a.accum == 0:
                torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                if opt_steps < spe: sch.step()
                opt_steps += 1
                if a.max_steps and opt_steps >= a.max_steps: break
        while opt_steps < spe:  # keep the OneCycle schedule aligned if an epoch had fewer steps
            sch.step(); opt_steps += 1
        tt = time.time() - t0
        ph = predict(net, tr.volume.values[hold_i]); au = aucs(Yt[hold_i], ph); mac = float(np.nanmean(au))
        np.save(f"{a.out}/hold_logits_fold{k}_ep{ep}.npy", ph)
        rec = dict(fold=k, ep=ep, loss=float(np.mean(ls)), hold_macro=mac, hold_per_class=dict(zip(FINDINGS, [None if np.isnan(v) else round(float(v), 4) for v in au])), train_s=round(tt), eval_s=round(time.time() - t0 - tt),
                   peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2), s_per_case=round(tt / max(1, n_step * a.bs), 4))
        say(json.dumps(rec)); logf.write(json.dumps(rec) + "\n"); logf.flush()
        if best_sd is None or mac > best: best, best_ep, best_sd = mac, ep, trained_state(net)
    net.load_state_dict(best_sd, strict=False)
    pd.DataFrame({"volume": tr.volume.values[hold_i]}).to_csv(f"{a.out}/hold_ids_fold{k}.csv", index=False)
    torch.save({"state": best_sd, "best_ep": best_ep, "hold_macro": best, "cfg": vars(a), "crop": CROP}, f"{a.out}/model_fold{k}.pt")
    po = predict(net, tr.volume.values[oi]); pdv = predict(net, dv.volume.values)
    pd.DataFrame(po, columns=FINDINGS).assign(volume=tr.volume.values[oi], fold=k).to_csv(f"{a.out}/oof_fold{k}.csv", index=False)
    pd.DataFrame(pdv, columns=FINDINGS).assign(volume=dv.volume.values).to_csv(f"{a.out}/dev_fold{k}.csv", index=False)
    say(f"fold {k} done: best ep {best_ep} hold {best:.4f}; OOF fold macro {np.nanmean(aucs(Yt[oi], po)):.4f}")
    del net, opt; torch.cuda.empty_cache()
    return True


say(f"ft_train {vars(a)} crop={CROP} train {len(tr)} dev {len(dv)}")
for k in [int(v) for v in a.folds.split(",")]:
    if os.path.exists(f"{a.out}/dev_fold{k}.csv"):
        say(f"fold {k} exists, skip"); continue
    if not run_fold(k): sys.exit(0)
fs = sorted(set(fold))
if all(os.path.exists(f"{a.out}/dev_fold{k}.csv") for k in fs):
    oof = pd.concat([pd.read_csv(f"{a.out}/oof_fold{k}.csv") for k in fs]).set_index("volume").loc[tr.volume]
    oof.reset_index().to_csv(f"{a.out}/oof_train.csv", index=False)
    dvs = sum(pd.read_csv(f"{a.out}/dev_fold{k}.csv").set_index("volume").loc[dv.volume, FINDINGS] for k in fs) / len(fs)
    dvs.reset_index().to_csv(f"{a.out}/dev_scores.csv", index=False)
    au = aucs(Yt, oof[FINDINGS].values)
    json.dump({"oof_macro": float(np.nanmean(au)), "oof_per_class": dict(zip(FINDINGS, map(float, au))), "cfg": vars(a), "crop": CROP},
              open(f"{a.out}/summary.json", "w"), indent=1)
    say(f"ALL FOLDS DONE: OOF macro {np.nanmean(au):.4f}")
