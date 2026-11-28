"""gs15_ft full-train version (膽結石 production head).  Same recipe as outputs_final/gallstones15_ft/scripts/gs15_ft.py
(selected config tf2 by train OOF on 11-06: TS Dataset297 encoder stages >= 2 fine-tuned, 3 windows baseline / 40/400 / 60/150,
stage 3+4 [mean|max|GB-masked mean] -> dropout .3 -> linear, AdamW (enc lr 1e-4, head 1e-3, wd 1e-4), OneCycle pct .15,
12 epochs, batch 16, pos_weight = neg/pos, best epoch by inner 12 % TRAIN holdout AUROC, 2 seeds; fold seeds 100+s,
final seeds 200+s; GS1 5-fold OOF on train only; final = all train -> val once).  Test never read (labels csv asserted).
Changes vs the tier0 script (engineering only, recipe unchanged):
  * inputs from gs15_pack_mm.py memmaps (hu int16, gb packbits) instead of one 16 GB in-RAM npz;
  * --micro: gradient accumulation (batch 16 = micro x steps; the encoder uses InstanceNorm, so the gradient is identical)
    so it fits the 10 GB RTX 3080;
  * every fitted model is saved (fold k seed s, final seed s) + per-fit resume (a finished fit is skipped on restart);
  * config/seeds/inner AUROC per epoch saved to summary.json.
usage: gs15_ft_full.py LABELS PACK_DIR OUT --train-from 2 [--epochs 12 --seeds 2 --bs 16 --micro 8]"""
import sys, os, time, json, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score as auc
ap = argparse.ArgumentParser(); ap.add_argument("labels"); ap.add_argument("pack"); ap.add_argument("out")
ap.add_argument("--ts", default="/home/daikso/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres")
ap.add_argument("--src", default="/media/daikso/Tony/OWL/mw_exp/src")
ap.add_argument("--train-from", type=int, default=2)
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--micro", type=int, default=8); ap.add_argument("--pred-bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--threads", type=int, default=4); ap.add_argument("--folds", default=""); ap.add_argument("--max-epochs-bench", type=int, default=0)
ap.add_argument("--skip-final", action="store_true"); ap.add_argument("--ram", action="store_true")
a = ap.parse_args(); os.makedirs(f"{a.out}/models", exist_ok=True)
sys.path.insert(0, a.src)
from encoder import NnUNetEncoder
from windowing import apply_window
torch.set_num_threads(a.threads); dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
STOP = f"{a.out}/STOP"

lab = pd.read_csv(a.labels); assert set(lab.split) <= {"train", "val"}
if a.limit: lab = pd.concat([lab[lab.split == "train"].head(a.limit), lab[lab.split == "val"].head(a.limit // 4)]).reset_index(drop=True)
C = 64; N = len(lab)
pids = np.load(f"{a.pack}/ids.npy"); pok = np.load(f"{a.pack}/ok.npy"); pos = {s: i for i, s in enumerate(pids) if pok[i]}
HUm = np.load(f"{a.pack}/hu.npy", mmap_mode=None if a.ram else "r"); GBm = np.load(f"{a.pack}/gb.npy", mmap_mode=None if a.ram else "r")  # --ram: sequential read into RAM (random memmap reads are HDD-seek bound)
row = np.array([pos.get(s, -1) for s in lab.study_id]); ok = row >= 0
print(f"pack rows {ok.sum()}/{N}", flush=True)
y = lab.y.values; has = ~np.isnan(y) & ok; y = np.nan_to_num(y).astype(np.float32)
tr = (lab.split == "train").values; fold = lab.fold.values

enc0 = NnUNetEncoder(a.ts, device="cuda"); NORM = enc0.norm
BASE_SD = {k: v.detach().clone() for k, v in enc0.encoder.state_dict().items()}
WINS = [{"type": "baseline"}, {"level": 40, "width": 400}, {"level": 60, "width": 150}]; NW = len(WINS)
CH = enc0.stage_channels([3, 4])


class FT(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = enc0.encoder; s.enc.load_state_dict(BASE_SD)
        for i, st in enumerate(s.enc.stages):
            for p in st.parameters(): p.requires_grad_(i >= a.train_from)
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(NW * (3 * CH[0] + 2 * CH[1]), 1))
    def forward(s, x, g):
        B = g.shape[0]; out = []; h = x
        for i, st in enumerate(s.enc.stages):
            if i < a.train_from:
                with torch.no_grad(): h = st(h)
            else: h = st(h)
            if i >= 3: out.append(h)
        f3, f4 = out
        g3 = F.adaptive_max_pool3d(g, f3.shape[2:]).repeat_interleave(NW, 0)
        gm = (f3 * g3).sum((2, 3, 4)) / g3.sum((2, 3, 4)).clamp(min=1)
        v = torch.cat([f3.mean((2, 3, 4)), f3.amax((2, 3, 4)), gm, f4.mean((2, 3, 4)), f4.amax((2, 3, 4))], 1)
        v = F.layer_norm(v.float(), v.shape[1:]).view(B, -1)
        return s.head(v)[:, 0]


def load_np(idx):
    r = row[idx]; o = np.argsort(r); inv = np.empty_like(o); inv[o] = np.arange(len(o))
    h = np.asarray(HUm[r[o]])[inv]; g = np.unpackbits(np.asarray(GBm[r[o]])[inv], axis=1).reshape(-1, C, C, C)
    return h, g


def batch(idx, train):
    h, g = load_np(idx)
    h = torch.from_numpy(h).to(dev).float(); g = torch.from_numpy(g).to(dev).float()[:, None]
    if train:
        h = h * (1 + 0.04 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5)) + 20 * (torch.rand(len(idx), 1, 1, 1, device=dev) - .5)
        sh = tuple(int(v) for v in np.random.randint(-6, 7, 3))
        h = torch.roll(h, sh, (1, 2, 3)); g = torch.roll(g, sh, (2, 3, 4))
    x = torch.stack([apply_window(h, w, NORM) for w in WINS], 1).reshape(-1, 1, C, C, C)
    return x, g


def predict(m, idx):
    m.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), a.pred_bs):
            out.append(m(*batch(idx[i:i + a.pred_bs], False)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def fit(idx_tr, idx_es, idx_pred, seed, tag):
    fm = f"{a.out}/models/{tag}.pt"; fp = f"{a.out}/models/{tag}_pred.npz"
    if os.path.exists(fm) and os.path.exists(fp):
        z = np.load(fp); print(f"{tag}: resume (saved)", flush=True); return z["p"], float(z["best"]), json.loads(str(z["hist"]))
    torch.manual_seed(seed); np.random.seed(seed)
    m = FT().to(dev)
    ep_ = [p for i, st in enumerate(m.enc.stages) if i >= a.train_from for p in st.parameters()]
    groups = [{"params": m.head.parameters(), "lr": a.lr * 10}] + ([{"params": ep_, "lr": a.lr}] if ep_ else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(len(idx_tr) / a.bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.15)
    npos = y[idx_tr].sum(); pw = torch.tensor((len(idx_tr) - npos) / max(npos, 1), device=dev)
    best, bst, best_ep, hist = -1, None, -1, []
    nep = a.max_epochs_bench or a.epochs
    for ep in range(nep):
        if os.path.exists(STOP): print("STOP seen", flush=True); sys.exit(3)
        m.train(); perm = np.random.permutation(idx_tr); tl = 0; t1 = time.time()
        for i in range(0, len(perm), a.bs):
            j = np.sort(perm[i:i + a.bs]); opt.zero_grad()
            for k0 in range(0, len(j), a.micro):
                jj = j[k0:k0 + a.micro]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(*batch(jj, True))
                loss = F.binary_cross_entropy_with_logits(lg.float(), torch.from_numpy(y[jj]).to(dev), pos_weight=pw) * (len(jj) / len(j))
                loss.backward(); tl += loss.item() * len(j)
            opt.step(); sch.step()
        sc = auc(y[idx_es], predict(m, idx_es))
        hist.append(dict(ep=ep, loss=tl / len(perm), inner=float(sc), sec=time.time() - t1))
        print(f"  {tag} ep {ep} loss {tl / len(perm):.4f} inner AUROC {sc:.4f} {time.time() - t1:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}G", flush=True)
        if sc > best: best, best_ep, bst = sc, ep, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bst); p = predict(m, idx_pred)
    torch.save({"state_dict": {k: v.cpu() for k, v in bst.items()}, "best_epoch": best_ep, "inner_auroc": best, "seed": seed, "tag": tag,
                "train_from": a.train_from, "windows": WINS, "ts": a.ts, "n_fit": int(len(idx_tr)), "n_es": int(len(idx_es)),
                "head_in": NW * (3 * CH[0] + 2 * CH[1]), "crop": "central 64^3 of 96^3 x 1.5 mm gs15 crop; inputs HU + GB r0 mask"}, fm + ".tmp")
    os.replace(fm + ".tmp", fm)
    np.savez(fp, p=p, idx=idx_pred, best=best, hist=json.dumps(hist))
    del m, opt, bst; torch.cuda.empty_cache(); return p, best, hist


tri = np.where(tr & has)[0]; vai = np.where(~tr & ok)[0]
oof = np.full(N, np.nan); log = {}
folds = [int(k) for k in a.folds.split(",")] if a.folds else sorted(np.unique(fold[tri].astype(int)))
T0 = time.time()
for k in folds:
    a_ = tri[fold[tri] != k]; b_ = np.where(tr & ok & (fold == k))[0]
    a_ = np.random.default_rng(int(k)).permutation(a_); nes = int(0.12 * len(a_)); ps = []
    for sd in range(a.seeds):
        t1 = time.time(); p, b, h = fit(a_[nes:], a_[:nes], b_, 100 + sd, f"fold{k}_seed{sd}"); ps.append(p); log[f"f{k}_s{sd}"] = dict(inner=b, hist=h)
        print(f"fold {k} seed {sd} inner {b:.4f} {time.time() - t1:.0f}s (elapsed {(time.time() - T0) / 3600:.2f} h)", flush=True)
    oof[b_] = np.mean(ps, 0); hb = has[b_]
    print(f"fold {k} OOF AUROC {auc(y[b_][hb], oof[b_][hb]):.4f}", flush=True)
    pd.DataFrame({"study_id": lab.study_id.values[b_], "fold": k, "ft": oof[b_]}).to_csv(f"{a.out}/oof_fold{k}.csv", index=False)
if a.max_epochs_bench: print("BENCH_DONE", flush=True); sys.exit(0)
k_ = tr & has & ~np.isnan(oof); res = dict(oof=float(auc(y[k_], oof[k_])), fits=log, args=vars(a), n_train=int(len(tri)),
                                           n_train_pos=int(y[tri].sum()), n_val=int(len(vai)))
print(f"FT train OOF {res['oof']:.4f}", flush=True)
ti = np.where(tr)[0]
pd.DataFrame({"study_id": lab.study_id.values[ti], "fold": fold[ti].astype(int), "ft": oof[ti]}).to_csv(f"{a.out}/oof_train.csv", index=False)
if a.skip_final or len(vai) == 0:
    json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1); print("GS15_FT_OOF_DONE", flush=True); sys.exit(0)
rr = np.random.default_rng(0).permutation(tri); nes = int(0.12 * len(rr)); vs = []
for sd in range(a.seeds):
    p, b, h = fit(rr[nes:], rr[:nes], vai, 200 + sd, f"final_seed{sd}"); vs.append(p); log[f"final_s{sd}"] = dict(inner=b, hist=h)
vv = np.mean(vs, 0)
hv = has[vai]; res["val"] = float(auc(y[vai][hv], vv[hv])); print(f"FT val {res['val']:.4f}", flush=True)
pd.DataFrame({"study_id": lab.study_id.values[vai], "ft": vv}).to_csv(f"{a.out}/val_scores.csv", index=False)
json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1); print("GS15_FT_DONE", flush=True)
