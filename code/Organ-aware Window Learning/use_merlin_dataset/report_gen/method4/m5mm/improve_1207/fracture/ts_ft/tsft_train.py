import sys, time, argparse, json, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "/mnt/home/tony.tu/Tony/merlin_m4/fracture_improve/ts_ft")
from tsft_common import *
from scipy.stats import rankdata
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--fold", type=int, default=0)
ap.add_argument("--mode", default="full")  # full | last2
ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--eval_every", type=int, default=2000)
ap.add_argument("--n_train", type=int, default=0); ap.add_argument("--n_val", type=int, default=0)
ap.add_argument("--pos_w", type=float, default=6.0); ap.add_argument("--nw", type=int, default=12)
a = ap.parse_args()
OUT = f"{M5}/fracture_improve/ts_ft/runs/{a.name}"; os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)
tr, va = get_split(a.fold)
if a.n_train:  # smoke: keep all-ish positives ratio ~20%
    p = tr[tr.y_cs == 1].sample(a.n_train // 5, random_state=0); n = tr[tr.y_cs == 0].sample(a.n_train - len(p), random_state=0); tr = pd.concat([p, n])
if a.n_val:
    p = va[va.y_cs == 1].sample(a.n_val // 5, random_state=0); n = va[va.y_cs == 0].sample(a.n_val - len(p), random_state=0); va = pd.concat([p, n])
print("train", len(tr), int(tr.y_cs.sum()), "val", len(va), int(va.y_cs.sum()), flush=True)
w = np.where(tr.y_cs.values == 1, a.pos_w, 1.0)
sam = torch.utils.data.WeightedRandomSampler(w, a.steps * a.bs, replacement=True)
dl = torch.utils.data.DataLoader(DS(tr.study_id, tr.y_cs, True), batch_size=a.bs, sampler=sam, num_workers=a.nw, drop_last=True, prefetch_factor=4)
vdl = torch.utils.data.DataLoader(DS(va.study_id, va.y_cs, False), batch_size=8, num_workers=a.nw)
m = TSCls().cuda().to(memory_format=torch.channels_last_3d)
if a.mode == "last2":
    for n, p in m.encoder.named_parameters():
        if not any(f"stages.{i}." in n for i in (3, 4)): p.requires_grad = False
enc = [p for p in m.encoder.parameters() if p.requires_grad]
opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": m.head.parameters(), "lr": a.lr * 10}], weight_decay=1e-2)
base = [g["lr"] for g in opt.param_groups]; warm = min(300, a.steps // 10)
def auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def evaluate():
    m.eval(); S = []
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for x, y in vdl: S.append(m(x.cuda(non_blocking=True)).float().cpu())
    m.train(); s = torch.cat(S).numpy(); return auc(va.y_cs.values, s), s
best = -1; log = []; t0 = time.time(); run = 0
m.train()
for i, (x, y) in enumerate(dl, 1):
    f = min(1, i / warm) * 0.5 * (1 + np.cos(np.pi * i / a.steps))
    for g, b in zip(opt.param_groups, base): g["lr"] = b * f
    x, y = x.cuda(non_blocking=True), y.cuda()
    with torch.autocast("cuda", torch.bfloat16): lo = m(x)
    loss = F.binary_cross_entropy_with_logits(lo.float(), y)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    run = loss.item() if i == 1 else .98 * run + .02 * loss.item()
    if i % 50 == 0: print(f"step {i} loss_ema {run:.4f} t {time.time()-t0:.0f}s", flush=True)
    if i % a.eval_every == 0 or i == a.steps:
        v, s = evaluate(); log.append({"step": i, "loss_ema": run, "fold_auc": v})
        print(f"EVAL step {i} fold{a.fold} AUC {v:.4f}", flush=True)
        torch.save(m.state_dict(), f"{OUT}/last.pt")
        if v > best:
            best = v; torch.save(m.state_dict(), f"{OUT}/best.pt"); pd.DataFrame({"study_id": va.study_id.values, "y": va.y_cs.values, "logit": s}).to_csv(f"{OUT}/fold_scores_best.csv", index=False)
        json.dump({"args": vars(a), "log": log, "best": best, "gpu_seconds": time.time() - t0}, open(f"{OUT}/log.json", "w"), indent=1)
print("DONE best", best, "sec", time.time() - t0)
