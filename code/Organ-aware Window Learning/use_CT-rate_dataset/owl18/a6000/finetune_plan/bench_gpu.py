"""CT-RATE fine-tune planning: synthetic train-step benchmark of candidate 3D encoders on the A6000 (no data, no labels).

Per config: encoder (TS Dataset297 / CT-FM SegResEncoder / RADAR PlainConv encoder) + global mean|max pool of the
last stage -> linear 18 (BCE), bf16 autocast, AdamW; stages < train_from run under no_grad; optional activation
checkpointing of the trained stages. Windows (NW) are stacked on the batch axis as in gs15_ft. GPU memory is capped
with set_per_process_memory_fraction (default 10 GiB). Reports s/sample (train step) and s/sample (inference), peak GiB.
usage: python bench_gpu.py --group ts|ctfm|radar [--vram-gb 10] [--out logs/bench_gpu.jsonl]
"""
import argparse, json, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--group", required=True); ap.add_argument("--vram-gb", type=float, default=10)
ap.add_argument("--out", default="logs/bench_gpu.jsonl"); ap.add_argument("--only", default="")
a = ap.parse_args()
dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
tot = torch.cuda.get_device_properties(0).total_memory / 2**30
torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot), 0)

TS = os.path.expanduser("~/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/"
                        "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres")
CTFM = os.path.expanduser("~/Desktop/Tony/models/ct_fm_feature_extractor")


def build(kind):
    if kind == "ts":
        sys.path.insert(0, os.path.expanduser("~/Desktop/Tony/VLM/OWL/mw_exp/src"))
        from encoder import NnUNetEncoder
        enc = NnUNetEncoder(TS, device="cuda").encoder
        stages, ch = list(enc.stages), int(enc.output_channels[-1])
    elif kind == "ctfm":
        from monai.networks.nets.segresnet_ds import SegResEncoder
        from safetensors.torch import load_file
        enc = SegResEncoder(**json.load(open(f"{CTFM}/config.json")))
        enc.load_state_dict(load_file(f"{CTFM}/model.safetensors"), strict=True)
        n = len(enc.layers)  # stage i = [conv_init] + blocks_i + downsample_i (Identity on the last)
        stages = [nn.Sequential(*([enc.conv_init] if i == 0 else []), lvl["blocks"], lvl["downsample"]) for i, lvl in enumerate(enc.layers)]
        ch = 32 * 2 ** (n - 1)
    elif kind == "radar":  # architecture of RADAR VisionBranch encoder (random init: speed only)
        from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
        enc = PlainConvEncoder(1, 6, [32, 64, 128, 256, 320, 320], nn.Conv3d,
                               [[1, 3, 3], [1, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3], [3, 3, 3]],
                               [[1, 1, 1], [1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
                               [2, 2, 2, 2, 2, 2], conv_bias=True, norm_op=nn.BatchNorm3d, nonlin=nn.ReLU,
                               nonlin_kwargs={"inplace": True}, return_skips=True)
        stages, ch = list(enc.stages), 320
    return stages, ch


class Net(nn.Module):
    def __init__(s, stages, ch, nw, train_from, ck):
        super().__init__(); s.stages = nn.ModuleList(stages); s.nw, s.tf, s.ck = nw, train_from, ck
        for i, st in enumerate(s.stages):
            for p in st.parameters(): p.requires_grad_(i >= train_from)
        s.head = nn.Linear(2 * ch * nw, 18)

    def forward(s, x):  # x [B*NW,1,Z,Y,X]
        h = x
        for i, st in enumerate(s.stages):
            if i < s.tf:
                with torch.no_grad(): h = st(h)
            elif s.ck and i < len(s.stages) - 1:
                h = checkpoint(st, h, use_reentrant=False)
            else:
                h = st(h)
        v = torch.cat([h.mean((2, 3, 4)), h.amax((2, 3, 4))], 1).float()
        return s.head(v.view(-1, s.nw * v.shape[1]))


CFG = {
    "ts": [  # name, shape (z,y,x), NW, train_from, ckpt
        ("ts_A3mm_nw3_tf0", (128, 112, 144), 3, 0, False),
        ("ts_A3mm_nw3_tf2", (128, 112, 144), 3, 2, False),
        ("ts_A3mm_nw4_tf0", (128, 112, 144), 4, 0, False),
        ("ts_C15lung_nw3_tf2", (192, 160, 224), 3, 2, False),
        ("ts_C15lung_nw3_tf2_ck", (192, 160, 224), 3, 2, True),
        ("ts_C15lung_nw3_tf0_ck", (192, 160, 224), 3, 0, True),
        ("ts_C15lung_nw1_tf0_ck", (192, 160, 224), 1, 0, True),
        ("ts_B15full_nw1_tf2_ck", (240, 192, 288), 1, 2, True),
    ],
    "ctfm": [
        ("ctfm_A3mm_tf0", (128, 112, 144), 1, 0, False),
        ("ctfm_C15lung_tf0_ck", (192, 160, 224), 1, 0, True),
        ("ctfm_C15lung_tf2_ck", (192, 160, 224), 1, 2, True),
        ("ctfm_D113_tf0_ck", (112, 256, 320), 1, 0, True),
        ("ctfm_D113_tf2_ck", (112, 256, 320), 1, 2, True),
    ],
    "radar": [
        ("radar_E115_tf0_ck", (64, 256, 320), 1, 0, True),
        ("radar_E115_tf2_ck", (64, 256, 320), 1, 2, True),
    ],
}


def run(name, shape, nw, tf, ck, stages, ch):
    res = {"name": name, "shape": shape, "nw": nw, "train_from": tf, "ckpt": ck}
    net = Net(stages, ch, nw, tf, ck).to(dev)
    res["params_M"] = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    res["trainable_M"] = round(sum(p.numel() for p in net.parameters() if p.requires_grad) / 1e6, 2)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4)
    for bs in (2, 1):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            x = torch.randn(bs * nw, 1, *shape, device=dev); y = (torch.rand(bs, 18, device=dev) > .8).float()
            net.train()
            for it in range(11):
                if it == 3: torch.cuda.synchronize(); t = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.binary_cross_entropy_with_logits(net(x), y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            torch.cuda.synchronize()
            res.update(bs=bs, train_s_per_sample=round((time.time() - t) / 8 / bs, 4),
                       train_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            break
        except torch.OutOfMemoryError:
            opt.zero_grad(set_to_none=True); x = y = loss = None; torch.cuda.empty_cache()
            res[f"oom_bs{bs}"] = True
    try:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); net.eval()
        x = torch.randn(nw, 1, *shape, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for it in range(8):
                if it == 2: torch.cuda.synchronize(); t = time.time()
                net(x)
        torch.cuda.synchronize()
        res.update(infer_s_per_sample=round((time.time() - t) / 6, 4), infer_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    except torch.OutOfMemoryError:
        res["infer_oom"] = True
    del net, opt; torch.cuda.empty_cache()
    return res


os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
for c in CFG[a.group]:
    if a.only and a.only not in c[0]: continue
    st, ch_ = build(a.group)  # fresh weights per config
    r = run(*c, st, ch_)
    r["gpu"] = torch.cuda.get_device_name(0); r["vram_cap_gib"] = a.vram_gb
    print(json.dumps(r), flush=True)
    with open(a.out, "a") as fh: fh.write(json.dumps(r) + "\n")
