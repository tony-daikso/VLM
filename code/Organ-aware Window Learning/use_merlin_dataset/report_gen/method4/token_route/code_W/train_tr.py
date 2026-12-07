#!/usr/bin/env python3
"""Train the token route arms (Lingshu-7B LLM + unit tokenizer; no global resampler).

  Stage 1 (shared by X1 / X2 / X3): unit tokenizer only, LLM frozen, plain LM loss, 1 epoch, lr 1e-3
      python train_tr.py --stage 1 --llm <Lingshu-7B> --root <token_route> --out <runs>/S1
  Stage 2 (2 epochs, LoRA r16 / a32 + tokenizer; lr LoRA 2e-4, tokenizer 1e-4, aux heads 1e-3):
      X1: python train_tr.py --stage 2 --init <runs>/S1/final --root ... --out <runs>/X1
      X2: ... --aux-weight 0.5                         (aux heads at layers 14 and 27, --aux-layers)
      X3: ... --aux-weight 0.5 --pos-line-weight 3     (target tokens of positive-finding lines x3)
  Cue: --cue-source gt_dropout (default; <root>/data/cue_gt.json, dropout 0.3, sample map) on train rows, exactly
  as U-gt / T-gt; val rows keep the classifier line.

<root> = build_tr_data.py output (data/{train,val}.jsonl, data/unit_layout.json, data/token_meta_unit.csv,
data/cue_gt.json, features/). Saved every epoch + best/ (val LM loss) + final/: unit_tokenizer.pt, aux_heads.pt (X2/X3),
lora/ (stage 2), manifest.json. log.csv: step, epoch, loss, lm (plain), aux, val_lm, val_aux, lr, sec, peak GB.
DataLoader pin_memory=False always.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
import mgpu  # noqa: E402
from m4_common import BACKBONES  # noqa: E402
from m4_data import CueGT  # noqa: E402
from train import load_llm  # noqa: E402
from tr_data import TRDataset, collate, read_meta_unit  # noqa: E402
from tr_data_z import TRZDataset  # noqa: E402
from tr_data_w import TRWDataset  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tr_model import AuxHeads, TRModel, UnitTokenizer  # noqa: E402
from tr_units import load_layout, variant_of  # noqa: E402

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest() if p and Path(p).exists() else None


def gpu_note(min_free_gb, force, idx=0):
    """refuse a GPU another job holds (unified-memory GB10 reports no memory: print and continue only with --force-gpu)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        used, total = (float(x) for x in out[min(idx, len(out) - 1)].split(","))
    except Exception:  # noqa: BLE001
        print("[gpu] nvidia-smi gives no memory numbers (GB10?)", flush=True)
        if not force:
            sys.exit("[gpu] pass --force-gpu after checking by hand")
        return
    free = (total - used) / 1024
    print(f"[gpu] used {used / 1024:.1f} / {total / 1024:.1f} GB, free {free:.1f} GB", flush=True)
    if free < min_free_gb and not force:
        sys.exit(f"[gpu] only {free:.1f} GB free; another job holds the GPU")


def build(a, device):
    dtype = torch.bfloat16 if a.dtype == "bf16" else torch.float32
    tk, llm = load_llm(a.llm, dtype, device, a.backbone)
    llm.config.use_cache = False
    root = Path(a.root)
    layout = load_layout(root, a)                                         # arm Y2: q / n_img of the tokenizer variant
    meta = read_meta_unit(root / "data/token_meta_unit.csv")
    ut = UnitTokenizer(meta, layout, llm.config.hidden_size, dim=a.tok_dim, depth=a.tok_depth, heads=a.tok_heads,
                       ff_mult=a.tok_ff, tok_mode=a.tok_mode, mean_skip=a.mean_skip,
                       tok_skip=a.tok_skip).to(device)
    print(f"[tokenizer] variant {variant_of(a)} n_img {layout['n_img']}", flush=True)
    aux = AuxHeads(llm.config.hidden_size, a.aux_layers).to(device) if a.aux_weight > 0 else None
    if a.init:
        sd = torch.load(Path(a.init) / "unit_tokenizer.pt", map_location=device)
        ut.load_state_dict(sd)
        print("[init] unit tokenizer from", a.init, flush=True)
        if aux is not None and (Path(a.init) / "aux_heads.pt").exists():
            aux.load_state_dict(torch.load(Path(a.init) / "aux_heads.pt", map_location=device))
            print("[init] aux heads from", a.init, flush=True)
    llm.requires_grad_(False)
    if a.stage == 2 and a.init_lora:                                      # W arms: continue a trained LoRA (Z1 / Z2)
        from peft import PeftModel
        llm = PeftModel.from_pretrained(llm, a.init_lora, is_trainable=True)
        print("[init] LoRA from", a.init_lora, flush=True)
    elif a.stage == 2:
        from peft import LoraConfig, get_peft_model
        llm = get_peft_model(llm, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                             target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    if a.grad_ckpt:
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(llm, "enable_input_require_grads"):
            llm.enable_input_require_grads()
    img_id = tk.convert_tokens_to_ids(BACKBONES[a.backbone]["img_token"])
    return tk, layout, TRModel(llm, ut, img_id, aux)


def save(model, a, out_dir, extra):
    if int(os.environ.get("RANK", "0")) != 0:      # torchrun: only rank 0 writes checkpoints
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.unit_tok.state_dict(), out_dir / "unit_tokenizer.pt")
    if model.aux is not None:
        torch.save(model.aux.state_dict(), out_dir / "aux_heads.pt")
    if a.stage == 2:
        model.llm.save_pretrained(out_dir / "lora")
    root = Path(a.root)
    man = {"args": vars(a), "arm": a.arm, "llm": a.llm, "backbone": BACKBONES[a.backbone],
           "layout_md5": md5(root / "data/unit_layout.json"), "train_md5": md5(root / "data/train.jsonl"),
           "val_md5": md5(root / "data/val.jsonl"), "cue_gt_md5": md5(root / "data/cue_gt.json"),
           "qa_train_md5": md5(a.qa_train) if getattr(a, "qa_train", "") else None,
           "plan_md5": md5(a.plan) if getattr(a, "plan", "") else None,
           "n_img_tokens": model.unit_tok.n_img, "n_units": model.unit_tok.U, "tok_variant": variant_of(a), "time": time.strftime("%Y-%m-%d %H:%M"),
           **extra}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


def to(b, k, device):
    return b[k].to(device) if k in b else None


def ans_sums(ce, sel, aid, J):
    """per-answer sums of token CE and token counts: ce / sel from TRModel.forward, aid [B, L] answer ids -> [B, J]"""
    B = aid.shape[0]
    a = aid[:, 1:][sel]
    r = torch.arange(B, device=ce.device)[:, None].expand_as(sel)[sel]
    s = torch.zeros(B, J, device=ce.device, dtype=ce.dtype).index_put((r, a), ce, accumulate=True)
    n = torch.zeros(B, J, device=ce.device).index_put((r, a), torch.ones_like(ce, dtype=torch.float), accumulate=True)
    return s, n


@torch.no_grad()
def evaluate(model, dl, device, amp, aux_weight, world=1):
    model.eval()
    tot = n = 0
    aux_tot = aux_n = 0
    for b in dl:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            o = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device),
                      b["tok"].to(device), b["mask"].to(device), aux_y=to(b, "aux_y", device), aux_weight=aux_weight)
        tot, n = tot + o.lm_loss_plain.item() * o.n_target, n + o.n_target
        if o.aux_loss is not None:
            aux_tot, aux_n = aux_tot + o.aux_loss.item(), aux_n + 1
    model.train()
    if world > 1:                                    # val batches are dealt round-robin over ranks; sum the partial sums
        tot, n, aux_tot, aux_n = mgpu.all_sum([tot, n, aux_tot, aux_n], device, world)
    return tot / max(n, 1), (aux_tot / aux_n if aux_n else None)


def make_val_loader(ds_va, a, col, rank, world):
    """single process: the plain sequential loader. torchrun: the same micro-bs batches, dealt round-robin over ranks
    (each batch is evaluated exactly once, so the pooled val numbers equal the single-process ones)."""
    if world == 1:
        return DataLoader(ds_va, batch_size=a.micro_bs, shuffle=False, collate_fn=col, num_workers=a.num_workers,
                          pin_memory=False)
    n = len(ds_va)
    batches = [list(range(i, min(i + a.micro_bs, n))) for i in range(0, n, a.micro_bs)]
    return DataLoader(ds_va, batch_sampler=mgpu.batches_for_rank(batches, rank, world), collate_fn=col,
                      num_workers=a.num_workers, pin_memory=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--arm", default="", help="name written to the manifest (S1 / X1 / X2 / X3)")
    ap.add_argument("--llm", required=True)
    ap.add_argument("--root", required=True, help="build_tr_data.py output dir (data/ + features/)")
    ap.add_argument("--feat-root", default="", help="default <root>/features")
    ap.add_argument("--init", default="", help="dir with unit_tokenizer.pt (stage 1 final/) for stage 2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=0, help="default 1 (stage 1) / 2 (stage 2)")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-n", type=int, default=400)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=0.0, help="stage 1 tokenizer lr (1e-3) / stage 2 LoRA lr (2e-4)")
    ap.add_argument("--tok-lr", type=float, default=1e-4, help="stage 2 tokenizer lr")
    ap.add_argument("--aux-lr", type=float, default=1e-3, help="aux heads lr")
    ap.add_argument("--warmup", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--tok-dim", type=int, default=1024)
    ap.add_argument("--tok-depth", type=int, default=1)
    ap.add_argument("--tok-heads", type=int, default=8)
    ap.add_argument("--tok-ff", type=int, default=2)
    ap.add_argument("--tok-mode", default="pool", choices=["pool", "raw"],
                    help="arm Y2: raw = no pooling, one image token per OWL token (1,082)")
    ap.add_argument("--q-cap", type=int, default=0, help="arm Y2 (pool): q = min(n_tok, q_cap) per unit; 0 = 2 / 3")
    ap.add_argument("--mean-skip", action="store_true", help="arm Y2 (pool): + per-query Linear of the unit mean")
    ap.add_argument("--tok-skip", action="store_true",
                    help="arm Y2 (pool): + unit mean of per-token MLP features (LLM width) on every image token")
    ap.add_argument("--aux-weight", type=float, default=0.0, help="X2 / X3: 0.5")
    ap.add_argument("--aux-layers", type=lambda s: [int(x) for x in s.split(",")], default=[14, 27],
                    help="hidden_states index = output of decoder block k (1-based)")
    ap.add_argument("--aux-fx-other", default="case", choices=["case", "neg", "off"],
                    help="fracture label of non-vertebral bone units: case-level / negatives only / none")
    ap.add_argument("--pos-line-weight", type=float, default=1.0, help="X3: 3")
    ap.add_argument("--cue-source", default="gt_dropout", choices=["oof", "gt_dropout"])
    ap.add_argument("--cue-dropout", type=float, default=0.3)
    ap.add_argument("--backbone", default="lingshu7b", choices=sorted(BACKBONES))
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--no-cudnn-sdp", action="store_true",
                    help="disable the cuDNN SDPA backend (torch 2.9 + H100: it re-plans for every new padded length, "
                         "~2x slower steps; flash / mem-efficient SDPA give the same math)")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-free-gb", type=float, default=30)
    ap.add_argument("--force-gpu", action="store_true")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--qa-train", default="", help="Z arms: QA items jsonl (build_qa.py) for the train rows")
    ap.add_argument("--qa-min", type=int, default=3)
    ap.add_argument("--qa-max", type=int, default=6)
    ap.add_argument("--qa-first-p", type=float, default=0.5)
    ap.add_argument("--save-every-steps", type=int, default=0, help="extra checkpoint (step_<n>/) every n steps")
    ap.add_argument("--plan", default="", help="W arms: build_qa_w.py plan_<ARM>.jsonl (report-only / QA-only no-cue)")
    ap.add_argument("--init-lora", default="", help="W arms: LoRA dir to continue (runs/Z1/best/lora)")
    ap.add_argument("--con-weight", type=float, default=0.0, help="W arms: image-contrastive margin loss weight (0.5)")
    ap.add_argument("--con-margin", type=float, default=1.0, help="nats per answer (sum over its tokens)")
    ap.add_argument("--con-p", type=float, default=1.0, help="fraction of QA rows that get the shuffled-image pass")
    ap.add_argument("--ckpt-every", type=int, default=0, help="W arms: full resumable state (weights + optimizer + step) "
                    "in <out>/ckpt every n steps (1-epoch runs only)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt (weights, optimizer, step; the "
                    "fixed sample order skips the micro-batches already done)")
    ap.add_argument("--dist-accum", default="split", choices=["split", "keep"],
                    help="torchrun only. split (default): per-rank grad-accum = --grad-accum / world, so the effective batch "
                         "(micro-bs x grad-accum summed over ranks), step count and LR schedule equal the single-GPU run; "
                         "keep: every rank keeps --grad-accum (effective batch = world x larger, fewer steps; scale lr yourself)")
    a = ap.parse_args()
    if a.stage == 1 and (a.aux_weight or a.pos_line_weight != 1.0):
        sys.exit("stage 1 is the shared plain-LM stage (no aux / no line weights)")
    if a.stage == 2 and not a.init:
        sys.exit("stage 2 starts from the shared stage-1 tokenizer: --init <S1>/final")
    a.lr = a.lr or (1e-3 if a.stage == 1 else 2e-4)
    a.epochs = a.epochs or (1.0 if a.stage == 1 else 2.0)
    a.arm = a.arm or ("S1" if a.stage == 1 else "X3" if a.pos_line_weight != 1 else "X2" if a.aux_weight else "X1")
    root = Path(a.root)
    feat_root = a.feat_root or str(root / "features")

    resume_state = None
    if a.resume:
        ck = Path(a.out) / "ckpt"
        resume_state = torch.load(ck / "state.pt", map_location="cpu", weights_only=False)
        a.init, a.init_lora = str(ck), str(ck / "lora")
        print(f"[resume] from {ck} at step {resume_state['step']}", flush=True)
    random.seed(a.seed + (resume_state["step"] if resume_state else 0))
    torch.manual_seed(a.seed)
    rank, world, device = mgpu.init(a.device)
    ga = a.grad_accum
    if world > 1 and a.dist_accum == "split":
        if a.grad_accum % world:
            sys.exit(f"--grad-accum {a.grad_accum} is not divisible by world size {world}: use a divisor, or --dist-accum keep")
        ga = a.grad_accum // world
    a.world_size = world
    print(f"[dist] world {world}; micro-bs {a.micro_bs} x grad-accum/rank {ga} x world {world} = effective batch {a.micro_bs * ga * world}", flush=True)
    if device.type == "cuda":
        gpu_note(a.min_free_gb, a.force_gpu, mgpu.local_rank())
        if a.no_cudnn_sdp:
            torch.backends.cuda.enable_cudnn_sdp(False)
            print("[sdpa] cuDNN SDPA backend disabled", flush=True)
    amp = device.type == "cuda" and a.dtype == "bf16"
    tk, layout, model = build(a, device)

    cue = CueGT(str(root / "data/cue_gt.json"), a.cue_dropout, "sample", unclear="omit") \
        if a.cue_source == "gt_dropout" else None
    use_aux = a.aux_weight > 0
    if a.plan:                                                       # W arms: report-only / QA-only (no cue) plan
        ds_tr = TRWDataset(root / "data/train.jsonl", tk, layout, feat_root, a.max_len, 0, a.backbone,
                           True, cue, a.pos_line_weight, use_aux, a.aux_fx_other, plan_jsonl=a.plan)
    elif a.qa_train:                                                 # Z arms: report + QA conversation
        ds_tr = TRZDataset(root / "data/train.jsonl", tk, layout, feat_root, a.max_len, a.train_limit, a.backbone,
                           True, cue, a.pos_line_weight, use_aux, a.aux_fx_other, qa_jsonl=a.qa_train,
                           qa_min=a.qa_min, qa_max=a.qa_max, qa_first_p=a.qa_first_p)
    else:
        ds_tr = TRDataset(root / "data/train.jsonl", tk, layout, feat_root, a.max_len, a.train_limit, a.backbone, True,
                          cue, a.pos_line_weight, use_aux, a.aux_fx_other)
    ds_va = TRDataset(root / "data/val.jsonl", tk, layout, feat_root, a.max_len, a.val_n, a.backbone, False,
                      None, 1.0, use_aux, a.aux_fx_other, with_labels=True)
    col = functools.partial(collate, pad_id=tk.pad_token_id, train=True)
    sampler_tr = None
    if a.ckpt_every or a.resume:                                     # fixed sample order (resumable, 1 epoch)
        order = torch.randperm(len(ds_tr), generator=torch.Generator().manual_seed(a.seed)).tolist()
        if world == 1:
            n_full = len(order) // a.micro_bs * a.micro_bs
            skip = resume_state["step"] * ga * a.micro_bs if resume_state else 0
            n_steps_epoch = n_full // a.micro_bs // ga
            dl_tr = DataLoader(ds_tr, batch_size=a.micro_bs, sampler=order[skip:n_full], collate_fn=col,
                               num_workers=a.num_workers, pin_memory=False, drop_last=True,
                               persistent_workers=a.num_workers > 0)
        else:                                                        # micro-batch j of every optimizer step -> rank j % world
            gm = ga * world                                          # global micro-batches per optimizer step
            n_micro = len(order) // a.micro_bs // gm * gm
            n_steps_epoch = n_micro // gm
            skip_m = resume_state["step"] * gm if resume_state else 0
            batches = [order[i * a.micro_bs:(i + 1) * a.micro_bs] for i in range(skip_m, n_micro)]
            dl_tr = DataLoader(ds_tr, batch_sampler=mgpu.batches_for_rank(batches, rank, world), collate_fn=col,
                               num_workers=a.num_workers, pin_memory=False, persistent_workers=a.num_workers > 0)
    else:
        n_steps_epoch = None
        if world > 1:
            from torch.utils.data.distributed import DistributedSampler
            sampler_tr = DistributedSampler(ds_tr, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=True)
        dl_tr = DataLoader(ds_tr, batch_size=a.micro_bs, shuffle=sampler_tr is None, sampler=sampler_tr, collate_fn=col,
                           num_workers=a.num_workers, pin_memory=False, drop_last=True,
                           persistent_workers=a.num_workers > 0)
    dl_va = make_val_loader(ds_va, a, col, rank, world)

    groups = [{"name": "tokenizer", "params": list(model.unit_tok.parameters()),
               "lr": a.lr if a.stage == 1 else a.tok_lr}]
    if a.stage == 2:
        groups.append({"name": "lora", "params": [p for p in model.llm.parameters() if p.requires_grad], "lr": a.lr})
    if model.aux is not None:
        groups.append({"name": "aux", "params": list(model.aux.parameters()), "lr": a.aux_lr})
    n_train = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    all_params = [p for g in groups for p in g["params"]]
    if world > 1:                                                    # same start weights, rank-specific dropout / cue sampling
        mgpu.sync_params(all_params, world)
        torch.manual_seed(a.seed + 1000 * rank)
        random.seed(a.seed + 1000 * rank)
    print(f"[model] arm {a.arm}; trainable {json.dumps({k: round(v / 1e6, 2) for k, v in n_train.items()})} M; "
          f"n_img {model.unit_tok.n_img} units {model.unit_tok.U}; train {len(ds_tr)} val {len(ds_va)}", flush=True)
    opt = torch.optim.AdamW(groups, weight_decay=0.0, betas=(0.9, 0.999))
    steps_per_epoch = n_steps_epoch or len(dl_tr) // ga
    total = max(1, int(steps_per_epoch * a.epochs))
    if a.max_steps:
        total = min(total, a.max_steps) if steps_per_epoch else a.max_steps
    warm = max(1, int(total * a.warmup))
    base = [g["lr"] for g in opt.param_groups]

    def set_lr(step):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
        for g, b0 in zip(opt.param_groups, base):
            g["lr"] = b0 * f

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    new_log = not (out / "log.csv").exists()
    log = open(out / "log.csv", "a") if rank == 0 else open(os.devnull, "w")
    if new_log:
        log.write("step,epoch,loss,lm_plain,aux,aux_l1,aux_l2,val_lm,val_aux,lr,sec,peak_gb,sec_per_step,con,gap,viol\n")
    model.train()
    step, micro, best, t0 = 0, 0, float("inf"), time.time()
    if resume_state:
        opt.load_state_dict(resume_state["opt"])
        step, micro = resume_state["step"], resume_state["step"] * ga
        print(f"[resume] optimizer restored, step {step}/{total}", flush=True)
    run = {"loss": [], "lm": [], "aux": [], "a1": [], "a2": [], "con": [], "gap": [], "viol": []}
    epoch, t_last = 0, time.time()
    prev = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    while step < total:
        epoch += 1
        if sampler_tr is not None:
            sampler_tr.set_epoch(epoch)
        for b in dl_tr:
            ids_, att_, lab_ = b["input_ids"].to(device), b["attention_mask"].to(device), b["labels"].to(device)
            tok_, msk_ = b["tok"].to(device), b["mask"].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                o = model(ids_, att_, lab_, tok_, msk_, loss_w=to(b, "loss_w", device),
                          aux_y=to(b, "aux_y", device), aux_weight=a.aux_weight)
            loss = o.loss
            if a.con_weight > 0 and "is_qa" in b and bool(b["is_qa"].any()) and (len(b["case_id"]) > 1 or prev is not None):
                # image-contrastive margin on the answers: same tokens, donor = the previous row's OWL tokens (another
                # case; no cue line in QA rows, so both passes are cue-free); L = mean relu(m - (lp_own - lp_other)).
                # micro-bs 1: donor = the row of the previous micro-batch (cached tok / mask).
                Bn = len(b["case_id"])
                if Bn > 1:
                    perm = torch.roll(torch.arange(Bn), 1)
                    dcid = [b["case_id"][perm[i]] for i in range(Bn)]
                    dtok, dmsk = tok_, msk_
                else:
                    perm = torch.zeros(1, dtype=torch.long)
                    dcid = [prev[0]]
                    dtok, dmsk = prev[1], prev[2]
                q = b["is_qa"].clone() & torch.tensor([b["case_id"][i] != dcid[i] for i in range(Bn)])
                if a.con_p < 1:
                    q &= torch.rand(Bn) < a.con_p
                if bool(q.any()):
                    idx = q.nonzero().squeeze(1)
                    dn = perm[idx]
                    aid = b["ans_id"].to(device)
                    J = int(aid.max()) + 1
                    idx_d, dn_d = idx.to(device), dn.to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        o2 = model(ids_[idx_d], att_[idx_d], lab_[idx_d], dtok[dn_d], dmsk[dn_d])
                    s1, n1 = ans_sums(o.ce, o.sel, aid, J)
                    s2, _ = ans_sums(o2.ce, o2.sel, aid[idx_d], J)
                    valid = n1[idx_d] > 0
                    valid[:, 0] = False
                    gap = (s2 - s1[idx_d])[valid]                  # = log p(ans | own) - log p(ans | other)
                    if gap.numel():
                        con = F.relu(a.con_margin - gap).mean()
                        loss = loss + a.con_weight * con
                        run["con"].append(con.item())
                        run["gap"].append(gap.mean().item())
                        run["viol"].append((gap < a.con_margin).float().mean().item())
            (loss / ga).backward()
            prev = (b["case_id"][0], tok_[:1].detach(), msk_[:1].detach())
            run["loss"].append(loss.item())
            run["lm"].append(o.lm_loss_plain.item())
            if o.aux_loss is not None:
                run["aux"].append(o.aux_loss.item())
                pl = list(o.aux_per_layer.values())
                run["a1"].append(pl[0].item())
                run["a2"].append(pl[-1].item())
            micro += 1
            if micro % ga:
                continue
            set_lr(step)
            mgpu.allreduce_grads(all_params, world)                      # no-op without torchrun
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == total:
                mean = mgpu.mean_over_ranks(run, device, world) if world > 1 else \
                    {k: (sum(v) / len(v) if v else float("nan")) for k, v in run.items()}
                peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
                sps = (time.time() - t_last) / (a.log_every if step % a.log_every == 0 else (step % a.log_every))
                t_last = time.time()
                print(f"step {step}/{total} ep {epoch} loss {mean['loss']:.4f} lm {mean['lm']:.4f} "
                      f"aux {mean['aux']:.4f} (L{a.aux_layers[0]} {mean['a1']:.4f} L{a.aux_layers[-1]} {mean['a2']:.4f}) "
                      f"con {mean['con']:.4f} gap {mean['gap']:.3f} viol {mean['viol']:.3f} "
                      f"lr {opt.param_groups[0]['lr']:.2e} {sps:.1f}s/step peak {peak:.1f}GB ",
                      flush=True)
                log.write(f"{step},{epoch},{mean['loss']:.5f},{mean['lm']:.5f},{mean['aux']:.5f},{mean['a1']:.5f},"
                          f"{mean['a2']:.5f},,,{opt.param_groups[0]['lr']:.3e},{time.time() - t0:.0f},{peak:.2f},"
                          f"{sps:.2f},{mean['con']:.5f},{mean['gap']:.4f},{mean['viol']:.4f}\n")
                log.flush()
                run = {k: [] for k in run}
            if a.ckpt_every and step % a.ckpt_every == 0 and step < total:
                if rank == 0:
                    tmp = out / "ckpt_tmp"
                    save(model, a, tmp, {"step": step, "epoch": epoch, "resumable": True})
                    torch.save({"step": step, "opt": opt.state_dict()}, tmp / "state.pt")
                    import shutil
                    if (out / "ckpt").exists():
                        shutil.rmtree(out / "ckpt")
                    tmp.rename(out / "ckpt")
                    print(f"[ckpt] step {step}", flush=True)
                mgpu.barrier(world)
            if a.save_every_steps and step % a.save_every_steps == 0:
                save(model, a, out / f"step_{step}", {"step": step, "epoch": epoch})
            if step >= total:
                break
        vl, va = evaluate(model, dl_va, device, amp, a.aux_weight, world)
        print(f"[epoch {epoch}] val lm {vl:.4f} val aux {va}", flush=True)
        log.write(f"{step},{epoch},,,,,,{vl:.5f},{'' if va is None else f'{va:.5f}'},,{time.time() - t0:.0f},,\n")
        log.flush()
        save(model, a, out / f"epoch{epoch}", {"step": step, "val_lm": vl, "val_aux": va})
        if vl < best:
            best = vl
            save(model, a, out / "best", {"step": step, "epoch": epoch, "val_lm": vl, "val_aux": va})
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device.type == "cuda" else 0
    save(model, a, out / "final", {"step": step, "epochs_run": epoch, "best_val_lm": best, "trainable": n_train,
                                   "peak_gb": peak,
                                   "sec": round(time.time() - t0)})
    print(f"done {out} peak {peak:.1f} GB", flush=True)
    mgpu.cleanup(world)


if __name__ == "__main__":
    main()
