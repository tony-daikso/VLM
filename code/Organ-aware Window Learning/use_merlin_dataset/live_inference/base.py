"""Stage 2 (3080): single-case mode of CGI/src/cg10k_run.py -> JOB/work/base/ (same layout + same functions, unchanged):
  nib.load -> patches.resample_ct (TS canonical + 3 mm) -> worker.seg_nnunet (TS --fast Dataset297)
  -> masks/<cid>.nii.gz -> patches.finalize (prep/<cid>.npz + patches/<cid>.json, 12 main units, organ_map_preB)
  -> extract.embed_case (5 windows -> emb/<wk>/<cid>.npz) -> extract_bones (17 bone units x 3 windows -> emb_bones/<wk>/)
The prep grid (3 mm canonical RAS) is what cam_live.py writes as the site's ct.nii.gz.
usage: python base.py JOB_DIR [--device cuda] [--threads 4]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_live import CGI, Job, gpu_lock, write_json  # noqa: E402

sys.path.insert(0, str(CGI / "src"))


class _Set:  # minimal stand-in for cg10k_run.CaseSet (only .inp/.out are used by process())
    def __init__(self, inp, out, wins, bwins):
        self.inp, self.out, self.wins, self.bwins = Path(inp), Path(out), wins, bwins


def run(job: Job, device="cuda", threads=4):
    import torch
    import yaml
    import cg10k_run as R
    from common import load_cfg, read_plans
    from encoder import NnUNetEncoder
    from extract import window_key
    from extract_bones import WINDOWS as BONE_WINDOWS
    from patches import label_lookup

    t0 = time.time()
    torch.set_num_threads(threads)
    cid = job.cid
    out = job.base
    cfg = load_cfg(CGI / "config_cg10k.yaml")
    cfg["device"] = device
    if device == "cpu":
        cfg["amp"] = False
    cfg_b = dict(cfg)
    cfg_b["organ_map"] = yaml.safe_load(open(CGI / "organ_map_bones.yaml"))
    torch.manual_seed(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    wins = [(window_key(n, w), w) for n, w in cfg["windows"].items()]
    bwins = [(window_key(n, cfg["windows"][n]), cfg["windows"][n]) for n in BONE_WINDOWS]
    for sub in ("masks", "prep", "patches"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for wk, _ in wins:
        (out / "emb" / wk).mkdir(parents=True, exist_ok=True)
    for wk, _ in bwins:
        (out / "emb_bones" / wk).mkdir(parents=True, exist_ok=True)
    inp = job.work / "base_in"
    inp.mkdir(exist_ok=True)
    link = inp / f"{cid}.nii.gz"
    if not link.exists():
        link.symlink_to(job.raw)
    (out / "ids.txt").write_text(cid + "\n")
    with gpu_lock():
        t = time.time()
        enc = NnUNetEncoder(cfg["ts_model_dir"], device=device)
        t_load = time.time() - t
        plans, lookup = read_plans(cfg), label_lookup(cfg)
        R.GPU_LOCK = None                       # we already hold the owl_live lock for the whole stage
        T, info = R.process(cfg, cfg_b, enc, plans, lookup, _Set(inp, out, wins, bwins), cid, device)
        del enc
    T = {k: round(v, 2) for k, v in T.items()}
    T["model_load"] = round(t_load, 2)
    write_json(out / "base_info.json", dict(cid=cid, timing=T, **info, total=round(time.time() - t0, 2)))
    job.timing("base_ts297_emb_bones", time.time() - t0, **T)
    print(f"base {cid} {time.time() - t0:.1f}s {T} main {info['n_main']}/12 bone {info['n_bone']}/17", flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    run(Job(a.job_dir), a.device, a.threads)


if __name__ == "__main__":
    main()
