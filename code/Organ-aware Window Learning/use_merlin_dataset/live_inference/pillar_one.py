"""Pillar-0 (AbdomenCT) features for one job = use_merlin_dataset/pillar/extract.py per-case path, unchanged functions
(pillar/pillar_common.prep_case -> load_model -> extract.gpu_case -> extract.save_case), mask = this job's TS297 mask
(the Merlin extraction used the same TS --fast masks). Runs in /media/daikso/Tony/envs/pillar (torch for Pillar-0);
peak about 6.8 GB VRAM -> holds the owl_live GPU flock. Output JOB/work/pillar/feats/<cid>.npz (vec64/vec16/w64/w16 for the
A+ report cues). usage: /media/daikso/Tony/envs/pillar/bin/python pillar_one.py JOB_DIR"""
import fcntl
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pillar"))
import extract as X  # noqa: E402
import pillar_common as pc  # noqa: E402

job = Path(sys.argv[1]).resolve()
meta = json.loads((job / "work/meta.json").read_text())
cid = meta["cid"]
out = job / "work/pillar"
if (out / "feats" / f"{cid}.npz").exists():
    sys.exit(0)
t0 = time.time()
item = pc.prep_case(cid, str(job / "work/raw.nii.gz"), str(job / "work/base/masks" / f"{cid}.nii.gz"))
t1 = time.time()
fd = os.open("/media/daikso/Tony/owl_live/gpu.lock", os.O_CREAT | os.O_RDWR)
fcntl.flock(fd, fcntl.LOCK_EX)
try:
    visual, _miss, _unexp = pc.load_model("cuda")
    t2 = time.time()
    res = X.gpu_case(visual, item)
finally:
    import torch
    torch.cuda.empty_cache()
    fcntl.flock(fd, fcntl.LOCK_UN)
X.save_case(out, item, res, "live", extra_meta={"job": job.name})
T = dict(prep=round(t1 - t0, 2), model_load=round(t2 - t1, 2), gpu=round(res["t_gpu"], 2), total=round(time.time() - t0, 2))
with open(job / "work/timing.jsonl", "a") as f:
    f.write(json.dumps(dict(step="pillar", seconds=T["total"], **T)) + "\n")
print("pillar", cid, T, flush=True)
