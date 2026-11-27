#!/usr/bin/env python3
"""Fetch ORIGINAL thin CT-RATE dev volumes (dataset/train_fixed/*.nii.gz, byte-identical to CT-rate CTDATA; md5 spot-checked)
from HF ibrahimhamamci/CT-RATE, chunk by chunk (chunks/ids_XX.txt = the 2,384 sorted dev ids only), keeping at most
MAXAHEAD chunks staged and not yet consumed by run_thin.sh.  Writes stage/XX/manifest.csv + stage/XX.READY."""
import glob, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import hf_hub_download

R = os.path.expanduser("~/Desktop/Tony/holoct_thin")
MAXAHEAD = int(os.environ.get("MAXAHEAD", "2"))
NT = int(os.environ.get("NTHREADS", "6"))


def rel(v):
    sp, n, s, _ = v.split("_")
    return f"dataset/train_fixed/{sp}_{n}/{sp}_{n}_{s}/{v}.nii.gz"


def get(args):
    v, d = args
    for t in range(5):
        try:
            return hf_hub_download("ibrahimhamamci/CT-RATE", rel(v), repo_type="dataset", local_dir=d)
        except Exception as e:  # noqa: BLE001
            print(f"retry {v} {t}: {e!r}"[:300], flush=True); time.sleep(20 * (t + 1))
    raise RuntimeError(f"failed {v}")


for L in sorted(glob.glob(f"{R}/chunks/ids_*.txt")):
    k = os.path.basename(L)[4:-4]
    if os.path.exists(f"{R}/stage/{k}.CONSUMED") or os.path.exists(f"{R}/stage/{k}.READY"):
        continue
    while len(glob.glob(f"{R}/stage/*.READY")) >= MAXAHEAD:
        time.sleep(20)
    ids = [l.strip() for l in open(L) if l.strip()]
    assert all(v.startswith("train_") for v in ids)
    d = f"{R}/stage/{k}"
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    with ThreadPoolExecutor(NT) as ex:
        paths = list(ex.map(get, [(v, d) for v in ids]))
    gb = sum(os.path.getsize(p) for p in paths) / 2**30
    with open(f"{d}/manifest.csv", "w") as f:
        f.write("case_id,path\n")
        for v, p in zip(ids, paths):
            f.write(f"{v},{os.path.abspath(p)}\n")
    open(f"{R}/stage/{k}.READY", "w").close()
    print(f"{time.strftime('%T')} chunk {k} {len(paths)} files {gb:.1f} GB {time.time() - t0:.0f}s ({gb * 1024 / (time.time() - t0):.0f} MB/s)", flush=True)
print("FEEDER_DONE", time.ctime(), flush=True)
