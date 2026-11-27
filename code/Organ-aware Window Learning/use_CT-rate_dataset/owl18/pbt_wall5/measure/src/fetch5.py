"""pbt_wall5 measure input fetcher (Spark): raw CT-RATE volume from HuggingFace (ibrahimhamamci/CT-RATE, as ae5_prep did on Spark;
deleted by run5_crop.py after use) + TS lobe mask owl18/masks/<id>.nii.gz + airway_emb_5mm/seg5/<id>.b2 (+ seg_thin for qc ids)
pulled directly from CT-rate (cp to CT-rate /dev/shm under the shared owl18/hdd.lock, then streamed; airway_emb_5mm read-only).
Touches <stage>/READY_<id> when all inputs of a case are present; keeps at most --max-ready cases staged; <stage>/FEED_DONE at end.
Only train ids (official valid / test_locked never requested).
usage: python fetch5.py --stage DIR --ids LIST [--qc-ids LIST] [--skip-dirs d1,d2] [--threads 5] [--max-ready 24]"""
import argparse, os, subprocess, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CTR = "daikso@192.168.0.189"
O = "/media/daikso/Tony/CT-rate/owl18"


def ct_rel(v):
    sp, n, s, _ = v.split("_")
    assert sp == "train", v
    return f"dataset/train_fixed/{sp}_{n}/{sp}_{n}_{s}/{v}.nii.gz"


def pull_meta(ids, st, qc):
    q = " ".join(i for i in ids if i in qc)
    cmd = (f"set -e; D=/dev/shm/pw5fetch_$$; mkdir -p $D/masks $D/seg5 $D/seg_thin; "
           f"flock {O}/hdd.lock sh -c 'for i in {' '.join(ids)}; do cp {O}/masks/$i.nii.gz '$D'/masks/; "
           f"cp {O}/airway_emb_5mm/seg5/$i.b2 '$D'/seg5/; done; for i in {q}; do cp {O}/airway_emb_5mm/seg_thin/$i.b2 '$D'/seg_thin/; done'; "
           f"tar cf - -C $D . ; rm -rf $D")
    p1 = subprocess.Popen(["ssh", "-o", "BatchMode=yes", CTR, cmd], stdout=subprocess.PIPE)
    p2 = subprocess.run(["tar", "xf", "-", "-C", str(st)], stdin=p1.stdout)
    p1.wait()
    return p1.returncode == 0 and p2.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--qc-ids", default="")
    ap.add_argument("--skip-dirs", default=""); ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--max-ready", type=int, default=24)
    a = ap.parse_args()
    st = Path(a.stage)
    for d in ("raw", "masks", "seg5", "seg_thin"):
        (st / d).mkdir(parents=True, exist_ok=True)
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    assert all(i.startswith("train_") for i in ids)
    qc = {l.strip() for l in open(a.qc_ids) if l.strip()} if a.qc_ids else set()
    done = set()
    for d in [x for x in a.skip_dirs.split(",") if x]:
        if os.path.isdir(d):
            done |= {f[:-5] for f in os.listdir(d) if f.endswith(".json")}
    qcd = set()
    qd = st.parent / "work" / "feat_thinvs"
    if qd.is_dir():
        qcd = {f[:-5] for f in os.listdir(qd) if f.endswith(".json")}
    todo = [i for i in ids if i not in done or (i in qc and i not in qcd)]
    say = lambda m: print(f"[{time.strftime('%F %T')}] {m}", flush=True)
    say(f"fetch5: {len(todo)} to fetch ({len(ids)} listed, {len(done)} done)")
    from huggingface_hub import hf_hub_download

    def dl(v):
        for tr in range(4):
            try:
                hf_hub_download("ibrahimhamamci/CT-RATE", ct_rel(v), repo_type="dataset", local_dir=str(st / "raw"))
                return True
            except Exception as e:  # noqa: BLE001
                say(f"download retry {tr} {v} {repr(e)[:150]}")
                time.sleep(10)
        return False

    nready = lambda: sum(1 for f in os.listdir(st) if f.startswith("READY_"))
    ex = ThreadPoolExecutor(a.threads)
    B = 12
    t0, n = time.time(), 0
    for k in range(0, len(todo), B):
        batch = todo[k:k + B]
        while nready() + a.threads >= a.max_ready:
            time.sleep(5)
        futs = {v: ex.submit(dl, v) for v in batch}
        ok_meta = False
        for tr in range(3):
            if pull_meta(batch, st, qc):
                ok_meta = True; break
            time.sleep(10)
        if not ok_meta:
            say(f"meta pull failed for {batch}")
        for v, f in futs.items():
            good = f.result() and (st / "masks" / f"{v}.nii.gz").exists() and (st / "seg5" / f"{v}.b2").exists()
            if good:
                (st / f"READY_{v}").touch(); n += 1
            else:
                say(f"SKIP {v} (inputs incomplete)")
        say(f"{n}/{len(todo)} staged; {(time.time() - t0) / max(n, 1):.1f} s/case")
    (st / "FEED_DONE").touch()
    say("done")


if __name__ == "__main__":
    main()
