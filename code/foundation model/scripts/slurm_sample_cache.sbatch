#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J fm_cache_sample
#SBATCH -o /mnt/shared/p01/Tony/foundation_model/_bench/sample_%j.log
# 容量估算用：每資料集分層抽 12 個體積做完整前處理與寫入（樣本放 fm_cache_sample，不是正式 fm_cache）
source /etc/profile 2>/dev/null; module load slurm/slurm/26.05 2>/dev/null
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib
S=/mnt/shared/p01/Tony/fm_cache_sample
P=/mnt/shared/p01/Tony/envs/ctft/bin/python
rm -rf $S/_smoke
$P -u $R/scripts/build_cache.py --datasets all --cache-root $S --index /mnt/shared/p01/Tony/fm_index/ALL.parquet \
   --workers 16 --sample-per-dataset 12 --resume
# 順便量 tar.gz 串流解壓吞吐（讀前 1.5 GB 解壓資料）
$P - <<'PY'
import time, tarfile, gzip, glob
for pat in ("/mnt/shared/p01/Tony/AbdomenAtlas3Mini/image_only/*.tar.gz", "/mnt/shared/p01/Tony/PanTS/*.tar.gz"):
    fs = sorted(glob.glob(pat))
    if not fs: print("no tar", pat); continue
    t0=time.time(); n=0
    with open(fs[0],"rb",buffering=1<<20) as raw:
        gz=gzip.GzipFile(fileobj=raw,mode="rb")
        while n < 1.5e9:
            b=gz.read(1<<24)
            if not b: break
            n+=len(b)
    print("gz_stream", fs[0], round(n/1e6/(time.time()-t0),1), "MB/s decompressed")
PY
