#!/bin/bash
#SBATCH -p p01
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J fm_expand_B
#SBATCH -o /mnt/shared/p01/Tony/fm_cache/_logs/expand_B_%j.log
# 階段 B：備份 -> 安裝暫存重掃表 -> 正式重掃（含 panorama、luna25）-> luna25 小規模驗證 -> 寫 chain_datasets.txt
R=/mnt/shared/p01/Tony/foundation_model
export PYTHONPATH=$R:$R/_pylib OMP_NUM_THREADS=1
P=/mnt/shared/p01/Tony/envs/ctft/bin/python
I=/mnt/shared/p01/Tony/fm_index
CR=/mnt/shared/p01/Tony/fm_cache
D=$(date +%Y%m%d_%H%M)
cd $R
mkdir -p $I/_bak_rescan_$D
cp -p $I/ALL.parquet $I/ALL.parquet.bak_$D
cp -p $I/dup_candidates.parquet $I/summary.md $I/_bak_rescan_$D/
for n in flare_task4 flare_task2 flare_pancancer cancerverse panorama; do
  cp -p $I/$n.parquet $I/$n.qc.json $I/$n.hu.tsv $I/_bak_rescan_$D/ 2>/dev/null
done
# 安裝重掃結果：僅在筆數變動或新資料集時覆蓋
for n in flare_task4 flare_task2 flare_pancancer cancerverse; do
  if [ -f /mnt/shared/p01/Tony/fm_index_stage2/$n.parquet ]; then
    a=$($P -I -c "import pandas as pd;print(len(pd.read_parquet('/mnt/shared/p01/Tony/fm_index_stage2/$n.parquet')))")
    b=$($P -I -c "import pandas as pd;print(len(pd.read_parquet('$I/$n.parquet')))")
    echo "$n old=$b new=$a"
    if [ "$a" != "$b" ]; then cp -p /mnt/shared/p01/Tony/fm_index_stage2/$n.* $I/; fi
  fi
done
cp -p /mnt/shared/p01/Tony/fm_index_stage/panorama.* $I/
U=/mnt/shared/p01/Tony/public_ct/LUNA25/extracted/_UNZIP_DONE
LUNA=0
if [ -f $U ]; then
  # luna25 先單獨掃（避免 ALL 以外的副作用），再正式合併
  $P -u scripts/build_manifest.py --datasets all --out $I --workers 16 --hu-sample 100 --resume
  S=$CR/../fm_cache_sample/luna25_val; rm -rf $S/_smoke
  $P -u scripts/build_cache.py --datasets luna25 --cache-root $S --index $I/ALL.parquet --workers 16 --sample-per-dataset 40 --resume
  ND=$(grep -c . $S/luna25/_done.tsv 2>/dev/null || echo 1); NF=$(grep -c . $S/luna25/_failed.tsv 2>/dev/null || echo 0)
  echo "luna25 val done=$((ND-1)) failed=$((NF>0?NF-1:0))"
  [ $((ND-1)) -ge 30 ] && LUNA=1
else
  echo "luna25 NOT extracted yet; manifest without luna25"
  $P -u scripts/build_manifest.py --datasets all --out $I --workers 16 --hu-sample 100 --resume
fi
echo "luna25_ok=$LUNA"
DS=$($P -I -c "
import pandas as pd
d=pd.read_parquet('$I/ALL.parquet',columns=['dataset'])
s=sorted(d.dataset.unique())
if $LUNA==0 and 'luna25' in s: s.remove('luna25')
print(','.join(s))")
echo "$DS" > $CR/_logs/chain_datasets.txt
echo B done
