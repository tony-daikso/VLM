#!/bin/bash
# Mac-side relay of control only (no data stored on Mac): wait DONE markers -> merge jsonl on CT-rate -> retry missing -> d_stack.
SP=Desktop/Tony/mosaic_5mm/D_full_stack; DC=/media/daikso/Tony/CT-rate/owl18/mosaic_5mm/D_full_stack
until ssh sparks "test -f $SP/work/DONE_full_spark && test -f $SP/work/DONE_relay"; do sleep 300; done
echo "markers $(date)"
xfer() { for f in feat_full_spark.jsonl feat_full_relay.jsonl; do ssh sparks "cat $SP/work/$f" | ssh CT-rate "cat > $DC/work/$f"; done; }
count() { ssh CT-rate "cd $DC && ~/miniconda3/envs/radar/bin/python - <<'PY'
import json,glob
ids=[l.strip() for l in open('/media/daikso/Tony/CT-rate/owl18/all5mm/lists/ids_all.txt') if l.strip()]
ok=set(); err=set()
for f in glob.glob('work/feat_full_*.jsonl'):
    if f.endswith('_seed.jsonl'): continue
    for l in open(f):
        d=json.loads(l); (err if 'error' in d else ok).add(d['volume'])
miss=[i for i in ids if i not in ok]
open('work/ids_missing.txt','w').write(''.join(i+'\n' for i in miss))
print('unique_ok',len(ok),'of',len(ids),'missing',len(miss),'error_rows_ids',len(err-ok))
PY"; }
xfer; count
n=$(ssh CT-rate "grep -c . $DC/work/ids_missing.txt")
if [ "$n" -gt 0 ]; then
  ssh CT-rate "cat $DC/work/ids_missing.txt" | ssh sparks "cat > $SP/work/ids_retry_full.txt; bash $SP/src/retry_missing.sh"
  xfer; count
fi
ssh CT-rate "cd $DC && rm -f logs/d_stack.log && setsid nohup bash -c 'OMP_NUM_THREADS=2 nice -n 10 ~/miniconda3/envs/radar/bin/python -B src/d_stack.py --nboot 1000 > logs/d_stack.log 2>&1; echo rc=\$? >> logs/d_stack.log' > /dev/null 2>&1 < /dev/null &"
until ssh CT-rate "grep -q '^rc=' $DC/logs/d_stack.log 2>/dev/null"; do sleep 120; done
ssh CT-rate "grep -E 'lineage|missing|best|rc=|Error|assert' $DC/logs/d_stack.log | cut -c1-600"
echo "chain end $(date)"
