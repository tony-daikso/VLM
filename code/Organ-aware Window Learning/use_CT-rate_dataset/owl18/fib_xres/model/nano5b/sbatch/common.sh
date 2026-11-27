# shared args for every fx_train.py call (sourced by the drivers)
D5=${FX_DIR5:-/work/u3254574/Tony/fib5/work/patches}
DT=${FX_DIRTHIN:-/work/u3254574/Tony/fib_xres/data/patches_thin}
ARGS="--root $W --dir5 $D5 --dirthin $DT --io_threads 12 --ahead 24"
for f in $W/src/fx_train.py $W/lists/cohort_full.csv $W/weights/resnet18-f37072fd.pth; do
  [ -f $f ] || { echo "PREFLIGHT missing $f"; exit 1; }
done
NT_=$(ls $DT | wc -l); N5=$(ls $D5 | wc -l)
if [ -z "$FX_PARTIAL_OK" ]; then          # full runs: pair list present and both caches complete
  [ -f $W/lists/ids_pair_ok.txt ] || { echo "PREFLIGHT missing ids_pair_ok.txt"; exit 1; }
  N=$(wc -l < $W/lists/ids_pair_ok.txt)
  echo "PREFLIGHT ids_pair_ok $N, thin files $NT_, 5mm files $N5"
  [ $NT_ -ge $N ] && [ $N5 -ge $N ] || { echo "PREFLIGHT: patch dirs incomplete"; exit 1; }
else
  echo "PREFLIGHT (partial ok, bench) thin files $NT_, 5mm files $N5"
  ARGS="$ARGS --ids $W/lists/ids_train_thin.txt"
fi
