#!/bin/bash
# pull small run files (csv / json / txt; no weights, no attention arrays) Spark -> local I2_MILv2/runs/<cfg>/, then attention audit json
L="/Users/tony.tu/Desktop/戴承智慧/VLM/code/Organ-aware Window Learning/use_CT-rate_dataset/owl18/mosaic_5mm/I2_MILv2"
for c in "$@"; do
  mkdir -p "$L/runs/$c"
  rsync -a --exclude '*.pt' --exclude '*.npy' sparks:Desktop/Tony/mosaic_5mm/I2_MILv2/runs/$c/ "$L/runs/$c/"
done
