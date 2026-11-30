#!/bin/bash
# Re-record both demo videos (CG 10k + Merlin). Run from anywhere.
set -e
cd "$(dirname "$0")/.."
PY=demo_video/.venv/bin/python
$PY -W ignore demo_video/record.py --data cases_cg --case EX_REDACTED \
  --confirm splenomegaly --reject fracture
$PY -W ignore demo_video/record.py --data cases --case AC421364e \
  --show abdominal_aortic_aneurysm,fracture,atherosclerosis \
  --confirm abdominal_aortic_aneurysm --reject osteopenia \
  --sub "abdominal_aortic_aneurysm=AI 機率 0.93；熱點落在腎下腹主動脈，自動量測主動脈最大徑 3.7 cm" \
  --sub "fracture=AI 機率 0.78；熱點位於 L1 椎體"
