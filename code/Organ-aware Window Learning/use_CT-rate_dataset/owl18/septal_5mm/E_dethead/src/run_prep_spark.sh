#!/bin/bash
cd $HOME/Desktop/Tony/CT-rate/owl18/septal_5mm/E_dethead
export E_O=$HOME/Desktop/Tony/CT-rate/owl18 E_A5=$HOME/Desktop/Tony/all5mm E_VOL_DIRS=$HOME/Desktop/Tony/all5mm/vol5_redo,$HOME/Desktop/Tony/all5mm/vol5_rerun,$HOME/Desktop/Tony/all5mm/vol5 E_MASK5=$HOME/Desktop/Tony/CT-rate/owl18/septal_5mm/E_dethead/work/masks5 E_LOCK= E_D3SRC=$HOME/Desktop/Tony/CT-rate/owl18/septal_5mm/E_dethead/d3src E_SPLIT=$HOME/Desktop/Tony/CT-rate/owl18/septal_5mm/E_dethead/work/split.csv
$HOME/Desktop/Tony/radar_env/bin/python src/e_prep.py --ids-file work/ids_spark.txt --workers 10 > logs/prep_spark.log 2>&1
echo EXIT >> logs/prep_spark.log
