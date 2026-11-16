#!/bin/bash
set -e
export OWL_ROOT=$HOME/Desktop/Tony/VLM/ctrate_owl18_v61 OPT6_ROOT=$HOME/Desktop/Tony/VLM/ctrate_owl18_v61
P=~/miniconda3/envs/radar/bin/python
cd $OPT6_ROOT/opt6
$P retrain_v61.py stack
$P opt6.py avg --name ens3_mt11_w0 --runs mt11_w0,mt11_w0_s1,mt11_w0_s2
$P opt6.py avg --name ens3_mt11_age --runs mt11_age,mt11_age_s1,mt11_age_s2
$P opt6.py avg --name ens5_mt6_w0 --runs mt6_w0,mt6_w0_s1,mt6_w0_s2,mt6_w0_s3,mt6_w0_s4
$P opt6.py avg --name ens5_mt6_age --runs mt6_age,mt6_age_s1,mt6_age_s2,mt6_age_s3,mt6_age_s4
$P opt6.py avg --name ens8_mt_w0 --runs mt6_w0,mt6_w0_s1,mt6_w0_s2,mt6_w0_s3,mt6_w0_s4,mt11_w0,mt11_w0_s1,mt11_w0_s2
$P opt6.py avg --name ens8_mt_age --runs mt6_age,mt6_age_s1,mt6_age_s2,mt6_age_s3,mt6_age_s4,mt11_age,mt11_age_s1,mt11_age_s2
$P opt6.py final --choice $HOME/Desktop/Tony/VLM/ctrate_owl18/opt6/stack_eval/choice_v1.json --tag v61
echo FINISH_OK > logs/FINISH_V61.done
