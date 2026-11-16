#!/bin/bash
# cg10k_nc sandbox, after all nc inputs exist: import -> GS6/gs unit -> heads -> tier A -> tier B -> biliary -> gallstones
# -> osteopenia v15 -> fracture members/stack -> final infer_best (main + "delay" = nc).  Same scripts/commands as the
# cg10k_best runs (b_driver*.sh, b_delay.sh, a6_gs.sh, frac_*.sh), CG rows never trained on.  Logs: refit/*.log
cd ~/Desktop/Tony/VLM/OWL/cg10k_nc; B=$PWD; P=~/miniconda3/envs/radar/bin/python; CT=daikso@192.168.0.189; CG=/media/daikso/CTDATA/cg10k
MW=~/Desktop/Tony/VLM/OWL/mw_exp; OF=$MW/outputs_final; RS=$OF/region_units
TS=~/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres
mkdir -p refit; L=refit; st(){ echo "$(date +%T) $*"; }
# (11-07) A6000 rebooted at 13:01 and 13:16, both ~12 min into the fully parallel heads + 4 fracture chains + probes
# phase (53 GB RAM, other jobs on the box). Resume from step 3 with the SAME commands, only scheduled with less
# overlap: heads (3 CPU chains) + unit probes, then fracture chains 2 at a time, then stacks / ens / final.
( while :; do echo "$(date +%T) $(free -m | awk '/Mem:/{print "used",$3,"avail",$7}') $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"; sync; sleep 30; done ) >> refit/mem.log 2>&1 &
MEMLOG=$!
st "resume2 after reboot at step 3"
# ---- 3. tier-A heads (cg_heads.py, cg_gs.py heads) on CPU, three chains in parallel
st "heads"
$P cg_heads.py prep > $L/heads_prep.log 2>&1
$P cg_heads.py prep_extra biliary >> $L/heads_prep.log 2>&1
( $P cg_heads.py run hs hs_cd sp ag ath aaa > $L/heads_run1.log 2>&1 ) &
( $P cg_heads.py run hn fa ap asc sbo op > $L/heads_run2.log 2>&1 ) &
( $P cg_heads.py run bd > $L/heads_run_bd.log 2>&1; $P cg_gs.py heads > gs/heads_driver.log 2>&1 ) &
# ---- tier-B unit probes (GPU) while the CPU heads run
st "unit probes"
for c in hn fa asc ath gs; do s=ru_probe.py; [ $c = ath ] || [ $c = gs ] && s=nu_probe.py
  $P cg_bprobe.py prep $c bemb/$c/main bemb/$c/delay > $L/bprobe_${c}_prep.log 2>&1 && $P cg_bprobe.py run $c $RS/scripts/$s --device cuda --vram-gb 8 > $L/bprobe_$c.log 2>&1; done
for c in frp frpp; do $P cg_bprobe.py prep $c bemb/frp/main bemb/frp/delay > $L/bprobe_${c}_prep.log 2>&1 && $P cg_bprobe.py run $c $RS/scripts/no_probe.py --device cuda --vram-gb 8 > $L/bprobe_$c.log 2>&1; done
$P cg_brlq.py bemb/rlq/main bemb/rlq/delay > $L/brlq.log 2>&1
$P cg_biliary.py bd5 bemb/bd5/main bemb/bd5/delay > $L/bbd5.log 2>&1
st "wait heads"
until [ -f heads/R/analysis_biliary/scores_val_descriptive.csv ] && grep -q "exit" $L/heads_run1.log && [ $(grep -c exit $L/heads_run1.log) -ge 6 ] && [ $(grep -c exit $L/heads_run2.log) -ge 6 ] && grep -q "exit" gs/heads_driver.log; do sleep 60; done
$P cg_heads.py check > $L/heads_check.txt 2>&1
# ---- fracture members (moved after the heads, max 2 chains at once; same commands)
st "fracture members"
$P cg_frac.py prep > $L/frac_prep.log 2>&1
( for s in 0 1 2 3 4 5 6 7 8 9; do $P cg_frac.py e3late $s; done; echo E3LATE10_DONE ) > frac/logs/chain_e3.log 2>&1 & f1=$!
( for vs in "hn_b2 0" "hn_b2 1" "lv1 0" "lv1 1" "age_full 0" "age_full 1" "hn_m3 0" "r18 0" "r18 1"; do $P cg_frac.py expI $vs; done; echo EXPI_DONE ) > frac/logs/chain_expI.log 2>&1 & f2=$!
wait $f1 $f2
( for s in 0 1 2 3 4 5 6 7 8 9; do $P cg_frac.py v15 $s; done; echo V15_DONE ) > frac/logs/chain_v15.log 2>&1 & f3=$!
( for s in 0 1 2 3 4; do $P cg_frac.py L $s; done; echo L_DONE ) > frac/logs/chain_L.log 2>&1 & f4=$!
wait $f3 $f4
# ---- tier A + B stacks
st "tier A"
$P infer_best.py run main delay > $L/infer_A.log 2>&1
for S in main delay; do pre=""; [ $S = delay ] && pre=D_
  CG_PREFIX=$pre $P bstack_apply.py hydronephrosis hydronephrosis "REF＋全部單元頭" hn best/$S/hydronephrosis_heads.csv feat/$S/hydronephrosis_hu.csv > $L/bstack_hn_$S.log 2>&1
  CG_PREFIX=$pre $P bstack_apply.py free_air free_air "REF＋全部單元頭" fa best/$S/free_air_heads.csv feat/$S/free_air_air.csv > $L/bstack_fa_$S.log 2>&1
  CG_PREFIX=$pre $P bstack_apply.py ascites ascites "REF＋U_org" asc best/$S/ascites_heads.csv feat/$S/ascites_hu.csv > $L/bstack_asc_$S.log 2>&1
  CG_PREFIX=$pre $P bstack_apply.py atherosclerosis atherosclerosis "REF＋全部單元頭＋HU" ath best/$S/atherosclerosis_heads.csv feat/$S/atherosclerosis_hu.csv $RS/atherosclerosis/hu_feats.csv bemb/ath_hufeat_$S.csv > $L/bstack_ath_$S.log 2>&1
  $P cg_biliary.py stack $S > $L/bbd_stack_$S.log 2>&1
done
st "gallstones"
$P cg_gs.py g3b > gs/g3b_driver.log 2>&1; $P cg_gs.py gbx > gs/gbx_driver.log 2>&1
$P cg_gs.py stack main > gs/stack_main.log 2>&1; $P cg_gs.py stack delay > gs/stack_delay.log 2>&1
st "osteopenia v15"
$P cg_osteo_v15.py run > osteo_v15/driver.log 2>&1
st "wait fracture members"
until grep -q E3LATE10_DONE frac/logs/chain_e3.log && grep -q EXPI_DONE frac/logs/chain_expI.log && grep -q V15_DONE frac/logs/chain_v15.log && grep -q L_DONE frac/logs/chain_L.log; do sleep 60; done
$P cg_frac.py ens > frac/logs/ens.log 2>&1; $P cg_frac.py stack > frac/logs/stack.log 2>&1
st "final"
$P infer_best.py run main delay > $L/infer_final.log 2>&1
kill $MEMLOG 2>/dev/null
echo NC_REFIT_DONE
