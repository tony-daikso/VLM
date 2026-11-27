#!/bin/bash
# W arms: all CPU scoring (login node). Outputs logs/W/W_qa_{heldout,trained_types,trained_pairs}.{md,json}
W=/work/u3254574/Tony/VLM/OWL/report_gen/m4/token_route; PY=/work/u3254574/Tony/envs/m4tr/bin/python
cd $W/code_W; Q=$W/infer/qa; O=$W/logs/W
H() { echo "--ho $1=$Q/$2/heldout_val$3.jsonl"; }
$PY score_w.py --stats $W/data_Z/qa_build_stats.json \
  $(H Z1-cue Z1 "") $(H Z1-nc Z1 _nocue) $(H Z1-shufimg-nc Z1 _shufimg_nocue) $(H Z1-shufall Z1 _shufall) \
  $(H Z2-cue Z2 "") $(H Z2-nc Z2 _nocue) $(H Z2-shufimg-nc Z2 _shufimg_nocue) \
  $(H W1-cue W1 _orig) $(H W1-nc W1 _nocue) $(H W1-shufimg-nc W1 _shufimg_nocue) $(H W1-shufall W1 _shufall) \
  $(H W2-cue W2 _orig) $(H W2-nc W2 _nocue) $(H W2-shufimg-nc W2 _shufimg_nocue) $(H W2-shufall W2 _shufall) \
  --table "無 cue（W 的問答訓練格式）=Z1-nc,Z1-shufimg-nc,Z2-nc,Z2-shufimg-nc,W1-nc,W1-shufimg-nc,W2-nc,W2-shufimg-nc" \
  --table "有 cue（舊格式）=Z1-cue,Z1-shufall,Z2-cue,W1-cue,W1-shufall,W2-cue,W2-shufall" \
  --test W1-nc:W1-shufimg-nc --test W2-nc:W2-shufimg-nc --test W1-cue:W1-shufall --test W2-cue:W2-shufall \
  --test Z1-nc:Z1-shufimg-nc --test Z2-nc:Z2-shufimg-nc \
  $(for r in Z1 Z2 W1 W2; do echo "--presence $r-nc=$Q/$r/presence_val600_nocue.jsonl --presence $r-shufimg-nc=$Q/$r/presence_val600_shufimg_nocue.jsonl"; done) \
  $(for r in Z1 Z2 W1 W2; do echo "--ptest $r-nc:$r-shufimg-nc"; done) \
  --out $O/W_qa_heldout.md --json $O/W_qa_heldout.json > $O/score_heldout.log 2>&1; echo "heldout rc $?"
T() { echo "--arm $1=$Q/$2/trained_val600$3.jsonl"; }
$PY score_qa_checkB.py $(T W1-nc W1 _nocue) $(T W1-shufimg-nc W1 _shufimg_nocue) $(T W1-cue W1 _orig) $(T W1-shufall W1 _shufall) \
  $(T W2-nc W2 _nocue) $(T W2-shufimg-nc W2 _shufimg_nocue) $(T W2-cue W2 _orig) $(T W2-shufall W2 _shufall) \
  $(T Z1-nc Z1 _nocue) $(T Z1-shufimg-nc Z1 _shufimg_nocue) $(T Z1-cue Z1 "") $(T Z2-nc Z2 _nocue) $(T Z2-shufimg-nc Z2 _shufimg_nocue) $(T Z2-cue Z2 "") \
  --out $O/W_qa_trained_types.md --json $O/W_qa_trained_types.json > $O/score_trained.log 2>&1; echo "trained types rc $?"
P() { echo "--pair $1=$Q/$1/trained_val600_nocue.jsonl:$Q/$1/trained_val600_shufimg_nocue.jsonl"; }
$PY score_trained_w.py $(P Z1) $(P Z2) $(P W1) $(P W2) --out $O/W_qa_trained_pairs.md --json $O/W_qa_trained_pairs.json > $O/score_pairs.log 2>&1; echo "pairs rc $?"
