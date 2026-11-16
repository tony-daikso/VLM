import pandas as pd, glob, os
OF = "/home/advantech/Desktop/Tony/VLM/OWL/mw_exp/outputs_final/"
M = pd.read_csv("missing_cells.csv")
def cov(fd, files):
    m = M[M.disease == fd]; tr = set(m[m.split == "train"].study_id); va = set(m[m.split == "val"].study_id)
    for f in files:
        x = pd.read_csv(f, usecols=["study_id"]); ids = set(x.study_id)
        print(f"  {fd} {f.replace(OF,'')}: n={len(x)} tr {len(tr & ids)}/{len(tr)} val {len(va & ids)}/{len(va)}")
G = OF + "gallstones_improve/"
cov("gallstones", sorted(glob.glob(G + "gs3b/*.csv")) + sorted(glob.glob(G + "gs5/*.csv")) + [G + "gs1_feat3mm.csv", OF + "analysis_gallstones/hu_a6.csv", OF + "analysis_gallstones/hu_ct.csv", OF + "analysis_absent_gb/feat_a6.csv", OF + "analysis_absent_gb/feat_ct.csv"])
cov("osteopenia", [OF + "analysis_osteopenia/bundle_trval.csv", OF + "integrated_best/scores/osteopenia_oof.csv", OF + "integrated_best/scores/osteopenia_val.csv"])
cov("appendicitis", [OF + "appendicitis_split/labels_trval_split.csv", OF + "analysis_appendicitis/hu_a6.csv", OF + "analysis_appendicitis/hu_ct.csv"])
cov("atherosclerosis", [OF + "region_units/atherosclerosis/hu_feats.csv"])
