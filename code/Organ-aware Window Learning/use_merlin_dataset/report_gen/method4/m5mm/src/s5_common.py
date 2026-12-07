"""S5 shared helpers (Merlin 5 mm redo, T1 unified head).  Train/val only: every reader goes through the whitelist
(lists/ids_trval.txt + lists/split_trval.csv) and asserts split in {train,val}; the test split is never opened.
Old thin features / token_route/features / runs/W1 are NOT touched; the only old-path input is the text-derived label file
(`--labels`, default token_route/data_Z/labels_d14_trval.jsonl = labels_disease14 train+val rows, no image dependence)."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

M5 = Path(os.environ.get("M5_ROOT", "/mnt/home/tony.tu/Tony/merlin_m4"))
D14 = ["hepatic_steatosis", "surgically_absent_gallbladder", "splenomegaly", "hydronephrosis", "abdominal_aortic_aneurysm",
       "atherosclerosis", "osteopenia", "bowel_obstruction", "appendicitis", "ascites", "free_air", "gallstones",
       "biliary_ductal_dilation", "fracture"]
ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除術後", "splenomegaly": "脾腫大",
      "hydronephrosis": "腎水腫", "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化",
      "osteopenia": "骨質減少", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
      "free_air": "腹腔游離氣體", "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "fracture": "骨折"}
OWL_POS, OWL_NEG = {"yes", "probably_yes"}, {"no", "probably_no", "not_mentioned"}   # same as m4_common.owl_binary (definition A)
D = 448


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def whitelist(root=M5):
    """-> (ids list, {id: split}).  Only train/val ever enter; anything else is a hard error."""
    root = Path(root)
    ids = [l.strip() for l in open(root / "lists/ids_trval.txt") if l.strip()]
    sp = {r["study_id"]: r["split"] for r in csv.DictReader(open(root / "lists/split_trval.csv"))}
    bad = {v for v in sp.values()} - {"train", "val"}
    assert not bad, f"split_trval.csv contains {bad}: test must never be listed"
    assert all(i in sp for i in ids)
    return ids, sp


def build_blocks(meta):
    """meta = DataFrame(feat5/token_meta.csv).  -> list of (block_name, [(slot_name, token_idx ndarray)]).
    A slot = one 448-d vector = masked mean over the listed tokens.
      o_<unit>     organ3 unit: 5 windows (mean tokens)
      b_all/b_lum/b_ribs  bone3 (all 17 / L1-L5 / ribs_left+right): 3 windows x {mean,max}
      r_all        rib3, all 18 units: 3 windows x {mean,max}
      u_<group>    region-unit group (K,R collapsed): W windows x {mean,max}"""
    blocks = []
    g = meta.group.values; u = meta.unit.values; w = meta.window.values; p = meta.pool.values
    for unit in meta[meta.group == "organ3"].unit.unique():
        slots = [(f"{wn}", np.where((g == "organ3") & (u == unit) & (w == wn))[0]) for wn in meta[(meta.group == "organ3") & (meta.unit == unit)].window.unique()]
        blocks.append((f"o_{unit}", slots))
    def agg(name, grp, units):
        sel = (g == grp) if units is None else ((g == grp) & np.isin(u, units))
        slots = []
        for wn in meta[meta.group == grp].window.unique():
            for pl in ("mean", "max"):
                idx = np.where(sel & (w == wn) & (p == pl))[0]
                if len(idx):
                    slots.append((f"{wn}|{pl}", idx))
        blocks.append((name, slots))
    agg("b_all", "bone3", None)
    agg("b_lum", "bone3", ["L1", "L2", "L3", "L4", "L5"])
    agg("b_ribs", "bone3", ["ribs_left", "ribs_right"])
    agg("r_all", "rib3", None)
    for grp in [x for x in meta.group.unique() if x.startswith("ru_")]:
        agg("u_" + grp[3:], grp, None)
    return blocks


def block_layout(blocks):
    """-> {block: (slot_start, n_slots)} in the global slot order."""
    out, s = {}, 0
    for name, slots in blocks:
        out[name] = (s, len(slots)); s += len(slots)
    return out, s


# default per-disease head spec (T1).  tokens = feature blocks; measure = (csv under feat5/, [columns] or regex string).
# Conservative, anatomy-driven; override with --spec spec.json (same structure).  Fracture is D4 (open): default = bone/rib/pelvis MIL-free pooled LR.
SPEC = {
    "hepatic_steatosis": {"blocks": ["o_liver", "o_spleen"], "measure": [("bd_hu.csv", ["liver_hu", "spleen_hu", "liver_hu_sd", "liv_low_frac"])], "diff": [["liver_hu", "spleen_hu"]]},
    "surgically_absent_gallbladder": {"blocks": ["o_gallbladder", "o_liver", "u_gallstones"], "measure": [("bd_hu.csv", ["gb_vox"])]},
    "splenomegaly": {"blocks": ["o_spleen"], "measure": [("sp_geom.csv", ["sp_ml", "sp_cc_cm", "sp_cc_main_cm", "sp_pc1_cm", "sp_ap_cm", "sp_tr_cm", "ts_sp_ml"])]},
    "hydronephrosis": {"blocks": ["o_kidney_left", "o_kidney_right", "u_hydronephrosis"], "measure": []},
    "abdominal_aortic_aneurysm": {"blocks": ["o_aorta", "u_atherosclerosis"], "measure": [("aaa_geom.csv", ["all_eq_max", "all_eq_rmax", "infra_eq_max", "infra_eq_rmax", "abd_eq_max", "abd_eq_rmax", "abd_minor_rmax", "abd_major_rmax"])]},
    "atherosclerosis": {"blocks": ["o_aorta", "u_atherosclerosis"], "measure": [("hu_feats.csv", "^nh_")]},
    "osteopenia": {"blocks": ["o_lumbar_spine", "b_lum"], "measure": []},
    "bowel_obstruction": {"blocks": ["o_small_bowel", "o_colon", "u_bowel"], "measure": []},
    "appendicitis": {"blocks": ["o_colon", "u_rlq"], "measure": []},
    "ascites": {"blocks": ["o_liver", "o_spleen", "u_ascites"], "measure": []},
    "free_air": {"blocks": ["o_small_bowel", "o_colon", "o_stomach", "u_free_air"], "measure": []},
    "gallstones": {"blocks": ["o_gallbladder", "u_gallstones"], "measure": []},
    "biliary_ductal_dilation": {"blocks": ["o_liver", "o_pancreas", "o_gallbladder", "u_bile_duct"], "measure": [("bd_hu.csv", "^(hil_|porta_|panc_|duod_|liver_hu$|pv_hu$)")]},
    "fracture": {"blocks": ["o_lumbar_spine", "b_all", "b_ribs", "r_all", "u_pelvis_fx"], "measure": []},
}
