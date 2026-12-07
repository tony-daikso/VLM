"""Token route (arms X1 / X2 / X3, 2026-11-24): the anatomical units of the OWL tokens.

5 MM REDO (2026-11-30, m5mm): vert15 / rib15 token groups are gone, so the layout is 914 tokens (organ3 60 + bone3 102 + rib3 108 +
region units 644). Differences to the 1,082-token file: vert_<L> members = [bone3/<L>] only, rib_<side>_<n> members = [rib3/...] only.
Unit count (60), image tokens (n_img = 140) and q=3 units (20) are unchanged. This file is the single canonical copy; it is the Y2/Z/W
superset (variant_of / apply_variant / load_layout) so it can replace every code_*/tr_units.py (see install_overrides.sh).

Every OWL token (features/token_meta.csv, m5mm/DESIGN.md 1.2) belongs to exactly one unit below. Each unit is pooled by its own
learned queries (tr_model.UnitTokenizer) into Q tokens, and the prompt shows "<unit label>: <Q image placeholders>" per
unit (tr_data.render_image_block), so the LLM sees which anatomy every image token comes from.

Region-crop indices (checked in the mw_exp crop scripts / crops_info.jsonl, 2026-11-09; m4_common.LR_PAIRS comment):
  ru_hydronephrosis k0 right, k1 left; ru_atherosclerosis k0 infrarenal, k1 bifurcation, k2 right CIA, k3 left CIA;
  ru_pelvis_fx k0 right acetabulum, k1 left acetabulum, k2 pubic, k3 sacrum; ru_ascites k0 Morison, k1 perisplenic,
  k2 pelvic; ru_free_air k0 subdiaphragmatic, k1 anterior abdomen; ru_bowel k0 antrum, k1 duodenum.

Aux labels (arm X2 / X3) are GENERIC per-unit "abnormal" labels, never an attribute:
  "unit"  : from unit_labels/ (build_unit_labels.py) -- per-kidney hydronephrosis, per-vertebra (T8-L5) fracture
  "case"  : the case's report status of a disease mapped to the unit (pos 1 / neg 0 / else masked)
Held-out attributes (no direct supervision anywhere): ascites hemorrhagic, appendicitis perforation, bile-duct
dilation site, fracture site, bowel-obstruction type. The unit_labels rows that encode bowel-obstruction type
(SBO/LBO -> small bowel / colon) and rib / sacrum fracture sites are NOT used: bowel and non-vertebral bone units get
the case-level label instead (see AUX below).
"""
from __future__ import annotations

LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
RIBS = ["1_4", "5", "6", "7", "8", "9", "10", "11", "12"]


def _rib_label(side, n):
    return f"{side} ribs 1-4" if n == "1_4" else f"{side} rib {n}"


# (unit key, prompt label, [(token group, token unit)], {disease: "unit" | "case"})
UNITS = [
    ("liver", "liver", [("organ3", "liver")], {"hepatic_steatosis": "case"}),
    ("hilum", "hepatic hilum and bile ducts", [("ru_bile_duct", "k0")], {"biliary_ductal_dilation": "case"}),
    ("gallbladder", "gallbladder", [("organ3", "gallbladder"), ("ru_gallstones", "k0")],
     {"surgically_absent_gallbladder": "case", "gallstones": "case"}),
    ("pancreas", "pancreas", [("organ3", "pancreas")], {}),
    ("spleen", "spleen", [("organ3", "spleen")], {"splenomegaly": "case"}),
    ("kidney_right", "right kidney", [("organ3", "kidney_right"), ("ru_hydronephrosis", "k0")],
     {"hydronephrosis": "unit"}),
    ("kidney_left", "left kidney", [("organ3", "kidney_left"), ("ru_hydronephrosis", "k1")],
     {"hydronephrosis": "unit"}),
    ("adrenal", "adrenal glands", [("organ3", "adrenal")], {}),
    ("stomach", "stomach", [("organ3", "stomach"), ("ru_bowel", "k0")], {}),
    ("duodenum", "duodenum", [("ru_bowel", "k1")], {"bowel_obstruction": "case"}),
    ("small_bowel", "small bowel", [("organ3", "small_bowel")], {"bowel_obstruction": "case"}),
    ("colon", "colon", [("organ3", "colon")], {"bowel_obstruction": "case"}),
    ("rlq", "right lower quadrant and appendix", [("ru_rlq", "k0")], {"appendicitis": "case"}),
    ("morison", "hepatorenal recess", [("ru_ascites", "k0")], {"ascites": "case"}),
    ("perisplenic", "perisplenic space", [("ru_ascites", "k1")], {"ascites": "case"}),
    ("pelvic_recess", "pelvic cul-de-sac", [("ru_ascites", "k2")], {"ascites": "case"}),
    ("subdiaphragm", "subdiaphragmatic space", [("ru_free_air", "k0")], {"free_air": "case"}),
    ("ant_abdomen", "anterior abdomen", [("ru_free_air", "k1")], {"free_air": "case"}),
    ("aorta", "abdominal aorta", [("organ3", "aorta")],
     {"abdominal_aortic_aneurysm": "case", "atherosclerosis": "case"}),
    ("aorta_infrarenal", "infrarenal aortic wall", [("ru_atherosclerosis", "k0")],
     {"abdominal_aortic_aneurysm": "case", "atherosclerosis": "case"}),
    ("aorta_bifurcation", "aortic bifurcation", [("ru_atherosclerosis", "k1")],
     {"abdominal_aortic_aneurysm": "case", "atherosclerosis": "case"}),
    ("cia_right", "right common iliac artery", [("ru_atherosclerosis", "k2")], {"atherosclerosis": "case"}),
    ("cia_left", "left common iliac artery", [("ru_atherosclerosis", "k3")], {"atherosclerosis": "case"}),
    ("lumbar_spine", "lumbar spine", [("organ3", "lumbar_spine")], {"osteopenia": "case"}),
] + [
    (f"vert_{lv}", f"{lv} vertebra", [("bone3", lv)], {"fracture": "unit", "osteopenia": "case"})
    for lv in LEVELS
] + [
    ("sacrum", "sacrum", [("bone3", "sacrum"), ("ru_pelvis_fx", "k3")], {"fracture": "case_bone"}),
    ("hip_right", "right hip", [("bone3", "hip_right"), ("ru_pelvis_fx", "k0")], {"fracture": "case_bone"}),
    ("hip_left", "left hip", [("bone3", "hip_left"), ("ru_pelvis_fx", "k1")], {"fracture": "case_bone"}),
    ("pubic", "pubic rami", [("ru_pelvis_fx", "k2")], {"fracture": "case_bone"}),
    ("femur_right", "right femur", [("bone3", "femur_right")], {"fracture": "case_bone"}),
    ("femur_left", "left femur", [("bone3", "femur_left")], {"fracture": "case_bone"}),
] + [
    u for side in ("right", "left") for u in (
        [(f"ribs_{side}", f"{side} ribs overall", [("bone3", f"ribs_{side}")], {"fracture": "case_bone"})] +
        [(f"rib_{side}_{n}", _rib_label(side, n), [("rib3", f"rib_{side}_{n}")],
          {"fracture": "case_bone"}) for n in RIBS])
]
# "case_bone": fracture of a non-vertebral bone unit. Default (--aux-fx-other case) = the case-level fracture label
# (the approved design: "whether the case is positive for a disease mapped to that organ"); --aux-fx-other neg keeps
# only fracture-negative cases (0) and masks positive ones; off drops it. Never the report's fracture site.


def n_queries(n_tok, q_small=2, q_large=3, large_from=20):
    """learned queries per unit: units with >= large_from input tokens (region crops) get q_large, others q_small."""
    return q_large if n_tok >= large_from else q_small


def build_layout(meta_rows, q_small=2, q_large=3, large_from=20):
    """meta_rows: token_meta.csv rows (original order, 914). Returns a dict:
      order  : original token indices in unit order (the npz written by build_tr_data.py is tok[order])
      units  : [{key, label, members, start, end (in unit order), n_tok, q, aux}]
      n_img  : total image tokens (sum of q)
    Asserts that every token is in exactly one unit."""
    by = {}
    for r in meta_rows:
        by.setdefault((r["group"], r["unit"]), []).append(int(r["tok"]))
    order, units, used = [], [], set()
    for key, label, members, aux in UNITS:
        idx = []
        for m in members:
            if m not in by:
                raise SystemExit(f"unit {key}: token group {m} not in token_meta")
            idx += by[m]
            used.add(m)
        q = n_queries(len(idx), q_small, q_large, large_from)
        units.append({"key": key, "label": label, "members": ["/".join(m) for m in members], "start": len(order),
                      "end": len(order) + len(idx), "n_tok": len(idx), "q": q, "aux": aux})
        order += idx
    left = sorted(set(by) - used)
    if left or len(order) != len(meta_rows) or len(set(order)) != len(order):
        raise SystemExit(f"layout does not cover the tokens exactly once (unassigned groups {left[:5]})")
    return {"order": order, "units": units, "n_img": sum(u["q"] for u in units), "n_units": len(units),
            "q_small": q_small, "q_large": q_large, "large_from": large_from}


# ---- arm Y2 (2026-11-24): tokenizer variants that keep more of the OWL unit information --------------------------
# tok_mode "pool" (X arms): per-unit learned queries, q from n_queries() (2 / 3) or, with q_cap > 0, q = min(n_tok, q_cap)
# tok_mode "raw": no pooling, every OWL token is projected on its own (q = n_tok, 914 image tokens)
# mean_skip (pool only): per-unit masked mean of the projected tokens -> per-query Linear, added to each query output
# tok_skip (pool only): every OWL token through its own MLP to the LLM width (as tok_mode raw), the unit's masked mean of
#   those per-token features added to each of the unit's pooled image tokens (raw-variant information, pool-variant length)
TOK_VARIANT_KEYS = ("tok_mode", "q_cap", "mean_skip", "tok_skip")


def variant_of(args):
    """args (argparse Namespace or manifest dict) -> {tok_mode, q_cap, mean_skip} (X-arm defaults when absent)."""
    g = args.get if isinstance(args, dict) else (lambda k, d=None: getattr(args, k, d))
    return {"tok_mode": g("tok_mode", "pool") or "pool", "q_cap": int(g("q_cap", 0) or 0),
            "mean_skip": bool(g("mean_skip", False)), "tok_skip": bool(g("tok_skip", False))}


def apply_variant(layout, variant):
    """copy of layout with q (image tokens per unit) and n_img for the variant; X-arm variant -> unchanged."""
    import copy
    lay = copy.deepcopy(layout)
    mode, cap = variant["tok_mode"], variant["q_cap"]
    for u in lay["units"]:
        if mode == "raw":
            u["q"] = u["n_tok"]
        elif cap > 0:
            u["q"] = min(u["n_tok"], cap)
    lay["n_img"] = sum(u["q"] for u in lay["units"])
    lay["variant"] = dict(variant)
    return lay


def load_layout(root, args):
    import json
    from pathlib import Path
    return apply_variant(json.loads((Path(root) / "data/unit_layout.json").read_text()), variant_of(args))
