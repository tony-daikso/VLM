"""y_cs_strict: SECONDARY, UNLOCKED label. Does NOT replace cs_fracture (oof5_split/code/cs_fracture_labels.py, untouched).
Same logic as the primary rule except: (1) r_comp requires grp!=old and quotes w/o stable/chronic words; (2) HARDWARE extended;
(3) extra subtype column splitting the residual (other) group. train/val only; test refused. Reads no scores/images."""
import argparse, json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/mnt/home/tony.tu/Tony/merlin_m4/oof5_split/code")
import cs_fracture_labels as P
POS, NEG, ACUTE_MAP, MS_KW = P.POS, P.NEG, P.ACUTE_MAP, P.MS_KW
HARDWARE = re.compile(P.HARDWARE.pattern + r"|repair|\bs/p\b|post-?op|cement|vertebroplast")
STABLE = re.compile(r"\bstable\b|unchanged|chronic|\bold\b|healed|healing|remote|long-?standing|no (?:interval )?change|\bprior\b|previous")
TP = re.compile(r"transverse process|transverse-process")
LIMB = re.compile(r"humer|clavic|scapul|femur|femoral|tibi|fibul|radius|radial|ulna|wrist|ankle|foot|hand|elbow|knee|shoulder|limb|extremit|patella|calcane|metatars|metacarp|phalan|sternum|sternal")

def rules(cat, detail, quotes):
    y = 1 if cat in POS else 0 if cat in NEG else None
    if y is None:
        return dict(y_any=np.nan, grp="unclear", r_acute=0, r_comp_strict=0, r_hip_strict=0, y_cs_strict=np.nan, stable_kw=0, hw_ext=0, sub_strict="", sub_residual="")
    d = detail or {}; q = " || ".join(quotes or []).lower(); sites = set(d.get("sites") or [])
    grp = "neg" if y == 0 else ACUTE_MAP.get(d.get("acute"), "not_stated")
    comp_yes = d.get("vertebral_compression") == "yes"; hipf = "hip_femur" in sites
    hw = bool(HARDWARE.search(q)); ms = bool(MS_KW.search(q)); st = bool(STABLE.search(q))
    r_acute = grp == "acute"
    r_comp = bool(y == 1 and comp_yes and ms and grp != "old" and not st)
    r_hip = bool(y == 1 and hipf and not hw)
    cs = r_acute or r_comp or r_hip
    ycs = 1.0 if cs else 0.0 if y == 0 else np.nan
    sub = res = ""
    if cs:
        if comp_yes or sites & {"spine", "vertebra"}: sub = "vert"
        elif "rib" in sites: sub = "rib"
        elif sites & {"pelvis", "hip_femur"}: sub = "pelvis_hip"
        else:
            sub = "other"
            res = "transverse_process" if TP.search(q) else "sacrum" if ("sacrum" in sites or "sacr" in q or "coccy" in q) else "true_limb" if LIMB.search(q) else "unspecified"
    return dict(y_any=float(y), grp=grp, r_acute=int(r_acute), r_comp_strict=int(r_comp), r_hip_strict=int(r_hip), y_cs_strict=ycs, stable_kw=int(st), hw_ext=int(hw), sub_strict=sub, sub_residual=res)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True); ap.add_argument("--splits", default="train,val")
    a = ap.parse_args(); ok = set(a.splits.split(","))
    if "test" in ok: sys.exit("test refused")
    rs, rp = re.compile(r"\"study_id\"\s*:\s*\"([^\"]+)\""), re.compile(r"\"split\"\s*:\s*\"([^\"]+)\"")
    rows = []
    for line in open(a.labels):
        m = rs.search(line); sp = rp.search(line[:300])
        if not m or not sp or sp.group(1) not in ok: continue
        r = json.loads(line); f = r["answer"]["fracture"]
        d = dict(study_id=m.group(1), split=sp.group(1)); d.update(rules(f["category"], f.get("detail"), f.get("quotes"))); rows.append(d)
    pd.DataFrame(rows).sort_values(["split", "study_id"]).to_csv(a.out, index=False); print("rows", len(rows))
if __name__ == "__main__": main()
