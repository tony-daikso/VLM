"""LIVE single-case attention (owl_live): parametrized copy of demo_attention/cam_merlin.py. Changes vs cam_merlin:
  --job JOB_DIR: prep/patches/masks + cached emb/emb_bones come from JOB/work/base (base.py, the same run that produced
  the classification features, so the cos/level-shift check uses the fresh embeddings); outputs go straight to JOB/out
  (prep grid = site ct.nii.gz, no export resampling); no split check (live cases have no split); config yamls read
  from CGI (organ_map.yaml == mw_exp organ_map_preB.yaml, windows.yaml, organ_map_bones.yaml; diff-identical).
  The per-unit CAM math is unchanged.  usage: python cam_live.py JOB_DIR [--device cuda]
  NOTE for the UI: attention comes from the auxiliary E3_late model, not from the production classifier
  (「注意力圖來自輔助模型」); attention_meta.json carries `source_model` + `note_zh`.

Original docstring (cam_merlin.py):
Merlin demo attention: exact voxel CAM of the OWL E3_late head, all 14 findings, per case (runs on CT-rate).

Port of CG/10000_data/viz/{attr_units.py, make_itk.py, cam/cam.py} to the Merlin val set.

Head  : E3_late (expB) = OWL multi-window late-fusion linear probe on TS-fast frozen-encoder unit embeddings,
        trained on Merlin train (15,309), early-stopped on Merlin val, 3 seeds (42/43/44); test never loaded.
        File: ~/OWL/cg10k_infer/model/E3_late.pt (copy of A6000 mw_exp E3_late, same file CG10k used).
        13 findings = mean over the finding's present units; fracture = MIL (site head per unit, max / LSE).
Why CAM is exact: unit score s_u = sum_w G_fw w_fw . (E_uw - mu)/sd + C is linear in the unit embedding, and
        E_uw = sum_t n_t/N_u * concat_s v_ts/||v_ts|| with v_ts the organ-weighted mean of stage-s features,
        so s_u = organ-mean of the local score Q(x) + C. Map value = Q(x)+C ("local logit", signed; >0 pushes
        towards positive; its mean over the unit mask == the unit score up to trilinear upsampling).
Per case, every finding unit is encoded once (all windows) and all heads that use it are applied together.

Outputs (<out>/<id>/), prep grid = 3 mm canonical RAS (TS change_spacing), prep affine, arrays (x,y,z):
  ct.nii.gz (int16 HU), units_label.nii.gz (uint8, id = E3 unit index+1; bones overwrite lumbar_spine),
  att_<finding>.nii.gz (float32, 0 outside the finding's units; per-unit level shift so mask mean == unit score), labels.json, attention_meta.json,
  cam_checks.json (identity checks per unit).

usage: python cam_merlin.py --ids AC..,AC.. --out /media/daikso/Tony/OWL/merlin_demo_attention/out [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import yaml

HOME = Path.home()
SRC = HOME / "OWL/cg10k_infer/src"                     # == A6000 mw_exp/src encoder/extract/patches (diff-identical)
sys.path.insert(0, str(SRC))
from encoder import NnUNetEncoder  # noqa: E402
from extract import crop, window_key  # noqa: E402
from patches import tiles_for, units_from_labels  # noqa: E402
from windowing import apply_window  # noqa: E402
import infer_head as ih  # noqa: E402

BK = Path("/media/daikso/Tony/A6000/Tony_backup_20261116/Tony/VLM/OWL")
MW = BK / "mw_exp"
CGI = HOME / "OWL/cg10k_infer"
DATA_ROOTS = []        # set from --job (JOB/work/base)
EMB = None
BEMB = None
HEAD = HOME / "OWL/cg10k_infer/model/E3_late.pt"
HEAD_VAL = HOME / "OWL/cg10k_infer/model/val_reproduce.csv"
SPLIT = BK / "data/split.csv"
TS_MODEL = HOME / ".totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj/" \
    "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres"
CFG = dict(stages_used=[1, 2, 3], min_stage_weight=1.0, tile_overlap=0.25, pad_hu=-1024, min_organ_voxels=100)

DIS_ZH = {"hepatic_steatosis": "脂肪肝", "surgically_absent_gallbladder": "膽囊切除", "splenomegaly": "脾腫大",
          "gallstones": "膽結石", "biliary_ductal_dilation": "膽管擴張", "hydronephrosis": "腎水腫",
          "abdominal_aortic_aneurysm": "腹主動脈瘤", "atherosclerosis": "動脈粥狀硬化", "osteopenia": "骨質減少",
          "fracture": "骨折", "bowel_obstruction": "腸阻塞", "appendicitis": "闌尾炎", "ascites": "腹水",
          "free_air": "腹腔游離氣體"}
UNIT_ZH = {"liver": "肝臟", "spleen": "脾臟", "pancreas": "胰臟", "kidney_left": "左腎", "kidney_right": "右腎",
           "gallbladder": "膽囊", "stomach": "胃", "adrenal": "腎上腺", "aorta": "主動脈",
           "small_bowel": "小腸（含十二指腸）", "colon": "大腸", "lumbar_spine": "腰椎 L1–L5（整體）",
           "T8": "胸椎 T8", "T9": "胸椎 T9", "T10": "胸椎 T10", "T11": "胸椎 T11", "T12": "胸椎 T12",
           "L1": "腰椎 L1", "L2": "腰椎 L2", "L3": "腰椎 L3", "L4": "腰椎 L4", "L5": "腰椎 L5",
           "ribs_left": "左側肋骨", "ribs_right": "右側肋骨", "sacrum": "薦椎（含 S1）", "hip_left": "左髖骨",
           "hip_right": "右髖骨", "femur_left": "左股骨", "femur_right": "右股骨"}
COLORS = [(220, 120, 60), (150, 60, 160), (240, 200, 80), (200, 70, 70), (230, 110, 110), (60, 170, 80),
          (240, 160, 190), (250, 220, 150), (210, 40, 40), (250, 180, 120), (170, 120, 80), (200, 200, 230),
          (120, 160, 230), (110, 150, 225), (100, 140, 220), (90, 130, 215), (80, 120, 210),
          (90, 190, 220), (80, 180, 210), (70, 170, 200), (60, 160, 190), (50, 150, 180),
          (230, 230, 180), (210, 210, 160), (190, 170, 220), (160, 220, 200), (140, 200, 180),
          (200, 230, 140), (180, 210, 120)]


# ---------------------------------------------------------------- head -> per-unit linear weights (= cam.py)
def head_weights(ck, finding):
    meta = ck["meta"]
    f = meta["findings"].index(finding)
    units = meta["finding_units"][f]
    mil = meta["finding_sites"][f] is not None
    mu, sd = ck["std_mu"].double(), ck["std_sd"].double()
    Hs, Cs, Fs = [], [], []
    for st in ck["state_dicts"]:
        sm = torch.softmax(st["gate"].double(), -1)
        M = torch.zeros(sm.shape[0], dtype=torch.float64)
        M[units] = 1.0
        G = (M @ sm) / M.sum()
        H = torch.zeros(len(units), *mu.shape[1:], dtype=torch.float64)
        C = torch.zeros(len(units), dtype=torch.float64)
        Cf = torch.zeros(len(units), dtype=torch.float64)
        for i, u in enumerate(units):
            if mil:
                fi = [k for k, x in enumerate(meta["finding_sites"]) if x is not None].index(f)
                site = next(k for k, us in enumerate(meta["finding_sites"][f]) if u in us)
                wv, bias = st["ws"][fi, site].double(), st["ub"][fi, u].double()
                bw = torch.zeros(wv.shape[0], dtype=torch.float64)
            else:
                wv, bias, bw = st["w"][f].double(), 0.0, st["b"][f].double()
            h = G[:, None] * wv[:, :-1] / sd[u]
            H[i] = h
            C[i] = -(h * mu[u]).sum() + (G * bw).sum() + bias
            Cf[i] = (G * wv[:, -1]).sum()
        Hs.append(H); Cs.append(C); Fs.append(Cf)
    return units, torch.stack(Hs).mean(0), torch.stack(Cs).mean(0), torch.stack(Fs).mean(0), mil


# ---------------------------------------------------------------- data
def data_root(cid):
    for r in DATA_ROOTS:
        if all((r / d / f"{cid}{e}").exists() for d, e in (("prep", ".npz"), ("patches", ".json"), ("masks", ".nii.gz"))):
            return r
    raise FileNotFoundError(f"{cid}: no root with prep+patches+masks")


def bone_units_volume(root, cid, hu, aff):
    from totalsegmentator.map_to_binary import class_map
    lookup = {v: k for k, v in class_map["total"].items()}
    msk = nib.load(str(root / "masks" / f"{cid}.nii.gz"))
    if msk.shape != hu.shape[::-1] or not np.allclose(msk.affine, aff, atol=1e-3):
        from nibabel.processing import resample_from_to
        from totalsegmentator.alignment import as_closest_canonical
        msk = resample_from_to(as_closest_canonical(msk), (hu.shape[::-1], aff), order=0)
    lab = np.asanyarray(msk.dataobj).astype(np.int32).transpose(2, 1, 0)
    om = yaml.safe_load(open(CGI / "organ_map_bones.yaml"))
    return units_from_labels({"organ_map": om}, lab, lookup), list(om.keys())


def bone_tiles(units, k, P):
    idx = np.argwhere(units == k + 1)
    if len(idx) < CFG["min_organ_voxels"]:
        return []
    lo, hi, cen = idx.min(0), idx.max(0), idx.mean(0)
    tl = []
    for s in tiles_for(lo, hi, cen, P, CFG["tile_overlap"]):
        sl = tuple(slice(max(s[a], 0), s[a] + P[a]) for a in range(3))
        n_in = int((units[sl] == k + 1).sum())
        if n_in:
            tl.append({"start": s, "n_vox": n_in})
    return tl


# ---------------------------------------------------------------- multi-head CAM for one unit
@torch.no_grad()
def unit_cam(enc, hu, unit_vol, label, tiles, wins, Hk, P, dev):
    """Hk [Fu,K,D] gate-mixed head weights of the Fu findings using this unit (K windows actually encoded).
    -> local-score volumes [Fu, grid] (NaN outside tiles), recomputed embedding [K,D], stats."""
    stages = CFG["stages_used"]
    dims = enc.stage_channels(stages)
    off = np.cumsum([0] + dims)
    Fu = Hk.shape[0]
    acc = np.zeros((Fu,) + hu.shape, np.float32)
    cnt = np.zeros(hu.shape, np.float32)
    E = torch.zeros(len(wins), sum(dims), dtype=torch.float64)
    ident, nsum, n_fb = np.zeros(Fu), 0, 0
    Hd = Hk.to(dev, torch.float32)
    for t in tiles:
        s0 = t["start"]
        h = torch.from_numpy(crop(hu, s0, P, CFG["pad_hu"])).to(dev)
        m = torch.from_numpy(crop(unit_vol, s0, P, 0) == label).float().to(dev)[None, None]
        x = torch.stack([apply_window(h, w, enc.norm) for w in wins])[:, None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):   # = extract.py (amp)
            feats = enc.stage_features(x, upto=max(stages))
        Q = torch.zeros((Fu,) + tuple(P), device=dev)
        parts = []
        for j, s in enumerate(stages):
            fm = feats[s].float()
            fct = [a // b for a, b in zip(P, fm.shape[2:])]
            om = F.avg_pool3d(m, kernel_size=fct, stride=fct)
            if float(om.sum()) < CFG["min_stage_weight"]:
                n_fb += 1
                nz = torch.nonzero(m[0, 0])
                ft = torch.tensor(fct, device=nz.device)
                lo, hi = (nz.min(0).values // ft).tolist(), (nz.max(0).values // ft).tolist()
                om = torch.zeros_like(om)
                om[..., lo[0]:hi[0] + 1, lo[1]:hi[1] + 1, lo[2]:hi[2] + 1] = 1.0
            v = (fm * om).sum((2, 3, 4)) / om.sum()
            nrm = v.norm(dim=1)
            parts.append(v / nrm[:, None])
            hs = Hd[:, :, off[j]:off[j + 1]] / nrm[None, :, None]                 # [Fu,K,C]
            q = torch.einsum("kczyx,fkc->fzyx", fm, hs)
            Q += F.interpolate(q[None], size=P, mode="trilinear", align_corners=False)[0]
            del fm
        E += torch.cat(parts, 1).cpu().double() * t["n_vox"]
        nsum += t["n_vox"]
        Qn = Q.cpu().numpy()
        mk = m[0, 0].cpu().numpy() > 0
        ident += Qn[:, mk].astype(np.float64).sum(1)
        src = tuple(slice(max(a, 0) - a, min(a + p, n) - a) for a, p, n in zip(s0, P, hu.shape))
        dst = tuple(slice(max(a, 0), min(a + p, n)) for a, p, n in zip(s0, P, hu.shape))
        acc[(slice(None),) + dst] += Qn[(slice(None),) + src]
        cnt[dst] += 1
        del feats
    E /= nsum
    vol = np.where(cnt[None] > 0, acc / np.maximum(cnt, 1)[None], np.nan)
    return vol, E, dict(n_tiles=len(tiles), n_fallback=n_fb), ident / nsum


def hotspot(att, mask, aff):
    """argmax of the map after 1-voxel Gaussian smoothing inside the mask (robust to single-voxel spikes)."""
    from scipy.ndimage import gaussian_filter
    if not mask.any():
        return None
    w = gaussian_filter(mask.astype(np.float32), 1.0)
    sm = gaussian_filter(np.where(mask, att, 0).astype(np.float32), 1.0) / np.maximum(w, 1e-3)
    sm[~mask] = -np.inf
    zyx = np.unravel_index(int(np.argmax(sm)), sm.shape)
    return [round(float(v), 1) for v in (aff @ np.r_[np.array(zyx[::-1], float), 1])[:3]], list(map(int, zyx))


def save_nii(arr_zyx, aff, path, dtype, descrip=""):
    img = nib.Nifti1Image(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0)).astype(dtype), aff)
    img.set_qform(aff, 1); img.set_sform(aff, 1)
    img.header.set_data_dtype(dtype)
    if descrip:
        img.header["descrip"] = descrip[:79]
    nib.save(img, str(path))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--no-export", action="store_true", help="leave outputs in work/cam/<cid> (stage_cli resamples them)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--findings", default="all")
    ap.add_argument("--allow-nonval", action="store_true")
    a = ap.parse_args()
    global DATA_ROOTS, EMB, BEMB
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common_live import Job, gpu_lock
    job = Job(a.job_dir)
    base = job.base
    DATA_ROOTS, EMB, BEMB = [base], base / "emb", base / "emb_bones"
    ids = [job.cid]
    a.out = str(job.work / "cam")
    t_all = time.time()
    lock = gpu_lock()
    lock.__enter__()
    ck = torch.load(HEAD, map_location="cpu", weights_only=False)
    _, models = ih.load_model(str(HEAD), "cpu")
    meta = ck["meta"]
    names, wkeys = meta["units"], meta["window_keys"]
    findings = meta["findings"] if a.findings == "all" else a.findings.split(",")
    val_auc = {l.split(",")[0]: float(l.split(",")[2]) for l in open(HEAD_VAL).read().splitlines()[1:]}
    heads = {f: head_weights(ck, f) for f in findings}
    wdefs = yaml.safe_load(open(CGI / "windows.yaml"))["windows"]
    key2def = {window_key(n, w): w for n, w in wdefs.items()}
    main_names = list(yaml.safe_load(open(CGI / "organ_map.yaml")).keys())
    assert main_names == meta["main_units"], (main_names, meta["main_units"])
    dev = torch.device(a.device)
    enc = NnUNetEncoder(TS_MODEL, device="cpu")
    enc.network.to(dev); enc.device = dev
    P = list(enc.patch_size)
    for cid in ids:
        t0 = time.time()
        root = data_root(cid)
        prep = np.load(root / "prep" / f"{cid}.npz")
        hu, aff, umain = prep["hu"], prep["affine"], prep["units"]
        assert list(prep["unit_names"]) == main_names
        info = json.loads((root / "patches" / f"{cid}.json").read_text())
        bvol, bnames = bone_units_volume(root, cid, hu, aff)
        assert bnames == meta["bone_units"]
        lab = umain.astype(np.uint8).copy()
        lab[bvol > 0] = bvol[bvol > 0] + len(main_names)
        # head on cached embeddings (= production inference of this head)
        e, p = ih.load_case(cid, meta, EMB, BEMB)
        Et, Pt = torch.from_numpy(e)[None], torch.from_numpy(p)[None]
        Z = ih.standardize(Et.float(), Pt.float(), ck)
        with torch.no_grad():
            lg = torch.stack([m(Z, Pt.float()) for m in models])[:, 0]          # [S,F]
        prob = torch.sigmoid(lg).mean(0).numpy()
        # unit -> findings using it
        use = {}
        for f in findings:
            units, H, C0, Cf, mil = heads[f]
            frac = float(np.mean([p[u] > 0 for u in units]))
            for i, u in enumerate(units):
                if p[u] > 0:
                    use.setdefault(u, []).append((f, i, H[i], (C0[i] + frac * Cf[i]).item()))
        att = {f: np.zeros(hu.shape, np.float32) for f in findings}
        uscore = {f: {} for f in findings}
        checks = []
        for u, lst in use.items():
            nm = names[u]
            if nm in meta["bone_units"]:
                label = meta["bone_units"].index(nm) + 1
                vol_u, tiles, keys_m = bvol, bone_tiles(bvol, label - 1, P), meta["bone_window_keys"]
                cdir, ckey = BEMB, meta["bone_emb_key"]
            else:
                label = main_names.index(nm) + 1
                d = info["units"][nm]
                vol_u, tiles, keys_m = umain, (d.get("tiles", []) if d["present"] else []), wkeys
                cdir, ckey = EMB, "emb"
            if not tiles:
                checks.append(dict(unit=nm, error="present in emb but no tiles"))
                continue
            kuniq = list(dict.fromkeys(keys_m))
            Hk = torch.zeros(len(lst), len(kuniq), H.shape[-1], dtype=torch.float64)
            for j, (_, i, Hi, _) in enumerate(lst):
                for w, k in enumerate(keys_m):
                    Hk[j, kuniq.index(k)] += Hi[w]
            tu = time.time()
            vol, Erec, st, ident = unit_cam(enc, hu, vol_u, label, tiles, [key2def[k] for k in kuniq], Hk, P, dev)
            inside = vol_u == label
            cached = {k: np.load(cdir / k / f"{cid}.npz") for k in kuniq}
            cn = list(next(iter(cached.values()))["organ_names"])
            Ec = torch.stack([torch.as_tensor(cached[k][ckey][cn.index(nm)].astype(np.float64)) for k in kuniq])
            cos = float(F.cosine_similarity(Erec.float(), Ec.float(), dim=1).min())
            for j, (f, i, _, C) in enumerate(lst):
                loc = vol[j][inside] + C
                s_cache = float((Hk[j] * Ec).sum() + C)
                # trilinear upsampling of the 6/12/24 mm stage maps breaks the exact organ-mean identity
                # (exact only with nearest + om weights); shift the unit's map so its mean == the unit score
                shift = s_cache - float(loc.mean())
                att[f][inside] = loc + shift
                uscore[f][u] = s_cache
                checks.append(dict(unit=nm, finding=f, score_cached_emb=s_cache,
                                   score_recomputed_emb=float((Hk[j] * Erec).sum() + C),
                                   score_voxelmap_mean_raw=float(loc.mean()), level_shift=shift,
                                   score_tile_identity=float(ident[j] + C), n_vox=int(inside.sum())))
            checks.append(dict(unit=nm, emb_cos_min=cos, seconds=round(time.time() - tu, 1), **st))
        d = Path(a.out) / cid
        d.mkdir(parents=True, exist_ok=True)
        save_nii(hu.astype(np.int16), aff, d / "ct.nii.gz", np.int16, "Merlin prep 3mm RAS HU")
        save_nii(lab, aff, d / "units_label.nii.gz", np.uint8, "OWL E3 units (id=unit idx+1)")
        labels = [dict(id=k + 1, key=n, name_zh=UNIT_ZH[n], color=list(COLORS[k]),
                       **({"note": "整體腰椎單元；體素在 units_label 中由 L1–L5（id 18–22）覆蓋"} if n == "lumbar_spine" else {}))
                  for k, n in enumerate(names)]
        json.dump(labels, open(d / "labels.json", "w"), ensure_ascii=False, indent=1)
        am = {}
        fi = {f: k for k, f in enumerate(meta["findings"])}
        for f in findings:
            units, _, _, _, mil = heads[f]
            save_nii(att[f], aff, d / f"att_{f}.nii.gz", np.float32, f"OWL E3_late CAM {f} local logit")
            sc = uscore[f]
            n = max(len(sc), 1)
            rows = sorted(({"id": u + 1, "key": names[u], "name_zh": UNIT_ZH[names[u]],
                            "contrib": round(s if mil else s / n, 4)} for u, s in sc.items()),
                          key=lambda r: -r["contrib"])[:8]
            # lumbar_spine (id 12) is not visible in units_label (L1..L5 overwrite it): split its contribution
            # exactly over the vertebrae, contrib_k = (n_k / N) * mean_k(map) / n_present_units (sums to the unit's)
            lsu = names.index("lumbar_spine")
            if lsu in sc and not mil:
                lm = umain == main_names.index("lumbar_spine") + 1
                N = lm.sum()
                split_rows = []
                for v in ("L1", "L2", "L3", "L4", "L5"):
                    mv = lm & (bvol == meta["bone_units"].index(v) + 1)
                    if mv.any():
                        split_rows.append({"id": names.index(v) + 1, "key": v, "name_zh": UNIT_ZH[v],
                                           "contrib": round(float(att[f][mv].sum() / N) / n, 4),
                                           "part_of": "lumbar_spine"})
                rest = lm & ~np.isin(bvol, [meta["bone_units"].index(v) + 1 for v in ("L1", "L2", "L3", "L4", "L5")])
                if rest.any():
                    split_rows.append({"id": lsu + 1, "key": "lumbar_spine", "name_zh": UNIT_ZH["lumbar_spine"] + "（未對到 L1–L5 的體素）",
                                       "contrib": round(float(att[f][rest].sum() / N) / n, 4), "part_of": "lumbar_spine"})
                rows = sorted([r for r in rows if r["key"] != "lumbar_spine"] + split_rows, key=lambda r: -r["contrib"])[:8]
            mask = np.zeros(hu.shape, bool)
            # MIL (fracture): the decision is carried by the max unit -> hotspot inside the top-scoring unit
            for u in ([max(sc, key=sc.get)] if (mil and sc) else sc):
                nm = names[u]
                mask |= (bvol == meta["bone_units"].index(nm) + 1) if nm in meta["bone_units"] \
                    else (umain == main_names.index(nm) + 1)
            hs = hotspot(att[f], mask, aff)
            vals = att[f][mask]
            am[f] = dict(
                name_zh=DIS_ZH[f],
                head="E3_late (OWL multi-window late-fusion linear probe, Merlin train, 3 seeds; exact voxel CAM)",
                head_file=str(HEAD), val_auc=val_auc.get(f),
                aggregation="MIL: unit score = site head; site = max over units, finding = logsumexp over sites"
                if mil else "mean of present unit scores (contrib = unit score / n present units, sums to logit)",
                prob=round(float(prob[fi[f]]), 4), logit_seedmean=round(float(lg[:, fi[f]].mean()), 4),
                hotspot_ras=hs[0] if hs else None, hotspot_zyx=hs[1] if hs else None,
                hotspot_unit=(UNIT_ZH[names[int(lab[tuple(hs[1])]) - 1]] if hs and lab[tuple(hs[1])] else None),
                units=rows,
                value="signed local logit (>0 pushes towards positive); per-unit level-shifted so the mean over a unit mask == that unit's score (cam_checks.json level_shift)",
                range_p1_p99=[round(float(np.percentile(vals, 1)), 3), round(float(np.percentile(vals, 99)), 3)]
                if vals.size else None)
        json.dump(am, open(d / "attention_meta.json", "w"), ensure_ascii=False, indent=1)
        json.dump(dict(id=cid, data_root=str(root), emb=str(EMB), bone_emb=str(BEMB), shape_xyz=list(hu.shape[::-1]),
                       affine=aff.tolist(), checks=checks, seconds=round(time.time() - t0, 1)),
                  open(d / "cam_checks.json", "w"), indent=1, ensure_ascii=False)
        worst = max((abs(c["score_cached_emb"] - c["score_recomputed_emb"]) for c in checks if "score_cached_emb" in c),
                    default=0)
        cosmin = min((c["emb_cos_min"] for c in checks if "emb_cos_min" in c), default=1)
        print(f"{cid} {time.time() - t0:.0f}s root={root.parent.name}/{root.name} cos_min={cosmin:.4f} "
              f"max|s_cache-s_rec|={worst:.3f} " +
              " ".join(f"{f[:6]}={am[f]['prob']:.2f}" for f in findings), flush=True)

    lock.__exit__(None, None, None)
    d = Path(a.out) / job.cid
    am = json.load(open(d / "attention_meta.json"))
    for f, m in am.items():
        m["file"] = f"att_{f}.nii.gz"
        m["source_model"] = "E3_late (auxiliary OWL linear probe; NOT the production classifier that gives prob)"
        m["note_zh"] = "注意力圖來自輔助模型"
        if m.get("hotspot_zyx"):
            m["hotspot_ijk_case_grid"] = list(m["hotspot_zyx"][::-1])
    json.dump(am, open(d / "attention_meta.json", "w"), ensure_ascii=False, indent=1)
    import shutil
    if not a.no_export:                      # standalone use: prep-grid files straight into out/
        for p in d.iterdir():
            if p.name != "cam_checks.json":
                shutil.copyfile(p, job.out / p.name)
    shutil.copyfile(d / "cam_checks.json", job.work / "cam_checks.json")
    job.timing("attention_cam", time.time() - t_all)


if __name__ == "__main__":
    main()
