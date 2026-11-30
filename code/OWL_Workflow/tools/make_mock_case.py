#!/usr/bin/env python3
"""Synthesize the test case cases/_mock/ for the OWL workflow site (numpy only, no nibabel).

Inputs already copied into cases/_mock/ from an OWL_ITK case: ct.nii.gz, units_label.nii.gz, labels.txt.
Outputs: labels.json, case.json, att_<key>.nii.gz (float32, same grid as ct).
Everything here is FAKE (probabilities, sentences, attention); it only exercises the data contract.
"""
import gzip
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "cases" / "_mock"

DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}


def read_nii(p):
    b = gzip.open(p).read()
    h = bytearray(b[:348])
    dims = struct.unpack("<8h", h[40:56])
    dt = struct.unpack("<h", h[70:72])[0]
    off = int(struct.unpack("<f", h[108:112])[0])
    shape = dims[1:1 + dims[0]]
    a = np.frombuffer(b, DT[dt], count=int(np.prod(shape)), offset=off).reshape(shape[::-1])  # z,y,x
    return h, a


def affine(h):
    srow = [struct.unpack("<4f", h[o:o + 16]) for o in (280, 296, 312)]
    return np.array(srow + [(0, 0, 0, 1)], dtype=float)


def write_float(p, h0, arr):
    h = bytearray(h0)
    h[70:72] = struct.pack("<h", 16)          # FLOAT32
    h[72:74] = struct.pack("<h", 32)
    h[108:112] = struct.pack("<f", 352.0)
    h[112:120] = struct.pack("<2f", 1.0, 0.0)  # scl_slope / inter
    h[124:132] = struct.pack("<2f", float(arr.max()), 0.0)  # cal_max / cal_min
    with gzip.open(p, "wb", compresslevel=6) as f:
        f.write(bytes(h) + b"\0\0\0\0" + arr.astype("<f4").tobytes())


PALETTE = {
    "liver": (221, 120, 90), "spleen": (157, 108, 162), "pancreas": (244, 214, 49), "kidney_left": (185, 102, 83),
    "kidney_right": (185, 102, 83), "gallbladder": (0, 170, 90), "stomach": (230, 160, 120), "adrenal": (255, 140, 0),
    "aorta": (220, 40, 40), "small_bowel": (255, 190, 170), "colon": (200, 150, 110), "bone": (236, 226, 205),
}
KEYS = {"肝臟": "liver", "脾臟": "spleen", "胰臟": "pancreas", "左腎": "kidney_left", "右腎": "kidney_right", "膽囊": "gallbladder",
        "胃": "stomach", "腎上腺": "adrenal", "主動脈": "aorta", "小腸": "small_bowel", "大腸": "colon"}


def main():
    hl, lab = read_nii(D / "units_label.nii.gz")
    A = affine(hl)
    labels = []
    for line in (D / "labels.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r'^\s*(\d+)\s+\d+\s+\d+\s+\d+\s+[\d.]+\s+\d+\s+\d+\s+"(.*)"', line)
        if not m or m.group(1) == "0":
            continue
        name = re.sub(r"\s*\(.*\)\s*$", "", m.group(2)).strip()
        key = next((v for k, v in KEYS.items() if name.startswith(k)), "bone")
        if key == "bone":
            key = "bone_%s" % m.group(1)
        col = PALETTE.get(key, PALETTE["bone"])
        labels.append({"id": int(m.group(1)), "key": key, "name_zh": name, "color": list(col)})
    (D / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
    by_key = {l["key"]: l for l in labels}

    zz, yy, xx = np.indices(lab.shape, dtype=np.float32)

    def centroid(uid):
        z, y, x = np.nonzero(lab == uid)
        v = np.array([x.mean(), y.mean(), z.mean(), 1.0])
        return v, (A @ v)[:3]

    def att_for(units, sigma_vox=6.0, seed=0):
        """Gaussian blob at the first unit's centroid, x organ mask (+ faint halo), plus smaller blobs."""
        rng = np.random.default_rng(seed)
        out = np.zeros(lab.shape, np.float32)
        hot = None
        for i, (uid, w) in enumerate(units):
            v, mm = centroid(uid)
            if i == 0:
                hot = mm
            jitter = rng.normal(0, 2, 3)
            d2 = ((xx - v[0] - jitter[0]) ** 2 + (yy - v[1] - jitter[1]) ** 2 + (zz - v[2] - jitter[2]) ** 2)
            g = np.exp(-d2 / (2 * sigma_vox ** 2)).astype(np.float32)
            out += w * g * np.where(lab == uid, 1.0, 0.25).astype(np.float32)
        out /= max(out.max(), 1e-6)
        out[out < 0.02] = 0
        return out, hot

    # 14 Merlin findings (FAKE numbers)
    F = [
        # key, name_zh, prob, t_neg, t_pos, t_f1, units[(label_key, contrib)], sentence
        ("gallstones", "膽結石", 0.94, 0.10, 0.60, 0.42, [("gallbladder", 0.71), ("liver", 0.12)],
         "Multiple small radiopaque gallstones within the gallbladder, without wall thickening."),
        ("hepatic_steatosis", "脂肪肝", 0.71, 0.15, 0.65, 0.48, [("liver", 0.83), ("spleen", 0.09)],
         "Diffuse hypoattenuation of the liver, compatible with hepatic steatosis."),
        ("atherosclerosis", "動脈粥狀硬化", 0.52, 0.20, 0.70, 0.45, [("aorta", 0.77)],
         "Mild atherosclerotic calcification of the abdominal aorta."),
        ("splenomegaly", "脾腫大", 0.31, 0.12, 0.55, 0.30, [("spleen", 0.66), ("liver", 0.08)],
         "Borderline splenic enlargement."),
        ("hydronephrosis", "腎水腫", 0.08, 0.10, 0.60, 0.35, [("kidney_left", 0.4), ("kidney_right", 0.35)],
         "Mild left hydronephrosis."),
        ("ascites", "腹水", 0.05, 0.10, 0.60, 0.33, [("liver", 0.3)], "Small volume ascites."),
        ("abdominal_aortic_aneurysm", "腹主動脈瘤", 0.03, 0.08, 0.50, 0.28, [("aorta", 0.5)], "Infrarenal abdominal aortic aneurysm."),
        ("bowel_obstruction", "腸阻塞", 0.04, 0.10, 0.55, 0.30, [("small_bowel", 0.5)], "Dilated small bowel loops suggesting obstruction."),
        ("free_air", "腹腔游離氣體", 0.01, 0.05, 0.50, 0.25, [], "Pneumoperitoneum."),
        ("appendicitis", "闌尾炎", 0.02, 0.05, 0.50, 0.25, [("colon", 0.4)], "Findings compatible with acute appendicitis."),
        ("biliary_ductal_dilation", "膽管擴張", 0.12, 0.10, 0.55, 0.30, [("liver", 0.4), ("gallbladder", 0.2)],
         "Mild intrahepatic biliary ductal dilation."),
        ("surgically_absent_gallbladder", "膽囊切除術後", 0.02, 0.05, 0.50, 0.25, [("gallbladder", 0.6)], "Status post cholecystectomy."),
        ("osteopenia", "骨質減少", 0.44, 0.20, 0.70, 0.40, [], "Diffuse osteopenia."),   # suspicious, attention missing on purpose
        ("fracture", "骨折", 0.04, 0.08, 0.60, 0.30, [], "Acute fracture."),
    ]
    findings, gen = [], {}
    for i, (key, zh, p, tn, tp, tf, units, sent) in enumerate(F):
        status = "positive" if p >= tp else "suspicious" if p >= tn else "negative"
        uu = [(by_key[k]["id"], c) for k, c in units if k in by_key]
        att = {"file": None, "hotspot_ras": None,
               "units": [{"id": uid, "name_zh": next(l["name_zh"] for l in labels if l["id"] == uid), "contrib": c} for uid, c in uu]}
        if uu and key not in ("splenomegaly",):           # splenomegaly: units only, no heatmap (tests fallback)
            arr, hot = att_for(uu, seed=i)
            fn = f"att_{key}.nii.gz"
            write_float(D / fn, hl, arr)
            att["file"] = fn
            if key != "hepatic_steatosis":                # steatosis: hotspot null -> viewer computes argmax
                att["hotspot_ras"] = [round(float(v), 1) for v in hot]
        f = {"key": key, "name_zh": zh, "prob": p, "t_neg": tn, "t_pos": tp, "t_f1": tf, "status": status,
             "attention": att, "sentence": sent}
        if key == "fracture":                             # tolerate missing optional fields
            for k in ("t_neg", "t_pos", "t_f1", "status", "attention"):
                f.pop(k)
        findings.append(f)
        gen[key] = sent
    case = {
        "case_id": "_mock",
        "split": "val",
        "findings": findings,
        "report": {
            "generated_findings": {k: v for k, v in gen.items() if k in ("gallstones", "hepatic_steatosis", "atherosclerosis")},
            "generated_text": ("LIVER: Diffuse hypoattenuation of the liver, compatible with hepatic steatosis.\n"
                               "GALLBLADDER: Multiple small radiopaque gallstones within the gallbladder, without wall thickening.\n"
                               "VESSELS: Mild atherosclerotic calcification of the abdominal aorta.\n"
                               "SPLEEN, PANCREAS, KIDNEYS: Unremarkable.\n"
                               "BOWEL: No obstruction. No free air.\n"
                               "BONES: Degenerative changes of the spine."),
            "impression": "1. Cholelithiasis.\n2. Hepatic steatosis.\n3. Mild aortic atherosclerosis.",
            "gt_text": ("[MOCK 測試假資料] FINDINGS: Liver is diffusely low attenuating. Contracted gallbladder with multiple "
                        "small calcified stones. Aortoiliac atherosclerotic calcification. Spleen normal in size. "
                        "No hydronephrosis. No ascites or free air.\nIMPRESSION: 1. Cholelithiasis. 2. Hepatic steatosis."),
        },
        "measurements": {"脾臟長徑_cm": 12.4, "肝臟平均_HU": 38.2, "主動脈最大徑_mm": 21.0, "L1_骨小樑_HU": 132},
    }
    (D / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
    print("mock case written:", sorted(p.name for p in D.iterdir()))


if __name__ == "__main__":
    main()
