"""臨床顯著骨折 (clinically significant fracture) 標籤.

忠實抽出 outputs_fracture/analysis_old/analyze.py 第 7 節的 d["cs"] 規則（LABEL_DECISIONS_PENDING.md #10：骨折的次要指標，不改主標籤）。
輸入只有 labels_disease14 jsonl 內的 Qwen fracture 標籤（category、quotes、detail.acute / sites / vertebral_compression）。
規則不需要報告全文，所以本腳本不讀 reports.json。不讀任何模型分數、影像衍生欄位、fracture_features_*.csv、mask_fov_stats。
規則見 label_rules.md（同資料夾 outputs_final/clinically_significant_fracture/）。

Split 安全：jsonl 每行先用 regex 取出 study_id 與 split 欄位，split 不在 --splits 就不 json 解碼；
若給 --split-csv，則另以 split.csv 交叉確認。'test' 需 --allow-test，否則直接拒絕。
用法:
  python cs_fracture_labels.py --labels labels_d14_trval.jsonl --out labels_cs_fracture_trval.csv [--split-csv split.csv]
"""
import argparse, json, re, sys
import numpy as np, pandas as pd

POS = {"yes", "probably_yes"}; NEG = {"no", "probably_no", "not_mentioned"}
# analyze.py §7: moderate/severe keyword on lower-cased, " || "-joined quotes (substring match, no word boundary; kept verbatim)
MS_KW = re.compile(r"moderate|severe|marked|significant|burst|retropuls|plana|>\s?(?:40|50)")
# analyze.py SUB["hardware"] applied to lower-cased quotes (q_hardware)
HARDWARE = re.compile(r"fixation|\borif\b|screws?\b|\brods?\b|\bplate\b|hardware|(?<!ef)fusion|arthroplast|prosthe|intramedullary|\bnail|instrumentation|laminectomy")
ACUTE_MAP = {"no": "old", "yes": "acute", "mixed": "acute", "not_stated": "not_stated"}


def rules(cat, detail, quotes):
    y = 1 if cat in POS else 0 if cat in NEG else None
    if y is None:
        return dict(y_any=np.nan, grp="unclear", comp_yes=0, site_hip_femur=0, q_hardware=0, ms_kw=0, r_acute=0, r_comp=0, r_hip=0, y_cs=np.nan)
    d = detail or {}
    q = " || ".join(quotes or []).lower()
    grp = "neg" if y == 0 else ACUTE_MAP.get(d.get("acute"), "not_stated")
    comp_yes = d.get("vertebral_compression") == "yes"
    hipf = "hip_femur" in (d.get("sites") or [])
    hw = bool(HARDWARE.search(q)); ms = bool(MS_KW.search(q))
    r_acute = (grp == "acute"); r_comp = bool(y == 1 and comp_yes and ms); r_hip = bool(y == 1 and hipf and not hw)
    cs = r_acute or r_comp or r_hip
    # positive = cs; negative = original negative; original positive that is not cs (old / not-significant) -> NaN (excluded), as in analyze.py defs
    y_cs = 1.0 if cs else 0.0 if y == 0 else np.nan
    return dict(y_any=float(y), grp=grp, comp_yes=int(comp_yes), site_hip_femur=int(hipf), q_hardware=int(hw), ms_kw=int(ms),
                r_acute=int(r_acute), r_comp=int(r_comp), r_hip=int(r_hip), y_cs=y_cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val"); ap.add_argument("--split-csv", default=None)
    ap.add_argument("--allow-test", action="store_true")
    a = ap.parse_args(); ok = set(a.splits.split(","))
    if "test" in ok and not a.allow_test:
        sys.exit("test split refused: pass --allow-test only after the test run is locked")
    spl = None
    if a.split_csv:
        spl = pd.read_csv(a.split_csv).set_index("study_id")["split"]
    rs, rp = re.compile(r'"study_id"\s*:\s*"([^"]+)"'), re.compile(r'"split"\s*:\s*"([^"]+)"')
    rows = []
    with open(a.labels) as fh:
        for line in fh:
            m = rs.search(line)
            if not m:
                continue
            sid = m.group(1)
            sp = spl.get(sid) if spl is not None else (rp.search(line[:300]).group(1) if rp.search(line[:300]) else None)
            if sp not in ok:
                continue                      # not decoded
            r = json.loads(line); f = r["answer"]["fracture"]
            if r.get("split") not in (None, sp):
                sys.exit(f"split mismatch {sid}")
            d = dict(study_id=sid, split=sp, cat=f["category"]); d.update(rules(f["category"], f.get("detail"), f.get("quotes")))
            rows.append(d)
    df = pd.DataFrame(rows).sort_values(["split", "study_id"]); df.to_csv(a.out, index=False)
    print("rows", len(df), df.groupby("split").size().to_dict())
    for sp, g in df.groupby("split"):
        print(sp, "any_pos", int(g.y_any.sum()), "cs_pos", int((g.y_cs == 1).sum()), "neg", int((g.y_cs == 0).sum()), "excluded(orig pos not cs)", int(g.y_cs.isna().sum() - (g.y_any.isna()).sum()), "unclear", int(g.y_any.isna().sum()))
        print("  by rule:", {k: int(g[k].sum()) for k in ["r_acute", "r_comp", "r_hip"]})


if __name__ == "__main__":
    main()
