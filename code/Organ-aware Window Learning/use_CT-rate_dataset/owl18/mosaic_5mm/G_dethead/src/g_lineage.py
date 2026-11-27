#!/usr/bin/env python3
"""G 組 血統核對（CT-rate 執行）：逐列檢查特徵 jsonl 的 lineage 欄位，並核對 Spark 端讀到的 mask／seg5 位元組與 CT-rate 原檔 md5 相同。
規則：影像 z＝5、mask z＝5、同網格、影像路徑在 all5mm vol5（或其 Spark 原檔／byte copy）、mask 在 all5mm/features/masks 或 md5 相同複本、
seg5 來自 d117_5mm_full/out（或 md5 相同複本）且 aux5 bbox 與 5 mm mask 重算的裁切框相同、sim.thin=False。
usage: python g_lineage.py --feat a.jsonl,b.jsonl --tag pilot"""
import argparse, hashlib, json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_common as GC  # noqa: E402


def md5(p):
    return hashlib.md5(GC.read_locked([p])[0][0]).hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feat", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--check-md5", type=int, default=1)
    a = ap.parse_args()
    GC.install_guard()
    rows = []
    for p in a.feat.split(","):
        for l in open(GC.G + "/" + p if not p.startswith("/") else p):
            d = json.loads(l)
            if "error" in d:
                rows.append({"volume": d["volume"], "error": d["error"]}); continue
            L = d["lineage"]
            rows.append({"volume": d["volume"], "img": L["img"], "img_z": L["img_zooms"][2], "mask": L["mask"], "mask_z": L["mask_zooms"][2],
                         "same_grid": L["same_grid"], "mask_md5": L.get("mask_md5"), "seg5": L.get("seg5"), "seg5_md5": L.get("seg5_md5"),
                         "bbox_match": L.get("d117_bbox_match"), "sim_thin": L.get("d117_sim_thin"), "host": d.get("host"), "sec": d.get("sec")})
    D = pd.DataFrame(rows).drop_duplicates("volume", keep="last")
    ok = D.get("error").isna() if "error" in D else pd.Series(True, index=D.index)
    E = D[ok].copy()
    E["img_ok"] = E.img.str.contains("/all5mm/vol5")
    E["mask_ok"] = E["mask"].apply(lambda s: any(t in s for t in GC.MASK_OK))
    E["seg_ok"] = E.seg5.str.contains("/d117_5mm_full/out/seg5/") | E.seg5.str.contains("/G_dethead/work/d117_out/seg5/")
    res = {"n_rows": int(len(D)), "n_ok": int(len(E)), "errors": int((~ok).sum()),
           "img_z_5mm": int((abs(E.img_z - 5) < 1e-3).sum()), "mask_z_5mm": int((abs(E.mask_z - 5) < 1e-3).sum()),
           "same_grid": int(E.same_grid.sum()), "img_in_all5mm_vol5": int(E.img_ok.sum()), "mask_all5mm_or_copy": int(E.mask_ok.sum()),
           "seg5_d117_5mm_full": int(E.seg_ok.sum()), "d117_bbox_match": int(E.bbox_match.fillna(False).sum()),
           "d117_sim_thin_false": int((E.sim_thin == False).sum()),  # noqa: E712
           "forbidden_tokens_in_paths": int(E[["img", "mask", "seg5"]].apply(lambda r: any(f in " ".join(map(str, r)) for f in GC.FORBID), axis=1).sum()),
           "sec_median_by_host": E.groupby("host").sec.median().round(2).to_dict()}
    if a.check_md5:
        sp = E[~E["mask"].str.startswith("/media/")]
        mm = [md5(f"{GC.A5}/features/masks/{v}.nii.gz") == m for v, m in zip(sp.volume, sp.mask_md5)]
        sm = [md5(f"{GC.D117}/seg5/{v}.b2") == m for v, m in zip(sp.volume, sp.seg5_md5)]
        res.update(spark_rows=int(len(sp)), spark_mask_md5_equal_ct_all5mm=int(sum(mm)), spark_seg5_md5_equal_ct_d117=int(sum(sm)))
    print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open(f"{GC.G}/tables/lineage_{a.tag}.json", "w"), ensure_ascii=False, indent=1)
    D.to_csv(f"{GC.G}/tables/lineage_rows_{a.tag}.csv.gz", index=False)


if __name__ == "__main__":
    main()
