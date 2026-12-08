"""跨資料集重複「候選」標記（只標記、不刪除）。

注意：指紋相同不保證是同一張影像（例如同一台機器、相同規格的重建可能 shape／spacing／dtype／affine 都相同
但病人不同；反過來，重採樣或裁切過的副本指紋會不同而漏掉）。因此輸出一律稱為「候選」，需以影像內容
（例如降採樣後的雜湊或相關係數）再確認後才能據以排除。

兩種依據（basis）：
  header_fp        shape、spacing（四捨五入 0.01）、dtype、affine（四捨五入 0.01 的 md5）完全相同，
                   且橫跨 >= 2 個資料集。
  notes_dup_group  adapter notes 內 dup_group=<X>（例如 ts_v1_v2：TotalSegmentator v1／v2 重疊）的同組記錄。
  notes_dup_of     adapter notes 內 dup_of=<dataset>:<case_id>：指向其他 adapter 的 case（例如 FLARE
                   PancancerCTSeg 的 case 對應 PanTS／KiTS／AMOS）；組員 = 目標（若在 manifest 內）+ 所有指向它的記錄。
notes 內的 src=<X>（來源前綴）只做統計，不形成群組。
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

_RE_GROUP = re.compile(r"(?:^|[;\s])dup_group=([^;\s]+)")
_RE_OF = re.compile(r"(?:^|[;\s])dup_of=([^;\s]+)")
_RE_SRC = re.compile(r"(?:^|[;\s])src=([^;\s]+)")

COLS = ["group_id", "basis", "uid", "dataset", "case_id", "n_in_group", "n_datasets", "fp"]


def header_fp_series(df: pd.DataFrame) -> pd.Series:
    """每列的指紋字串；讀不到 header／affine 的為 None。"""
    def one(r):
        if not r["hdr_ok"] or not r.get("affine_fp") or r["shape"] is None or r["spacing"] is None:
            return None
        sp = ",".join(f"{float(x):.2f}" for x in r["spacing"])
        return "%s|%s|%s|%s" % ("x".join(str(int(x)) for x in r["shape"]), sp, r["dtype"], r["affine_fp"])
    return df.apply(one, axis=1) if len(df) else pd.Series([], dtype=object)


def find_candidates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """回傳 (候選表, 統計)。df 為 manifest（read_table 後，shape／spacing 已還原為 list）。"""
    rows: list[dict] = []
    stats: dict = {"n_records": int(len(df))}
    uid = df["uid"] if "uid" in df.columns else df["dataset"] + "/" + df["case_id"].astype(str)
    df = df.assign(uid=uid)

    # 1. header 指紋（跨資料集）
    fp = header_fp_series(df)
    d = df.assign(fp=fp)
    d = d[d["fp"].notna()]
    ng = 0
    if len(d):
        g = d.groupby("fp")["dataset"].agg(["nunique", "size"])
        keep = g[(g["nunique"] >= 2)]
        for key, r in keep.iterrows():
            sub = d[d["fp"] == key]
            ng += 1
            for _, m in sub.iterrows():
                rows.append({"group_id": f"fp:{ng}", "basis": "header_fp", "uid": m["uid"], "dataset": m["dataset"],
                             "case_id": m["case_id"], "n_in_group": int(r["size"]), "n_datasets": int(r["nunique"]),
                             "fp": key})
    stats["header_fp_groups"] = ng
    stats["header_fp_records"] = sum(1 for r in rows if r["basis"] == "header_fp")

    # 2. notes：dup_group / dup_of / src
    notes = df["notes"].fillna("").astype(str)
    dg = notes.map(lambda s: (_RE_GROUP.search(s) or [None, None])[1])
    of = notes.map(lambda s: (_RE_OF.search(s) or [None, None])[1])
    sc = notes.map(lambda s: (_RE_SRC.search(s) or [None, None])[1])
    stats["notes_dup_group_records"] = int(dg.notna().sum())
    stats["notes_dup_of_records"] = int(of.notna().sum())
    stats["notes_src_records"] = int(sc.notna().sum())
    stats["notes_src_values"] = {k: int(v) for k, v in sc.dropna().value_counts().head(20).items()}
    n_dg = 0
    for key, sub in df[dg.notna()].groupby(dg[dg.notna()]):
        if len(sub) < 2:
            continue
        n_dg += 1
        for _, m in sub.iterrows():
            rows.append({"group_id": f"dup_group:{key}", "basis": "notes_dup_group", "uid": m["uid"],
                         "dataset": m["dataset"], "case_id": m["case_id"], "n_in_group": int(len(sub)),
                         "n_datasets": int(sub["dataset"].nunique()), "fp": None})
    stats["notes_dup_group_groups"] = n_dg
    by_uid = df.set_index("uid", drop=False)
    n_of, missing = 0, 0
    refs = df[of.notna()].assign(_t=of[of.notna()].str.replace(":", "/", n=1))
    for tgt, sub in refs.groupby("_t"):
        members = list(sub["uid"])
        in_m = tgt in by_uid.index
        if in_m:
            members = [tgt] + members
        else:
            missing += len(sub)
        if len(members) < 2:
            continue
        n_of += 1
        dss = {u.split("/", 1)[0] for u in members}
        for u in members:
            ds, _, cid = u.partition("/")
            rows.append({"group_id": f"dup_of:{tgt}", "basis": "notes_dup_of", "uid": u, "dataset": ds,
                         "case_id": cid, "n_in_group": len(members), "n_datasets": len(dss), "fp": None})
    stats["notes_dup_of_groups"] = n_of
    stats["notes_dup_of_target_missing_records"] = missing
    out = pd.DataFrame(rows, columns=COLS)
    stats["candidate_rows"] = int(len(out))
    by = out.groupby("basis")["group_id"].nunique().to_dict() if len(out) else {}
    stats["groups_by_basis"] = {k: int(v) for k, v in by.items()}
    return out, stats


def write_candidates(df: pd.DataFrame, out_dir: str) -> tuple[str, dict]:
    cand, stats = find_candidates(df)
    try:
        import pyarrow  # noqa: F401
        path = os.path.join(out_dir, "dup_candidates.parquet")
        cand.to_parquet(path, index=False)
    except Exception:  # noqa: BLE001
        path = os.path.join(out_dir, "dup_candidates.jsonl.gz")
        cand.to_json(path, orient="records", lines=True, compression="gzip", force_ascii=False)
    with open(os.path.join(out_dir, "dup_candidates.stats.json"), "w") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    return path, stats
