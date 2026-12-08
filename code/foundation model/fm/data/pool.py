"""預訓練／下游資料池選擇：從 manifest (ALL.parquet) 依任務、切分、授權與去重規則挑出可用記錄。

規則摘要（順序即「排除原因」的記錄順序，每筆只記第一個命中的原因）：
 -1. 來源檔損毀清單（exclude_uids_file，預設 <專案根>/configs/data/exclude_uids.txt，每行一個 uid，# 註解；檔案不存在就略過）
     -> source_corrupt（最先判斷，所有任務／切分皆適用，stats['source_corrupt_listed'] 記錄清單筆數）
  0. 別名切分同步（sync_alias_splits，在所有排除規則之前）：ctrate／radgenome／ctrate_rexg 共用同一批 CT-RATE
     影像（case_id 相同即同一影像）。同一影像的所有記錄 split 取最嚴格者（test_locked > test > val > unassigned > train）；
     別名（radgenome／ctrate_rexg）在 ctrate 找不到對應影像者標 unassigned。stats['alias_sync'] 記錄筆數與原因。
  1. orient_flag != 'ok'                          -> orient_not_ok
  2. split 為 test / test_locked                    -> split_test（永遠排除，不可由參數關閉）
  3. license_flags 含 no_val_for_train 且 split!=train -> license_no_val_for_train
  4. split 不在允許集合（train；include_val 時加 val）-> split_not_allowed（含 unassigned）
  5. task 專屬：
       ssl: 不排除 no_public_annotation（只用 raw image）
       seg: 無 seg 標註（label_sources 空或沒有 kind=='seg'）-> task_no_label；
            license 含 no_public_annotation（例如 flare_task4）-> task_no_public_annotation
       rpt: 沒有 report／vqa 標註且 report_ref 為空 -> task_no_label
  6. exclude_windowed=True 時排除 intensity_kind=='windowed_uint8'
  7. extra_filters（callable(df)->bool mask、{欄位: 值或值清單} dict，或兩者的 list）-> extra_filter
  7b. include_val=False 且有 dup_candidates 時（val 洩漏防護，明確規則，不依賴去重優先序）：
     某記錄的指紋群組（dup_candidates 同 group_id）中，只要有**任何成員**（不論資料集、不論該成員是否通過其他排除規則）
     的 split 屬於 val／test／test_locked（以別名同步後的 split 為準），該記錄一律排除 -> dup_of_heldout。
     （同一資料集內也適用；去重 8. 之前先做，所以被保留的高優先序記錄也不會因同群有 heldout 而殘留。）
  8. exclude_dup=True：依 dup_candidates 的群組，於同群內只保留優先序較高的資料集（見 DEFAULT_DUP_PRIORITY）
       -> dup_lower_priority
     去重只動「優先序清單內」的資料集；同一資料集內的記錄絕不因去重被刪；不在清單內的資料集（例如 luna16、merlin）
     不處理，只在 stats['dup_unhandled_groups'] 計數。清單已涵蓋 flare_task4／flare_pancancer／msd／ctspine1k／cads 等。

CT-RATE 5 mm 版的實測（docs/ctrate_quantization.md）：npz 內的 `hu` 是 blosc2 打包的 int16 **真 HU**，
不是視窗量化 uint8；manifest 的 dtype='uint8'／shape=[flat 長度] 是讀 npz 外層位元組的假象，不可據以判斷強度。
因此 intensity_kind 預設全部 'hu'；若 df 已有 intensity_kind 欄位則沿用，或以 windowed_datasets 指定。
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

DEFAULT_EXCLUDE_UIDS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                    "configs", "data", "exclude_uids.txt")
DEFAULT_DUP_INDEX = "/mnt/shared/p01/Tony/fm_index/dup_candidates.parquet"

# 優先序：list 內越前面越優先保留。每個 family 獨立處理（family 內同指紋群組只留一份）。
# 原始公開資料集優先於彙整集（CADS、FLARE 在最後）。
_CT_RATE_SSL = ["ctrate", "radgenome", "ctrate_rexg"]
_CT_RATE_ANN = ["ctrate_rexg", "radgenome", "ctrate"]  # 標註較完整者優先
SSL_DUP_CHAIN = ["abdomenatlas", "pants", "kits", "msd", "amos22", "totalsegmentator_v2",
                 "totalsegmentator_v1", "ctspine1k", "verse", "ribfrac", "cads",
                 "flare_task4", "flare_pancancer"]
# seg：flare_task4 無公開標註，本來就不會進 seg 池（先於去重被排除），此處仍列出以保持清單一致。
SEG_DUP_CHAIN = ["abdomenatlas", "pants", "kits", "msd", "amos22", "totalsegmentator_v2",
                 "totalsegmentator_v1", "ctspine1k", "verse", "ribfrac", "cads",
                 "flare_pancancer", "flare_task4"]
DEFAULT_DUP_PRIORITY: dict[str, list[list[str]]] = {
    "ssl": [SSL_DUP_CHAIN, _CT_RATE_SSL],
    "seg": [SEG_DUP_CHAIN, _CT_RATE_ANN],
    "rpt": [SEG_DUP_CHAIN, _CT_RATE_ANN],
}

# 別名資料集 -> owner（與 fm.data.cache.ALIAS_OWNER 一致；此處獨立定義避免 pool 依賴 cache 的重型 import）
ALIAS_OWNER = {"radgenome": "ctrate", "ctrate_rexg": "ctrate"}
_SPLIT_STRICTNESS = {"train": 0, "unassigned": 1, "val": 2, "test": 3, "test_locked": 4}

_TASKS = ("ssl", "seg", "rpt")
_TEST_SPLITS = ("test", "test_locked")


def load_exclude_uids(path: str | os.PathLike | None = None) -> set:
    """讀來源損毀 uid 清單（每行一個；# 之後為註解；空行略過）。檔案不存在回傳空集合。"""
    path = DEFAULT_EXCLUDE_UIDS if path is None else path
    if not os.path.exists(path):
        return set()
    out = set()
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                out.add(line)
    return out


def _flags(v) -> set:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return set()
    return set(v)


def _kinds(v) -> set:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return set()
    return {d.get("kind") for d in v if isinstance(d, dict)}


def add_intensity_kind(df: pd.DataFrame, windowed_datasets: Iterable[str] = ()) -> pd.DataFrame:
    """補 intensity_kind 欄：已有則沿用；否則 windowed_datasets 內為 'windowed_uint8'，其餘 'hu'。"""
    df = df.copy()
    wd = set(windowed_datasets)
    if "intensity_kind" not in df.columns:
        df["intensity_kind"] = np.where(df["dataset"].isin(wd), "windowed_uint8", "hu")
    else:
        df["intensity_kind"] = df["intensity_kind"].fillna("hu")
        if wd:
            df.loc[df["dataset"].isin(wd), "intensity_kind"] = "windowed_uint8"
    return df


def _apply_extra(df: pd.DataFrame, extra_filters) -> pd.Series:
    ok = pd.Series(True, index=df.index)
    if extra_filters is None:
        return ok
    items = extra_filters if isinstance(extra_filters, (list, tuple)) else [extra_filters]
    for f in items:
        if callable(f):
            m = f(df)
            ok &= pd.Series(np.asarray(m, dtype=bool), index=df.index)
        elif isinstance(f, Mapping):
            for col, val in f.items():
                if isinstance(val, (list, tuple, set)):
                    ok &= df[col].isin(list(val))
                else:
                    ok &= df[col] == val
        else:
            raise TypeError(f"extra_filters 不支援 {type(f)}")
    return ok


def _load_dup(dup_candidates) -> pd.DataFrame | None:
    if dup_candidates is None:
        if os.path.exists(DEFAULT_DUP_INDEX):
            return pd.read_parquet(DEFAULT_DUP_INDEX)
        return None
    if isinstance(dup_candidates, (str, os.PathLike)):
        return pd.read_parquet(dup_candidates)
    return dup_candidates


def _dedup_drop_uids(
    cand: pd.DataFrame,
    surviving: pd.DataFrame,
    priority: Sequence[Sequence[str]],
    max_per_dataset: int,
) -> tuple[set, dict]:
    """回傳要丟掉的 uid 集合與統計。cand 只看 surviving 內存在的 uid（先過濾再去重，確保保留者一定可用）。"""
    info = {"dup_unhandled_groups": 0, "dup_groups_considered": 0, "dup_groups_skipped_multi": 0}
    rank: dict[str, tuple[int, int]] = {}
    for fi, fam in enumerate(priority):
        for ri, ds in enumerate(fam):
            rank[ds] = (fi, ri)
    c = cand[cand["uid"].isin(set(surviving["uid"]))]
    drop: set = set()
    if len(c) == 0:
        return drop, info
    for gid, sub in c.groupby("group_id", sort=False):
        basis = sub["basis"].iloc[0]
        ds_counts = Counter(sub["dataset"])
        if len(ds_counts) < 2:
            continue
        fam_ds = {d for d in ds_counts if d in rank}
        if not fam_ds:
            info["dup_unhandled_groups"] += 1
            continue
        info["dup_groups_considered"] += 1
        # 指紋群組：若同一資料集在群內有多筆（只是規格相同、並非同一影像的可能性高），保守起見不去重
        if basis == "header_fp" and any(ds_counts[d] > max_per_dataset for d in fam_ds):
            info["dup_groups_skipped_multi"] += 1
            continue
        for fi in {rank[d][0] for d in fam_ds}:
            members = [d for d in fam_ds if rank[d][0] == fi]
            if len(members) < 2:
                continue
            best = min(members, key=lambda d: rank[d][1])
            for ds in members:
                if ds != best:
                    drop.update(sub.loc[sub["dataset"] == ds, "uid"])
    return drop, info


def _heldout_dup_uids(cand: pd.DataFrame, df: pd.DataFrame) -> set:
    """回傳「所屬指紋群組內有成員在 val／test／test_locked」的所有 uid（含 heldout 成員自己；呼叫端只用在 train 候選上）。
    成員的 split 取自 df（別名同步後）；不在 df 內的成員無法判斷，略過。"""
    held = set(df.loc[df["split"].isin(("val",) + _TEST_SPLITS), "uid"])
    if not held or cand is None or len(cand) == 0:
        return set()
    gids = set(cand.loc[cand["uid"].isin(held), "group_id"])
    return set(cand.loc[cand["group_id"].isin(gids), "uid"]) - held


def sync_alias_splits(df: pd.DataFrame, alias_owner: Mapping[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """別名切分同步（防洩漏）：共用同一影像（owner 與其別名資料集，以 case_id 對應）的記錄，split 取最嚴格者。

    嚴格度：test_locked > test > val > unassigned > train。別名記錄在 owner 找不到同 case_id 者 -> unassigned。
    回傳 (新 df, info)；info 記錄各項被改動的筆數（by_reason、by_dataset、轉換矩陣）。
    """
    alias_owner = ALIAS_OWNER if alias_owner is None else alias_owner
    df = df.copy()
    info: dict[str, Any] = {"changed": 0, "by_reason": {}, "by_dataset": {}, "transitions": {}}
    if df.empty:
        return df, info
    orig = df["split"].copy()
    new = df["split"].copy()
    rank = df["split"].map(lambda x: _SPLIT_STRICTNESS.get(x, 1))
    inv = {v: k for k, v in _SPLIT_STRICTNESS.items()}
    reason = pd.Series("", index=df.index, dtype=object)
    for owner in sorted(set(alias_owner.values())):
        members = [d for d, o in alias_owner.items() if o == owner] + [owner]
        sub = df[df["dataset"].isin(members)]
        if sub.empty:
            continue
        cid = sub["case_id"].astype(str)
        has_owner = set(cid[sub["dataset"] == owner])
        best = rank[sub.index].groupby(cid).transform("max")
        for idx in sub.index:
            ds = df.at[idx, "dataset"]
            c = str(df.at[idx, "case_id"])
            if ds != owner and c not in has_owner:
                tgt, why = _SPLIT_STRICTNESS["unassigned"], "alias_no_owner_match"
                tgt = tgt if rank[idx] <= tgt or rank[idx] <= _SPLIT_STRICTNESS["val"] else int(rank[idx])  # test／test_locked 不降級
            else:
                tgt, why = int(best[idx]), "alias_strictest_split"
            if tgt != rank[idx]:
                new[idx] = inv[tgt]
                reason[idx] = why
    df["split"] = new
    ch = df["split"] != orig
    info["changed"] = int(ch.sum())
    info["by_reason"] = {k: int(v) for k, v in Counter(reason[ch]).items()}
    info["by_dataset"] = {k: int(v) for k, v in Counter(df.loc[ch, "dataset"]).items()}
    info["transitions"] = {f"{a}->{b}": int(v) for (a, b), v in Counter(zip(orig[ch], df.loc[ch, "split"])).most_common()}
    return df, info


def select_pool(
    df: pd.DataFrame,
    task: str = "ssl",
    include_val: bool = False,
    exclude_dup: bool = True,
    extra_filters=None,
    *,
    dup_candidates=None,
    dup_priority: Sequence[Sequence[str]] | None = None,
    max_dup_per_dataset: int = 1,
    exclude_windowed: bool = False,
    windowed_datasets: Iterable[str] = (),
    sync_alias: bool = True,
    alias_owner: Mapping[str, str] | None = None,
    exclude_uids_file: str | os.PathLike | None = None,
) -> tuple[pd.DataFrame, dict]:
    """挑出資料池。回傳 (pool_df, stats)。pool_df 保留原欄位並新增 intensity_kind；index 重設。

    dup_candidates: DataFrame／parquet 路徑／None（None 時若 taipei1 預設路徑存在則讀，否則略過去重並記於 stats）。
    dup_priority: list of families；預設依 task 取 DEFAULT_DUP_PRIORITY。
    max_dup_per_dataset: header 指紋群組內，優先序清單內資料集若有超過此數量的成員，視為「規格巧合」不去重。
    """
    if task not in _TASKS:
        raise ValueError(f"task 必須是 {_TASKS}")
    df = add_intensity_kind(df, windowed_datasets).reset_index(drop=True)
    if "uid" not in df.columns:
        df["uid"] = df["dataset"] + "/" + df["case_id"].astype(str)
    n0 = len(df)
    alias_info: dict = {}
    if sync_alias:
        df, alias_info = sync_alias_splits(df, alias_owner)

    reason = pd.Series("", index=df.index, dtype=object)

    def mark(mask, name):
        m = mask & (reason == "")
        reason[m] = name

    bad_uids = load_exclude_uids(exclude_uids_file)
    mark(df["uid"].isin(bad_uids), "source_corrupt")
    lic = df["license_flags"].map(_flags)
    mark(df["orient_flag"] != "ok", "orient_not_ok")
    mark(df["split"].isin(_TEST_SPLITS), "split_test")
    mark(lic.map(lambda s: "no_val_for_train" in s) & (df["split"] != "train"), "license_no_val_for_train")
    allowed = ["train"] + (["val"] if include_val else [])
    mark(~df["split"].isin(allowed), "split_not_allowed")

    kinds = df["label_sources"].map(_kinds)
    if task == "seg":
        mark(lic.map(lambda s: "no_public_annotation" in s), "task_no_public_annotation")
        mark(~kinds.map(lambda k: "seg" in k), "task_no_label")
    elif task == "rpt":
        has_ref = df["report_ref"].notna() if "report_ref" in df.columns else pd.Series(False, index=df.index)
        mark(~(kinds.map(lambda k: bool(k & {"report", "vqa"})) | has_ref), "task_no_label")
    if exclude_windowed:
        mark(df["intensity_kind"] == "windowed_uint8", "windowed_excluded")
    mark(~_apply_extra(df, extra_filters), "extra_filter")

    stats: dict[str, Any] = {"task": task, "include_val": include_val, "n_input": n0}
    dup_info: dict = {}
    cand = _load_dup(dup_candidates) if (exclude_dup or not include_val) else None
    if not include_val:
        if cand is None:
            stats["dup_of_heldout"] = "skipped: no dup_candidates available"
        else:
            mark(df["uid"].isin(_heldout_dup_uids(cand, df)), "dup_of_heldout")
    if exclude_dup:
        if cand is None:
            stats["dedup"] = "skipped: no dup_candidates available"
        else:
            surv = df[reason == ""]
            prio = dup_priority if dup_priority is not None else DEFAULT_DUP_PRIORITY[task]
            drop, dup_info = _dedup_drop_uids(cand, surv, prio, max_dup_per_dataset)
            mark(df["uid"].isin(drop), "dup_lower_priority")
    stats["source_corrupt_listed"] = len(bad_uids)
    stats.update(dup_info)
    stats["alias_sync"] = alias_info

    pool = df[reason == ""].reset_index(drop=True)
    excl = reason[reason != ""]
    stats["n_pool"] = int(len(pool))
    stats["excluded_by_reason"] = {k: int(v) for k, v in Counter(excl).most_common()}
    stats["excluded_by_reason_dataset"] = {
        r: {k: int(v) for k, v in Counter(df.loc[excl.index[excl == r], "dataset"]).most_common()}
        for r in stats["excluded_by_reason"]
    }
    stats["pool_by_dataset"] = {k: int(v) for k, v in pool["dataset"].value_counts().items()}
    return pool, stats


def estimate_voxels(df: pd.DataFrame, target_mm: float = 1.5, shape_override: Mapping[str, float] | None = None) -> pd.Series:
    """估計重採樣到 target_mm 等向後的體素數。shape×spacing 為物理尺寸（mm）；各軸順序不影響乘積。

    CT-RATE 家族 manifest 的 shape 是 npz 外層位元組長度（長度為 1 的 list），無法換算；
    shape_override={dataset: 平均物理體積 mm^3} 提供這類資料集的估計值，否則該列為 NaN。
    """
    out = np.full(len(df), np.nan)
    for i, (ds, sh, sp) in enumerate(zip(df["dataset"], df["shape"], df["spacing"])):
        if shape_override and ds in shape_override:
            out[i] = shape_override[ds] / target_mm**3
            continue
        if sh is None or sp is None or len(sh) != 3 or len(sp) != 3:
            continue
        out[i] = float(np.prod([float(a) * float(b) for a, b in zip(sh, sp)])) / target_mm**3
    return pd.Series(out, index=df.index)
