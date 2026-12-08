import numpy as np
import pandas as pd
import pytest

from fm.data.pool import select_pool, estimate_voxels, add_intensity_kind


def rec(ds, cid, split="train", orient="ok", lic=("NC",), labels=(), report_ref=None, shape=(100, 100, 100), spacing=(1.5, 1.5, 1.5)):
    return dict(uid=f"{ds}/{cid}", dataset=ds, case_id=cid, split=split, orient_flag=orient,
                license_flags=list(lic), label_sources=[{"name": "x", "kind": k, "provenance": "human", "path": ""} for k in labels],
                report_ref=report_ref, shape=list(shape), spacing=list(spacing), notes="")


def mk(rows):
    return pd.DataFrame(rows)


def cand(groups, basis="header_fp"):
    rows = []
    for i, g in enumerate(groups):
        for uid in g:
            ds = uid.split("/")[0]
            rows.append(dict(group_id=f"g{i}", basis=basis, uid=uid, dataset=ds, case_id=uid.split("/")[1]))
    return pd.DataFrame(rows)


def uids(df):
    return set(df["uid"])


def test_basic_filters_and_never_test():
    df = mk([
        rec("a", "1"), rec("a", "2", split="val"), rec("a", "3", split="test"), rec("a", "4", split="test_locked"),
        rec("a", "5", split="unassigned"), rec("a", "6", orient="affine_suspect"), rec("a", "7", orient="z_invalid"),
    ])
    p, st = select_pool(df, "ssl", exclude_dup=False)
    assert uids(p) == {"a/1"}
    p, st = select_pool(df, "ssl", include_val=True, exclude_dup=False)
    assert uids(p) == {"a/1", "a/2"}
    assert st["excluded_by_reason"]["orient_not_ok"] == 2
    assert st["excluded_by_reason"]["split_test"] == 2
    assert st["n_pool"] == 2 and st["pool_by_dataset"] == {"a": 2}
    # extra_filters 無法讓 test 進來
    p, _ = select_pool(df, "ssl", include_val=True, exclude_dup=False, extra_filters={"split": ["test", "test_locked", "train"]})
    assert uids(p) == {"a/1"}


def test_no_val_for_train():
    df = mk([rec("a", "1", lic=("no_val_for_train",)), rec("a", "2", split="val", lic=("no_val_for_train",))])
    p, st = select_pool(df, "ssl", include_val=True, exclude_dup=False)
    assert uids(p) == {"a/1"}
    assert st["excluded_by_reason"] == {"license_no_val_for_train": 1}


def test_ssl_allows_no_public_annotation_seg_does_not():
    df = mk([rec("flare_task4", "1", lic=("NC", "no_public_annotation")),
             rec("flare_task4", "2", lic=("NC", "no_public_annotation"), labels=("seg",)),
             rec("kits", "1", labels=("seg",)), rec("kits", "2", labels=()), rec("x", "1", labels=("cls",))])
    p, _ = select_pool(df, "ssl", exclude_dup=False)
    assert len(p) == 5
    p, st = select_pool(df, "seg", exclude_dup=False)
    assert uids(p) == {"kits/1"}
    assert st["excluded_by_reason"]["task_no_public_annotation"] == 2
    assert st["excluded_by_reason"]["task_no_label"] == 2


def test_rpt_requires_report():
    df = mk([rec("a", "1", labels=("report",)), rec("a", "2", labels=("vqa",)), rec("a", "3", report_ref="/r.txt"),
             rec("a", "4", labels=("seg",))])
    p, _ = select_pool(df, "rpt", exclude_dup=False)
    assert uids(p) == {"a/1", "a/2", "a/3"}


def test_dedup_abdomenatlas_over_pants_over_kits():
    df = mk([rec("abdomenatlas", "1"), rec("pants", "1"), rec("kits", "1"), rec("pants", "2"), rec("kits", "2")])
    c = cand([["abdomenatlas/1", "pants/1", "kits/1"], ["pants/2", "kits/2"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert uids(p) == {"abdomenatlas/1", "pants/2"}
    assert st["excluded_by_reason"]["dup_lower_priority"] == 3


def test_dedup_ctrate_family_ssl_vs_seg():
    df = mk([rec("ctrate", "1", labels=("cls",)), rec("radgenome", "1", labels=("seg", "report")),
             rec("ctrate_rexg", "1", labels=("seg", "report"))])
    c = cand([["ctrate/1", "radgenome/1", "ctrate_rexg/1"]])
    p, _ = select_pool(df, "ssl", dup_candidates=c)
    assert uids(p) == {"ctrate/1"}
    # seg：ctrate 無 seg 標註先被過濾，剩 rexg／radgenome 之間以標註較完整（rexg）優先
    p, _ = select_pool(df, "seg", dup_candidates=c)
    assert uids(p) == {"ctrate_rexg/1"}
    # 自訂優先序
    p, _ = select_pool(df, "ssl", dup_candidates=c, dup_priority=[["radgenome", "ctrate", "ctrate_rexg"]])
    assert uids(p) == {"radgenome/1"}


def test_dedup_ts_v2_over_v1_and_same_dataset_untouched():
    df = mk([rec("totalsegmentator_v1", "a"), rec("totalsegmentator_v1", "b"), rec("totalsegmentator_v2", "c")])
    c = cand([["totalsegmentator_v1/a", "totalsegmentator_v1/b", "totalsegmentator_v2/c"]], basis="notes_dup_group")
    p, _ = select_pool(df, "ssl", dup_candidates=c)
    assert uids(p) == {"totalsegmentator_v2/c"}
    # 同一資料集內多筆 header 指紋相同：不得互相刪除
    df2 = mk([rec("kits", "1"), rec("kits", "2"), rec("kits", "3")])
    c2 = cand([["kits/1", "kits/2", "kits/3"]])
    p, _ = select_pool(df2, "ssl", dup_candidates=c2)
    assert len(p) == 3


def test_dedup_header_fp_multi_member_conservative():
    df = mk([rec("abdomenatlas", "1"), rec("abdomenatlas", "2"), rec("pants", "1")])
    c = cand([["abdomenatlas/1", "abdomenatlas/2", "pants/1"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert len(p) == 3 and st["dup_groups_skipped_multi"] == 1
    p, _ = select_pool(df, "ssl", dup_candidates=c, max_dup_per_dataset=2)
    assert uids(p) == {"abdomenatlas/1", "abdomenatlas/2"}


def test_dedup_unrelated_datasets_and_filtered_keeper():
    # luna16 與 merlin 不在優先序清單：不處理；較高優先者若已被其他規則排除，低優先者不應被去重掉
    df = mk([rec("luna16", "1"), rec("merlin", "1"), rec("abdomenatlas", "1", orient="affine_suspect"), rec("pants", "1")])
    c = cand([["luna16/1", "merlin/1"], ["abdomenatlas/1", "pants/1"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert uids(p) == {"luna16/1", "merlin/1", "pants/1"}
    assert st["dup_unhandled_groups"] >= 1


def test_intensity_kind_and_exclude_windowed():
    df = mk([rec("ctrate", "1"), rec("merlin", "1")])
    p, _ = select_pool(df, "ssl", exclude_dup=False)
    assert set(p["intensity_kind"]) == {"hu"}  # CT-RATE 5 mm 實為 HU
    p, _ = select_pool(df, "ssl", exclude_dup=False, windowed_datasets=["ctrate"])
    assert dict(zip(p["dataset"], p["intensity_kind"])) == {"ctrate": "windowed_uint8", "merlin": "hu"}
    p, st = select_pool(df, "ssl", exclude_dup=False, windowed_datasets=["ctrate"], exclude_windowed=True)
    assert uids(p) == {"merlin/1"} and st["excluded_by_reason"] == {"windowed_excluded": 1}
    df["intensity_kind"] = ["windowed_uint8", "hu"]
    p, _ = select_pool(df, "ssl", exclude_dup=False, exclude_windowed=True)
    assert uids(p) == {"merlin/1"}


def test_extra_filters_forms():
    df = mk([rec("a", "1"), rec("b", "1"), rec("b", "2")])
    p, _ = select_pool(df, "ssl", exclude_dup=False, extra_filters={"dataset": "b"})
    assert len(p) == 2
    p, _ = select_pool(df, "ssl", exclude_dup=False, extra_filters=[{"dataset": ["a", "b"]}, lambda d: d["case_id"] == "1"])
    assert uids(p) == {"a/1", "b/1"}


def test_bad_task_and_estimate_voxels():
    with pytest.raises(ValueError):
        select_pool(mk([rec("a", "1")]), "foo")
    df = mk([rec("a", "1", shape=(100, 100, 100), spacing=(1.5, 1.5, 1.5)), rec("ctrate", "1", shape=(12345,), spacing=(0.7, 0.7, 5.0))])
    v = estimate_voxels(df, 1.5, shape_override={"ctrate": 1.5**3 * 1000})
    assert v.iloc[0] == pytest.approx(1e6) and v.iloc[1] == pytest.approx(1000)
    assert np.isnan(estimate_voxels(df).iloc[1])


# ---- 別名切分同步 ----
def test_alias_sync_strictest_and_unmatched():
    df = mk([
        rec("ctrate", "a"), rec("ctrate", "b", split="val"), rec("ctrate", "c", split="test_locked"), rec("ctrate", "d"),
        rec("radgenome", "a"), rec("radgenome", "b"), rec("radgenome", "c"), rec("radgenome", "zz"),
        rec("ctrate_rexg", "a"), rec("ctrate_rexg", "c"),                      # rexg 自己說 train，但 ctrate 是 test_locked
        rec("ctrate_rexg", "d", split="val"),                                  # rexg val -> 同影像在 ctrate 也要變 val
        rec("ctrate_rexg", "nomatch"),
    ])
    p, st = select_pool(df, "ssl", exclude_dup=False, include_val=True)
    ids = uids(p)
    assert "ctrate_rexg/c" not in ids and "radgenome/c" not in ids and "ctrate/c" not in ids
    assert "radgenome/zz" not in ids and "ctrate_rexg/nomatch" not in ids
    a = st["alias_sync"]
    assert a["by_reason"]["alias_no_owner_match"] == 2
    assert a["transitions"]["train->test_locked"] == 2
    # include_val=False：val 者（含 rexg d 帶動的 ctrate d）排除
    p2, _ = select_pool(df, "ssl", exclude_dup=False)
    assert "ctrate/d" not in uids(p2) and "ctrate_rexg/a" in uids(p2)
    # 關閉同步時維持原行為
    p3, st3 = select_pool(df, "ssl", exclude_dup=False, sync_alias=False)
    assert "ctrate_rexg/c" in uids(p3) and st3["alias_sync"] == {}


def test_alias_sync_no_downgrade_and_test_never_in_pool():
    df = mk([rec("ctrate", "a"), rec("ctrate_rexg", "x", split="val"), rec("radgenome", "q", split="test")])
    p, st = select_pool(df, "ssl", exclude_dup=False, include_val=True)
    assert uids(p) == {"ctrate/a"}  # rexg/x 在 ctrate 無對應 -> unassigned
    from fm.data.pool import sync_alias_splits
    out, info = sync_alias_splits(df)
    s = dict(zip(out["uid"], out["split"]))
    assert s["ctrate_rexg/x"] == "unassigned" and s["radgenome/q"] == "test"


# ---- 去重優先序補充 ----
def test_dedup_chain_msd_flare_ctspine():
    df = mk([rec("msd", "1"), rec("flare_task4", "1", lic=("NC", "no_public_annotation")), rec("flare_pancancer", "1"),
             rec("ctspine1k", "1"), rec("cads", "1"), rec("amos22", "1")])
    c = cand([["msd/1", "flare_task4/1", "flare_pancancer/1", "ctspine1k/1"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert uids(p) == {"msd/1", "cads/1", "amos22/1"}
    assert st["excluded_by_reason"]["dup_lower_priority"] == 3


def test_dedup_seg_never_flare_task4_and_keeps_pancancer_vs_msd():
    df = mk([rec("msd", "1", labels=("seg",)), rec("flare_task4", "1", lic=("no_public_annotation",), labels=("seg",)),
             rec("flare_pancancer", "1", labels=("seg",)), rec("flare_pancancer", "2", labels=("seg",)),
             rec("flare_task4", "2", lic=("no_public_annotation",), labels=("seg",))])
    c = cand([["msd/1", "flare_task4/1", "flare_pancancer/1"], ["flare_task4/2", "flare_pancancer/2"]])
    p, _ = select_pool(df, "seg", dup_candidates=c)
    assert "flare_task4/1" not in uids(p) and "flare_task4/2" not in uids(p)
    assert uids(p) == {"msd/1", "flare_pancancer/2"}


def test_dedup_multi_in_same_dataset_still_skipped():
    df = mk([rec("msd", "1"), rec("flare_task4", "1"), rec("flare_task4", "2")])
    c = cand([["msd/1", "flare_task4/1", "flare_task4/2"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert len(p) == 3 and st["dup_groups_skipped_multi"] == 1


def test_dedup_never_within_same_dataset_and_unlisted_ignored():
    df = mk([rec("msd", "1"), rec("msd", "2"), rec("luna16", "1"), rec("flare_pancancer", "1")])
    c = cand([["msd/1", "msd/2"], ["luna16/1", "flare_pancancer/1"]])
    p, st = select_pool(df, "ssl", dup_candidates=c)
    assert len(p) == 4


# ---- val 洩漏防護：dup_of_heldout ----
def test_dup_of_heldout_excludes_train_with_val_or_test_member():
    df = mk([rec("pants", "1"), rec("abdomenatlas", "1", split="val"),          # 組 0：train pants + val abdomenatlas
             rec("kits", "1"), rec("msd", "1", split="test_locked"),            # 組 1：train kits + test_locked msd
             rec("amos22", "1"), rec("luna16", "1", split="test"),              # 組 2：train amos22 + test luna16（luna16 不在去重清單）
             rec("cads", "1"), rec("cads", "2"),                                # 組 3：純 train
             rec("lumos", "1")])                                                # 無群組
    c = cand([["pants/1", "abdomenatlas/1"], ["kits/1", "msd/1"], ["amos22/1", "luna16/1"], ["cads/1", "cads/2"]])
    p, st = select_pool(df, "ssl", include_val=False, dup_candidates=c)
    assert uids(p) == {"cads/1", "cads/2", "lumos/1"}
    assert st["excluded_by_reason"]["dup_of_heldout"] == 3
    assert st["excluded_by_reason_dataset"]["dup_of_heldout"] == {"pants": 1, "kits": 1, "amos22": 1}


def test_dup_of_heldout_not_applied_when_include_val_and_never_test():
    df = mk([rec("pants", "1"), rec("abdomenatlas", "1", split="val"), rec("kits", "1"), rec("msd", "1", split="test")])
    c = cand([["pants/1", "abdomenatlas/1"], ["kits/1", "msd/1"]])
    p, st = select_pool(df, "ssl", include_val=True, dup_candidates=c)
    assert "dup_of_heldout" not in st["excluded_by_reason"]
    assert "msd/1" not in uids(p)                      # test 永遠不進池
    assert {"abdomenatlas/1", "kits/1"} <= uids(p)     # 高優先序者保留；pants/1 由一般去重處理


def test_dup_of_heldout_independent_of_priority_and_orient_of_heldout_member():
    # heldout 成員不在優先序清單（luna16）、且本身 orient 不 ok：train 成員仍須排除
    df = mk([rec("amos22", "1"), rec("luna16", "1", split="val", orient="flip")])
    c = cand([["amos22/1", "luna16/1"]])
    p, st = select_pool(df, "ssl", include_val=False, dup_candidates=c)
    assert len(p) == 0 and st["excluded_by_reason"]["dup_of_heldout"] == 1
    # 無 dup_candidates 時不報錯，記錄略過
    p2, st2 = select_pool(df, "ssl", include_val=False, exclude_dup=False, dup_candidates=pd.DataFrame(
        columns=["group_id", "basis", "uid", "dataset", "case_id"]))
    assert uids(p2) == {"amos22/1"}


def test_dup_of_heldout_same_dataset_group_and_alias_sync():
    # 同資料集內 train／val 同群也排除；別名 radgenome 的 val 透過同步後的 split 一併生效
    df = mk([rec("ctrate", "a"), rec("radgenome", "a", split="val"), rec("cads", "1"), rec("cads", "2", split="val")])
    c = cand([["ctrate/a", "radgenome/a"], ["cads/1", "cads/2"]])
    p, st = select_pool(df, "ssl", include_val=False, dup_candidates=c)
    assert len(p) == 0 or uids(p) == set()
    assert st["excluded_by_reason_dataset"].get("dup_of_heldout", {}).get("cads") == 1


def test_source_corrupt_exclusion_file(tmp_path):
    f = tmp_path / "ex.txt"
    f.write_text("# 註解\ncads/1  # 行尾註解\n\nlumos/9\n")
    df = mk([rec("cads", "1"), rec("cads", "2"), rec("lumos", "1"), rec("cads", "3", split="val")])
    p, st = select_pool(df, "ssl", exclude_dup=False, exclude_uids_file=str(f))
    assert uids(p) == {"cads/2", "lumos/1"}
    assert st["excluded_by_reason"]["source_corrupt"] == 1 and st["source_corrupt_listed"] == 2
    # 檔案不存在 -> 略過
    p2, st2 = select_pool(df, "ssl", exclude_dup=False, exclude_uids_file=str(tmp_path / "none.txt"))
    assert "cads/1" in uids(p2) and "source_corrupt" not in st2["excluded_by_reason"]
    # val 池也適用
    p3, _ = select_pool(df, "ssl", include_val=True, exclude_dup=False, exclude_uids_file=str(f))
    assert "cads/1" not in uids(p3) and "cads/3" in uids(p3)


def test_default_exclude_file_has_real_uid_format():
    from fm.data.pool import DEFAULT_EXCLUDE_UIDS, load_exclude_uids
    u = load_exclude_uids()
    if u:
        assert all("/" in x for x in u) and "totalsegmentator_v1/s0864" in u
