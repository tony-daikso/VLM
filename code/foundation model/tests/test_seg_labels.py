import json
import os

import numpy as np
import pytest

from fm.seg import labels as L
from fm.seg.labels import DATASETS, NODES, LabelSpace, resolve_dataset

S1, S2 = LabelSpace(NODES, 1), LabelSpace(NODES, 2)


def test_tree_integrity_and_tiers():
    assert len({n.name for n in NODES}) == len(NODES)
    assert S1.n_classes == len(S1.leaf_names) + 1
    assert S2.n_classes > S1.n_classes                      # tier-2 多出肝段/胰部位/心腔/L6...
    assert "liver_segment_1" in S2.leaf_names and "liver_segment_1" not in S1.leaf_names
    assert "liver_parenchyma" in S1.leaf_names and "liver_parenchyma" not in S2.leaf_names   # 被肝段取代
    assert S1.leaves("liver") == ["liver_parenchyma", "liver_tumor"]
    assert S1.leaves("liver_segment_3") is None             # 收合
    assert set(S1.leaves("lung")) == {"lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                                      "lung_middle_lobe_right", "lung_lower_lobe_right"}
    assert len(S1.leaves("rib")) == 24 and len(S1.leaves("vertebrae")) == 26   # C7+T12+L5+S1+sacrum


def test_ts_class_counts_and_nodes_known():
    assert len(L._ts_names(2)) == 117 and len(set(L._ts_names(2))) == 117
    assert len(L._ts_names(1)) == 104 and len(set(L._ts_names(1))) == 104
    for name, ds in DATASETS.items():
        ids = [l["id"] for l in ds["labels"]]
        assert len(ids) == len(set(ids)), name
        for lab in ds["labels"]:
            for n in lab["nodes"]:
                assert n == L.LESION_ANY or n in S2.nodes, (name, lab["name"], n)


@pytest.mark.parametrize("name", [n for n, d in DATASETS.items() if d["labels"]])
def test_every_dataset_resolves_with_disjoint_direct_leaves(name):
    for sp in (S1, S2):
        g = resolve_dataset(name, sp, ignore_policy=True, allow_pending=True)
        assert g.G.shape == (g.K + 1, sp.n_classes)
        assert g.lut.max() <= g.K
        assert g.G[:, 0].tolist() == [1.0] + [0.0] * g.K        # 背景只屬於 g=0


def test_policy_and_pending_rejected():
    with pytest.raises(PermissionError):
        resolve_dataset("flare_task4_pubann")                    # Task4 公開標註禁訓練
    with pytest.raises(ValueError):
        resolve_dataset("han_seg")                               # 名稱未取得
    assert DATASETS["amos22"]["policy"]["heldout_splits"] == ["val"]
    assert "Validation-Public" in DATASETS["pancancer_lesion"]["policy"]["note"]


def test_amos_is_a_partition():
    g = resolve_dataset("amos22", S1)
    assert g.K == 15
    assert (g.G.sum(0) == 1).all()                               # 每個葉（含背景）恰屬一個群組
    liver = g.group_names.index("liver")
    leaves = {S1.leaf_names[c - 1] for c in np.where(g.G[liver])[0]}
    assert leaves == {"liver_parenchyma", "liver_tumor", "hepatic_vessel"}   # 吸收病灶/肝內血管


def test_msd_liver_keeps_tumor_separate():
    g = resolve_dataset("msd_task03_liver", S1)
    liver, tumor = g.group_names.index("liver"), g.group_names.index("tumor")
    assert [S1.leaf_names[c - 1] for c in np.where(g.G[liver])[0]] == ["liver_parenchyma"]
    assert [S1.leaf_names[c - 1] for c in np.where(g.G[tumor])[0]] == ["liver_tumor"]
    # 未標註的所有器官都在 g=0（marginal）
    assert g.G[0, S1.leaf_index["spleen"]] == 1


def test_ts_absorption_only_for_whole_host_groups():
    g = resolve_dataset("totalsegmentator_v2", S1)
    leaves = lambda nm: {S1.leaf_names[c - 1] for c in np.where(g.G[g.group_names.index(nm)])[0]}
    assert leaves("kidney_left") == {"kidney_left"}                    # 單側腎不吸收 kidney_tumor（避免共享葉）
    assert leaves("lung_upper_lobe_left") == {"lung_upper_lobe_left"}   # 單一肺葉不吸收結節
    assert leaves("liver") >= {"liver_parenchyma", "liver_tumor", "hepatic_vessel"}   # 整個肝 -> 吸收
    assert leaves("colon") >= {"colon", "rectum", "colon_tumor"}
    assert leaves("kidney_cyst_left") == {"kidney_cyst_left"}


@pytest.mark.parametrize("name", [n for n, d in DATASETS.items() if d["labels"]])
def test_groups_are_mutually_exclusive(name):
    """迴歸測試：群組共享葉會讓網路免於分辨（left kidney Dice 0 的根因）。"""
    for sp in (S1, S2):
        g = resolve_dataset(name, sp, ignore_policy=True, allow_pending=True)
        assert (g.G.sum(0) <= 1).all(), name


def test_tier_collapse_drops_fine_labels():
    g1 = resolve_dataset("verse", S1); g2 = resolve_dataset("verse", S2)
    assert "vertebra_L6" in g1.dropped and "vertebra_L6" not in g2.dropped
    v1 = resolve_dataset("totalsegmentator_v1", S1)
    assert "heart_atrium_left" in v1.dropped       # tier1 的 heart 是葉；v1 心腔被丟棄 -> 與背景合併而非誤當 heart
    assert v1.G[0, S1.leaf_index["heart"]] == 1


def test_pancancer_binary_lesion_is_union_of_lesion_leaves():
    g = resolve_dataset("pancancer_lesion", S1)
    on = {S1.leaf_names[c - 1] for c in np.where(g.G[1])[0]}
    assert {"liver_tumor", "kidney_tumor", "lung_nodule", "lesion_unspecified"} <= on
    assert all(S1.nodes[k].cat == "lesion" for k in on)
    assert g.bg_weight < 1


def test_coverage_finds_gaps():
    cov = L.coverage(S1)
    assert cov["spleen"] and "amos22" in cov["spleen"]
    assert "abdomenatlas3" in cov["celiac_trunk"] and "pants" in cov["celiac_trunk"]
    assert "totalsegmentator_v1" in cov["pulmonary_artery"]


def test_json_in_sync_with_python():
    d = L.export_json("/tmp/_labelmap_check") if False else None  # 不污染 /tmp；改用暫存目錄
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        L.export_json(td)
        for f in ("canonical.json", "datasets.json"):
            assert json.load(open(os.path.join(td, f))) == json.load(open(os.path.join(L.CONFIG_DIR, f))), \
                f"{f} 與 labels.py 不同步，請重跑 scripts/m3_build_label_map.py"
    sp, ds = L.load_json()
    assert sp.leaf_names == S1.leaf_names
    g = resolve_dataset("amos22", sp, ds)
    assert g.K == 15


def test_lr_check_detects_flipped_volume():
    from fm.seg.lrcheck import check_lr, lr_pairs
    g = resolve_dataset("amos22", S1)
    pairs = lr_pairs(g, S1)
    names = {(g.group_names[a], g.group_names[b]) for a, b in pairs}
    assert ("left kidney", "right kidney") in names and ("left adrenal gland", "right adrenal gland") in names
    m = np.zeros((40, 20, 20), np.int16)
    m[28:36, 5:12, 5:12] = 2    # right kidney（id 2）在 x 較大（RAS：+x = 右）
    m[4:12, 5:12, 5:12] = 3     # left kidney（id 3）
    ok = check_lr(m, g, S1)
    assert ok and all(r["ok"] for r in ok)
    bad = check_lr(np.flip(m, 0), g, S1)
    assert bad and not any(r["ok"] for r in bad)


def test_abdomenatlas_and_cads_resolve_and_tier2_parent_child():
    for sp in (S1, S2):
        for n in ("abdomenatlas3", "cads", "merlinplus_organs44", "pants"):
            g = resolve_dataset(n, sp)
            assert g.K > 20
    g2 = resolve_dataset("abdomenatlas3", S2)
    assert "liver(被更細標籤完全涵蓋)" in g2.dropped          # tier 2：肝段取代整個 liver 群組
    g1 = resolve_dataset("abdomenatlas3", S1)
    assert "liver_segment_3" in g1.dropped and "liver" in g1.group_names
    c = L.DATASETS["cads"]
    assert c["unmapped_native_count"] + len(c["labels"]) == 167
    ids = [l["id"] for l in c["labels"]]
    assert len(ids) == len(set(ids)) and max(ids) < 1000


def test_still_rejects_partial_overlap():
    import copy
    ds = copy.deepcopy(DATASETS)
    ds["amos22"]["labels"].append({"id": 99, "name": "bad", "nodes": ["spleen", "stomach"]})
    ds["amos22"]["labels"].append({"id": 98, "name": "bad2", "nodes": ["stomach", "aorta"]})
    with pytest.raises(ValueError):
        resolve_dataset("amos22", S1, datasets=ds)


def test_cancerverse_lesion_only_labels():
    g = resolve_dataset("cancerverse", S1)
    assert g.K == 13
    liver = g.group_names.index("liver_lesion")
    assert [S1.leaf_names[c - 1] for c in np.where(g.G[liver])[0]] == ["liver_tumor"]
    # 沒有器官標註：所有器官葉都在 g=0
    assert g.G[0, S1.leaf_index["liver_parenchyma"]] == 1 and g.G[0, S1.leaf_index["spleen"]] == 1
    assert g.bg_weight < 1


def test_remaining_pending_are_rejected_by_default():
    pend = [n for n, d in DATASETS.items() if d.get("status") == "pending_names"]
    assert pend and all(n not in ("cads", "abdomenatlas3", "cancerverse", "pants", "merlinplus_organs44") for n in pend)
    for n in pend:
        with pytest.raises(ValueError):
            resolve_dataset(n)
