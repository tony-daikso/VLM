#!/usr/bin/env python3
"""Synthetic-data tests for the 5 mm Merlin redo (no model, no real data).  usage: python test_m5mm.py   (needs numpy, pandas, pyyaml)"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
MW = HERE.parents[3] / "mw_exp"            # use_merlin_dataset/mw_exp (organ_map*.yaml)
sys.path[:0] = [str(SRC), str(SRC / "m4lib")]
import pack_features5 as P  # noqa: E402
import gen_unit_layout as G  # noqa: E402
import tr_units  # noqa: E402
import m4_common  # noqa: E402
import build_unit_labels  # noqa: E402
import shard_ids  # noqa: E402


def meta_rows():
    o, b, r = P.unit_names(str(MW))
    meta = P.build_meta(o, b, r)
    return o, b, r, [dict(tok=str(i), group=m[0], unit=m[1], region=m[2], window=m[3], pool=m[4]) for i, m in enumerate(meta)]


def test_layout():
    o, b, r, rows = meta_rows()
    assert len(rows) == 914
    starts = {}
    for i, m in enumerate(rows):
        starts.setdefault(m["group"], i)
    assert starts["organ3"] == 0 and starts["bone3"] == 60 and starts["rib3"] == 162
    exp = {"ru_hydronephrosis": 270, "ru_ascites": 350, "ru_atherosclerosis": 470, "ru_free_air": 566, "ru_gallstones": 662,
           "ru_bile_duct": 704, "ru_bowel": 734, "ru_pelvis_fx": 794, "ru_rlq": 874}
    assert {k: starts[k] for k in exp} == exp, {k: starts[k] for k in exp}
    assert not any(m["group"] in ("vert15", "rib15") for m in rows)
    lay = tr_units.build_layout(rows)
    G.check(rows, lay)
    assert (lay["n_units"], lay["n_img"], sum(u["q"] == 3 for u in lay["units"])) == (60, 140, 20)
    for u in lay["units"]:
        if u["key"].startswith(("vert_", "rib_")):
            assert u["n_tok"] == 6 and u["q"] == 2, u
    # the same layout code on a 1,082 meta (old vert15 / rib15 added back) still gives 60 / 140 with the OLD members, proving the design claim
    old = rows + [dict(tok=str(914 + i), group="vert15", unit=lv, region="", window="w", pool="mean") for i, lv in
                  enumerate(tr_units.LEVELS) for _ in range(6)]
    try:
        tr_units.build_layout(old)
        raise AssertionError("vert15 tokens must be rejected as unassigned")
    except SystemExit:
        pass
    print("layout 914 ok: units 60, n_img 140, q3 20")


def test_layout_files():
    o, b, r, rows = meta_rows()
    with tempfile.TemporaryDirectory() as td:
        mp = Path(td) / "token_meta.csv"
        mp.write_text(P.meta_text(P.build_meta(o, b, r)))
        meta, lay = G.make(mp)
        G.check(meta, lay)
        G.write(meta, lay, td)
        j = json.loads((Path(td) / "data/unit_layout.json").read_text())
        tm = list(csv.DictReader(open(Path(td) / "data/token_meta_unit.csv")))
        assert len(tm) == 914 and [int(x["orig_tok"]) for x in tm] == j["order"]
        assert j["token_meta_md5"] and j["n_img"] == 140
        for u in j["units"]:   # unit_layout <-> token_meta_unit consistency
            seg = tm[u["start"]:u["end"]]
            assert {x["unit_key"] for x in seg} == {u["key"]}
        # build_tr_data (copy) must produce the identical layout from the same meta
        import build_tr_data as B
        meta2 = sorted(csv.DictReader(open(mp)), key=lambda x: int(x["tok"]))
        assert B.build_layout(meta2)["order"] == j["order"]
    print("unit_layout.json / token_meta_unit.csv consistent")


def test_m4_refs():
    o, b, r, rows = meta_rows()
    have = {(m["group"], m["unit"]) for m in rows}
    groups = {m["group"] for m in rows}
    for g, a_, b_ in m4_common.LR_PAIRS:
        assert (g, a_) in have and (g, b_) in have, (g, a_, b_)
    for name, nlat, mem in m4_common.RES_GROUPS:
        for g, u in mem:
            assert g in groups and (u == "*" or (g, u) in have), (name, g, u)
    for k in list(build_unit_labels.ORGAN.values()) + [build_unit_labels.FX_ALL] + list(build_unit_labels.KID.values()) + \
            list(build_unit_labels.BOWEL.values()):
        for key in k:
            g, u = key.split("/")
            assert (g, u) in have, key
    print("m4_common / build_unit_labels keys all exist in the 914 token_meta")


def nvec(n, rng):
    """per-stage (64/128/256) L2-normalised vectors, like the real organ embeddings"""
    x = rng.normal(size=(n, 448))
    for a, b in ((0, 64), (64, 192), (192, 448)):
        x[:, a:b] /= np.linalg.norm(x[:, a:b], axis=1, keepdims=True)
    return x.astype(np.float16)


def fake_case(root, cid, o, b, r, rng, gs_w=7):
    d = lambda *a: (Path(root).joinpath(*a), Path(root).joinpath(*a).parent.mkdir(parents=True, exist_ok=True))[0]
    for w in P.WIN5:
        np.savez(d("owl5/emb", w, f"{cid}.npz"), emb=nvec(12, rng),
                 organ_present=np.ones(12, bool), organ_names=np.array(o))
    for sub, names in (("emb_bones", b), ("emb_ribs", r)):
        for w in P.WIN3:
            pres = np.ones(len(names), bool)
            pres[2] = False
            np.savez(d("owl5", sub, w, f"{cid}.npz"), emb=rng.normal(size=(len(names), 448)).astype(np.float16),
                     emb_max=rng.normal(size=(len(names), 448)).astype(np.float16), organ_present=pres, organ_names=np.array(names))
    for g, (sub, K, R, W) in P.RU.items():
        W2 = gs_w if g == "gallstones" else W
        shape = (K, R, W2, 896) if g != "rlq" else (R, W2, 896)
        np.savez(d("units5", sub, "emb", f"{cid}.npz"), emb=rng.normal(size=shape).astype(np.float16),
                 present=np.ones(K, bool) if g != "rlq" else np.array(True))


def test_pack_and_validate():
    o, b, r, rows = meta_rows()
    rng = np.random.default_rng(0)
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ids = ["AC001", "AC002", "AC003", "AC004"]
        (root / "lists").mkdir()
        (root / "lists/ids_trval.txt").write_text("\n".join(ids) + "\n")
        with open(root / "lists/split_trval.csv", "w") as f:
            f.write("study_id,id,split\n" + "".join(f"{i},{i},{'train' if k < 3 else 'val'}\n" for k, i in enumerate(ids)))
        for cid in ids:
            fake_case(root, cid, o, b, r, rng)
        run = lambda *a: subprocess.run([py, str(SRC / a[0]), *a[1:]], capture_output=True, text=True)
        x = run("pack_features5.py", "--root", str(root), "--mw-dir", str(MW), "--meta-only")
        assert x.returncode == 0, x.stderr
        for i in range(2):
            x = run("pack_features5.py", "--root", str(root), "--mw-dir", str(MW), "--shard", f"{i}/2")
            assert x.returncode == 0, x.stdout + x.stderr
        x = run("pack_features5.py", "--root", str(root), "--mw-dir", str(MW), "--manifest")
        assert x.returncode == 0, x.stderr
        z = np.load(root / "feat5/main/AC001.npz")
        assert z["tok"].shape == (914, 448) and z["tok"].dtype == np.float16 and z["mask"].shape == (914,) and z["mask"].dtype == bool
        # bone3 unit index 2 absent -> its 6 tokens are masked and zero
        assert not z["mask"][60 + 2 * 6:60 + 3 * 6].any() and z["mask"][60:60 + 6].all()
        assert z["mask"][:60].all() and z["mask"].sum() == 914 - 6 - 6
        # organ3 block equals the file contents (placement check)
        e0 = np.load(root / "owl5/emb/soft_tissue_L40_W400/AC001.npz")["emb"]
        assert np.array_equal(z["tok"][1], e0[0])           # organ 0, window index 1
        for st in ("s4",):
            x = run("validate_stage.py", "--stage", st, "--root", str(root))
            assert x.returncode == 0, x.stdout
            for i in range(2):
                x = run("validate_stage.py", "--stage", st, "--root", str(root), "--shard", f"{i}/2")
                assert x.returncode == 0, x.stdout
        for st in ("s1b", "s1c", "s2b"):
            x = run("validate_stage.py", "--stage", st, "--root", str(root))
            assert x.returncode == 0, st + x.stdout
        # failure paths: a file outside the whitelist, a wrong W in a region group, NaN in tok
        np.savez(root / "owl5/emb/baseline/TEST999.npz", emb=np.zeros((12, 448), np.float16), organ_present=np.ones(12, bool))
        x = run("validate_stage.py", "--stage", "s1b", "--root", str(root))
        assert x.returncode == 1 and "outside the train/val whitelist" in x.stdout, x.stdout
        os.remove(root / "owl5/emb/baseline/TEST999.npz")
        fake_case(root, "AC002", o, b, r, rng, gs_w=5)
        x = run("validate_stage.py", "--stage", "s2b", "--root", str(root))
        assert x.returncode == 1 and "gallstones" in x.stdout, x.stdout
        x = run("pack_features5.py", "--root", str(root), "--mw-dir", str(MW), "--shard", "1/2", "--limit", "5")
        os.remove(root / "feat5/main/AC002.npz")
        x = run("pack_features5.py", "--root", str(root), "--mw-dir", str(MW), "--shard", "1/2")
        assert x.returncode == 1 and "SHAPE_PROBLEM" in x.stdout, x.stdout
        t = np.load(root / "feat5/main/AC001.npz")
        bad = t["tok"].copy()
        bad[5, 3] = np.nan
        np.savez(root / "feat5/main/AC001.npz", tok=bad, mask=t["mask"])
        x = run("validate_stage.py", "--stage", "s4", "--root", str(root), "--shard", "0/2")
        assert x.returncode == 1 and "NaN" in x.stdout, x.stdout
    print("pack_features5 (shards, manifest, placement, masks) and validate_stage (pass + 4 failure paths) ok")


def test_shard():
    ids = [f"A{i:03d}" for i in range(103)]
    parts = [shard_ids.shard(ids, f"{i}/40") for i in range(40)]
    allv = [x for p in parts for x in p]
    assert sorted(allv) == ids and len(set(allv)) == 103
    assert parts[3] == ids[3::40]
    sub = [shard_ids.shard(parts[3], f"{j}/3") for j in range(3)]
    assert sorted(sum(sub, [])) == sorted(parts[3])
    print("ids[i::N] sharding ok")


def test_make_lists():
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "split.csv"
        sp.write_text("study_id,split\nA1,train\nA2,val\nA3,test\nA4,train\n")
        x = subprocess.run([sys.executable, str(SRC / "make_lists.py"), "--split-csv", str(sp), "--out-dir", td + "/l"],
                           capture_output=True, text=True)
        assert x.returncode == 0, x.stderr
        txt = (Path(td) / "l/ids_trval.txt").read_text() + (Path(td) / "l/split_trval.csv").read_text()
        assert "A3" not in txt and "test" not in txt and txt.count("A") >= 3
        x = subprocess.run([sys.executable, str(SRC / "make_lists.py"), "--split-csv", str(sp), "--out-dir", td + "/l2", "--expect", "5"],
                           capture_output=True, text=True)
        assert x.returncode != 0
    print("make_lists drops test rows ok")


if __name__ == "__main__":
    test_layout()
    test_layout_files()
    test_m4_refs()
    test_shard()
    test_make_lists()
    test_pack_and_validate()
    print("ALL M5MM TESTS OK")
