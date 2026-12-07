#!/usr/bin/env python3
"""Regenerate data/unit_layout.json + data/token_meta_unit.csv from feat5/token_meta.csv (the same code path as build_tr_data.py, but
without touching any jsonl / feature file) and check it against the 914-token design: n_tok 914, 60 units, n_img 140, 20 q=3 units,
`order` a permutation of 0..913, unit start/end contiguous, vert_* / rib_* units have exactly 6 tokens (single group, 3 windows x 2 pools),
every token in exactly one unit.  token_meta_md5 is the md5 of token_meta.csv, as in build_tr_data.py.
usage: gen_unit_layout.py --meta feat5/token_meta.csv --out token_route [--check-only]"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tr_units import build_layout  # noqa: E402

EXPECT = dict(n_tok=914, n_units=60, n_img=140, n_q3=20)


def make(meta_path, q_small=2, q_large=3, large_from=20):
    meta = sorted(csv.DictReader(open(meta_path)), key=lambda r: int(r["tok"]))
    lay = build_layout(meta, q_small, q_large, large_from)
    lay["token_meta_md5"] = hashlib.md5(Path(meta_path).read_bytes()).hexdigest()
    return meta, lay


def check(meta, lay, expect=EXPECT):
    order = lay["order"]
    assert len(meta) == len(order) == expect["n_tok"], (len(meta), len(order))
    assert sorted(order) == list(range(expect["n_tok"])), "order is not a permutation"
    assert lay["n_units"] == len(lay["units"]) == expect["n_units"], lay["n_units"]
    assert lay["n_img"] == expect["n_img"], lay["n_img"]
    assert sum(u["q"] == 3 for u in lay["units"]) == expect["n_q3"]
    pos = 0
    for u in lay["units"]:
        assert u["start"] == pos and u["end"] - u["start"] == u["n_tok"], u["key"]
        pos = u["end"]
        assert not any(m.startswith(("vert15/", "rib15/")) for m in u["members"]), u["key"]
        if u["key"].startswith(("vert_", "rib_")):
            assert u["n_tok"] == 6 and len(u["members"]) == 1, (u["key"], u["n_tok"])
        # the tokens of a unit are exactly the meta rows of its members
        got = {(meta[o]["group"], meta[o]["unit"]) for o in order[u["start"]:u["end"]]}
        assert got == {tuple(m.split("/")) for m in u["members"]}, u["key"]
    assert pos == expect["n_tok"]
    return True


def write(meta, lay, out):
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data/unit_layout.json").write_text(json.dumps(lay, indent=1))
    u_of = {}
    for u in lay["units"]:
        for i in range(u["start"], u["end"]):
            u_of[i] = u["key"]
    with open(out / "data/token_meta_unit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tok", "orig_tok", "unit_key", "group", "unit", "region", "window", "pool"])
        w.writeheader()
        for i, o in enumerate(lay["order"]):
            r = meta[o]
            w.writerow({"tok": i, "orig_tok": o, "unit_key": u_of[i], "group": r["group"], "unit": r["unit"],
                        "region": r["region"], "window": r["window"], "pool": r["pool"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    meta, lay = make(a.meta)
    check(meta, lay)
    print(f"layout OK: {len(meta)} tokens, {lay['n_units']} units, n_img {lay['n_img']}, md5 {lay['token_meta_md5']}")
    if not a.check_only:
        write(meta, lay, a.out)
        print("written", a.out)


if __name__ == "__main__":
    main()
