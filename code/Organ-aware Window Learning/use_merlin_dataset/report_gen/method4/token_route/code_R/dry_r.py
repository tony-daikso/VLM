#!/usr/bin/env python3
"""CPU dry check of the R report-contrastive items (login node; aggregates only, no report text printed).
python dry_r.py <ROOT> <plan.jsonl> [n]"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from transformers import AutoTokenizer  # noqa: E402
from m4_common import CUE_PREFIX, MEAS_PREFIX  # noqa: E402
from tr_data_r import TRRDataset  # noqa: E402
from tr_units import load_layout  # noqa: E402

root, plan = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
tk = AutoTokenizer.from_pretrained("/work/u3254574/Tony/models/Lingshu-7B")
layout = load_layout(root, {"tok_mode": "raw", "q_cap": 0})
ds = TRRDataset(root / "data/train.jsonl", tk, layout, str(root / "features"), 2816, 0, "lingshu7b", True, None, 1.0,
                False, "neg", plan_jsonl=plan, rcon_p=0.5, rcon_seed=20261127)
fr, nt, nd, ln, n_rep, n_rc = [], [], [], [], 0, 0
for i in range(len(ds)):
    if ds.plan[i]["mode"] == "qa":
        continue
    n_rep += 1
    it = ds[i]
    if "rc" not in it:
        if n_rep >= n:
            break
        continue
    rc = it["rc"]
    n_rc += 1
    txt = tk.decode(rc["ids"])
    assert CUE_PREFIX not in txt and MEAS_PREFIX not in txt
    assert rc["donor"] != it["case_id"]
    assert len(rc["ids"]) == len(rc["lab"]) == len(rc["dm"])
    assert all(l != -100 for l, d in zip(rc["lab"], rc["dm"]) if d)
    fr.append(rc["n_diff"] / rc["n_tgt"])
    nt.append(rc["n_tgt"])
    nd.append(rc["n_diff"])
    ln.append(len(rc["ids"]))
    if n_rep >= n:
        break
print(json.dumps({"report_rows_seen": n_rep, "rc_rows": n_rc, "rc_rate": round(n_rc / n_rep, 3),
                  "diff_frac_mean": round(statistics.mean(fr), 4), "diff_frac_median": round(statistics.median(fr), 4),
                  "diff_frac_p10_p90": [round(sorted(fr)[len(fr) // 10], 3), round(sorted(fr)[9 * len(fr) // 10], 3)],
                  "tgt_tokens_mean": round(statistics.mean(nt), 1), "diff_tokens_mean": round(statistics.mean(nd), 1),
                  "rc_seq_len_mean_max": [round(statistics.mean(ln)), max(ln)]}, indent=1))
