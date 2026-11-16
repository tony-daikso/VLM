"""agent N: val600 variant of T_unit_gt_pil_attr with the free-air postoperative switch off (other 12 on).
Built from the all-on val600 file; only the attribute line differs (asserted). No targets are read."""
import json, sys
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
sys.dont_write_bytecode = True
sys.path.insert(0, M4 + "/code_f")
from m4_common import ATTR_ITEMS, ATTR_PREFIX, attr_line_all_on, parse_attr_line, render_attr_line, replace_attr_line
src = M4 + "/improve/data/val600_unit_pil_attr.jsonl"
dst = M4 + "/improve/data/val600_unit_pil_attr_nopostop.jsonl"
OFF = "free_air:postoperative"
keys = {k for k, _, _ in ATTR_ITEMS}
line = render_attr_line(keys - {OFF})
rows = [json.loads(l) for l in open(src)]
with open(dst, "w") as f:
    for r in rows:
        assert r["split"] == "val" and parse_attr_line(r["prompt"]) == keys
        q = dict(r)
        q["prompt"] = replace_attr_line(r["prompt"], line)
        f.write(json.dumps(q, ensure_ascii=False) + "\n")
new = [json.loads(l) for l in open(dst)]
assert len(new) == len(rows) == 600
nd = 0
for r, q in zip(rows, new):
    assert {k: v for k, v in r.items() if k != "prompt"} == {k: v for k, v in q.items() if k != "prompt"}
    a, b = r["prompt"].split("\n"), q["prompt"].split("\n")
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert diff == [(attr_line_all_on(), line)], "more than the attribute line differs"
    assert parse_attr_line(q["prompt"]) == keys - {OFF}
    assert replace_attr_line(q["prompt"], "") == replace_attr_line(r["prompt"], "")
    nd += 1
print("rows", len(new), "rows differing only in the attribute line", nd, "| switches on", len(keys) - 1, "| distinct lines",
      len({ln for q in new for ln in q["prompt"].split("\n") if ln.startswith(ATTR_PREFIX)}))
print(line)
