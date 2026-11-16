"""old-vs-new code check: md5 of the train-time rebuilt prompts (CueGT + UnitCueGT, fixed seed) for one arm config.
usage: python simmd5.py <code_dir> <data_dir> <unit_cue_json> <grades 0/1> [limit]"""
import hashlib, json, random, sys
sys.path.insert(0, sys.argv[1])
from m4_common import parse_cue, replace_cue, replace_unit_line, replace_grade_line
from m4_data import CueGT, UnitCueGT
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
cgt = CueGT(f"{M4}/cue/cue_gt.json", 0.3, "sample", unclear="oof")
ugt = UnitCueGT(sys.argv[3], 0.3, bool(int(sys.argv[4]))) if int(sys.argv[4]) else UnitCueGT(sys.argv[3], 0.3)
rng = random.Random(123)
h = hashlib.md5()
n = 0
lim = int(sys.argv[5]) if len(sys.argv) > 5 else 0
for line in open(sys.argv[2] + "/train.jsonl"):
    r = json.loads(line)
    p = r["prompt"]
    probs, _, _ = cgt.probs(r["case_id"], rng, parse_cue(p)[0])
    p = replace_cue(p, probs)
    p = replace_unit_line(p, ugt.line(r, rng))
    if ugt.grade_cue_thr is not None:
        p = replace_grade_line(p, ugt.grade_line(r, p, rng))
    h.update(p.encode())
    n += 1
    if lim and n >= lim:
        break
print(n, h.hexdigest())
