"""agent N: add the no-postoperative-switch val600 inference right after infer_T_unit_gt_pil_attr (same weights)."""
import os, shutil, time
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"; T = "/home/advantech/Desktop/Tony"
PY = f"{T}/tools/vllm-env/bin/python"; F = f"{M4}/improve"; A = "T_unit_gt_pil_attr"
gen = f"{M4}/gen_f/{A}_val600_nopostop.jsonl"
add = [
 "# ---- agent N (11-12): same T_unit_gt_pil_attr weights, val600 with the free-air postoperative switch off (other 12 on); proxy only, not in evals.txt",
 f"infer_{A}_nopostop|cd {M4}/code_f && {PY} infer.py --llm {T}/models/Lingshu-7B --run {M4}/runs/{A}/best --data {F}/data/val600_unit_pil_attr_nopostop.jsonl --out {gen} --batch 32 --max-new-tokens 512 --cue-gt {M4}/cue/cue_gt.json --text-only && (PROXY_SUMMARY_FLAGS='--attr-all --stated' bash {M4}/code_f/improve/proxy_run.sh {A}_val600_nopostop {gen} T_unit_gt_pil_val600 T_unit_gt_val600 {A}_val600 || true)",
]
p = f"{F}/jobs.txt"
raw = open(p).read(); assert raw.endswith("\n")
src = raw.split("\n")[:-1]
assert not any(l.startswith(f"infer_{A}_nopostop|") for l in src)
names = [l.split("|")[0] for l in src if l and not l.startswith("#")]
order = ["infer_T_unit_gt_pil_valfull", "pre_P_gt7b", "train_P_gt_s1", "train_P_gt", "infer_P_gt", f"pre_{A}", f"train_{A}",
         f"infer_{A}", "pre_U_unit_gt", "train_U_unit_gt", "infer_U_unit_gt", "pre_T_unit_gt_pil_hy", "train_T_unit_gt_pil_hy",
         "infer_T_unit_gt_pil_hy"]
assert names[-len(order):] == order, names[-len(order):]
i = [k for k, l in enumerate(src) if l.startswith(f"infer_{A}|")]
assert len(i) == 1
i = i[0] + 1
st = lambda n, s: os.path.exists(f"{F}/state/{n}.{s}")
assert not any(st(f"infer_{A}", s) for s in ("ok", "failed", "running"))
out_lines = src[:i] + add + src[i:]
assert [l for l in out_lines if l not in add] == src
ts = time.strftime("%m%d_%H%M")
shutil.copy2(p, f"{p}.bak_N_{ts}")
assert open(p).read() == raw
tmp = p + ".tmp_N"
with open(tmp, "w") as f:
    f.write("\n".join(out_lines) + "\n"); f.flush(); os.fsync(f.fileno())
os.replace(tmp, p)
print("inserted at", i, "backup", f"{p}.bak_N_{ts}")
