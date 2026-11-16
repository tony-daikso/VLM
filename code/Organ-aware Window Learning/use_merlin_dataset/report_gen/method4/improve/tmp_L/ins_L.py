import os
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
PY = "/home/advantech/Desktop/Tony/tools/vllm-env/bin/python"
os.chdir(M4 + "/improve")
src = open("jobs.txt").read()
assert src.endswith("\n") and "agent L" not in src
lines = src.split("\n")[:-1]
i = [k for k, l in enumerate(lines) if l.startswith("train_U_gt_aux|")]
assert len(i) == 1 and os.path.exists("state/train_U_gt_aux.running")
new = ["# ---- agent L (11-12): inference-only top-1 vertebra fallback on val600 with the T_unit_gt_pil weights (code_f/improve/level_fallback.py; fb_all / fb_gate .11 from train OOF); proxy only, not in evals.txt"]
prev = ["T_unit_gt_pil_val600"]
for tag in ("fb_all", "fb_gate"):
    n = f"T_unit_gt_pil_val600_{tag}"
    base = " ".join(prev)
    new.append(f"infer_T_unit_gt_pil_{tag}|cd {M4}/code_f && {PY} infer.py --llm /home/advantech/Desktop/Tony/models/Lingshu-7B --run {M4}/runs/T_unit_gt_pil/best --data {M4}/improve/data/val600_unit_pil_{tag}.jsonl --out {M4}/gen_f/{n}.jsonl --batch 32 --max-new-tokens 512 --cue-gt {M4}/cue/cue_gt.json --text-only && (bash {M4}/code_f/improve/proxy_run.sh {n} {M4}/gen_f/{n}.jsonl {base} || true)")
    prev.append(n)
out = lines[:i[0] + 1] + new + lines[i[0] + 1:]
with open("jobs.txt.tmp_L", "w") as f:
    f.write("\n".join(out) + "\n")
os.rename("jobs.txt.tmp_L", "jobs.txt")
