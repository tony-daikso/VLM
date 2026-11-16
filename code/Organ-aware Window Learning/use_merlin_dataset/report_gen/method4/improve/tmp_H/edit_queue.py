import os, sys
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
T = "/home/advantech/Desktop/Tony"
PY = f"{T}/tools/vllm-env/bin/python"
F = f"{M4}/improve"
common = (f"--stage 2 --backbone lingshu7b --llm {T}/models/Lingshu-7B --meta {M4}/features/token_meta.csv --epochs 2 "
          f"--micro-bs 4 --grad-accum 4 --max-len 1024 --num-workers 2 --cue-source gt_dropout --cue-gt {M4}/cue/cue_gt.json "
          f"--cue-gt-map sample --cue-dropout 0.3 --cue-gt-unclear oof --meas-dropout 0 --data {F}/data_unit_pil --text-only "
          f"--unit-cue-gt {F}/data_unit_pil/unit_cue_pil.json --unit-cue-grades --unit-cue-dropout 0.3")
pre = f"{F}/preflight/T_unit_gt_pil"
new = [
 "# ---- agent H (11-12): A+ arm T_unit_gt_pil = T_unit_gt recipe, unit line from Pillar-0 option A+ stacks (kidney .29 / vertebra .24) + grade line (steatosis / ascites / atherosclerosis, shown when the disease cue is positive); before U_gt_aux",
 f"pre_T_unit_gt_pil|cd {M4}/code_f && rm -rf {pre} && {PY} train.py {common} --out {pre} --max-steps 2 --train-limit 64 --val-n 8 --log-every 1 && {PY} infer.py --llm {T}/models/Lingshu-7B --run {pre}/final --data {F}/data/val600_unit_pil.jsonl --out {pre}/gen4.jsonl --limit 4 --batch 4 --max-new-tokens 64 --text-only --cue-gt {M4}/cue/cue_gt.json && find {pre} -name \x27*.safetensors\x27 -delete && find {pre} -name \x27*.pt\x27 -delete",
 f"train_T_unit_gt_pil|test -e {F}/state/pre_T_unit_gt_pil.ok && cd {M4}/code_f && {PY} train.py {common} --val-n 400 --out {M4}/runs/T_unit_gt_pil --log-every 20",
 f"infer_T_unit_gt_pil|cd {M4}/code_f && {PY} infer.py --llm {T}/models/Lingshu-7B --run {M4}/runs/T_unit_gt_pil/best --data {F}/data/val600_unit_pil.jsonl --out {M4}/gen_f/T_unit_gt_pil_val600.jsonl --batch 32 --max-new-tokens 512 --cue-gt {M4}/cue/cue_gt.json --text-only && (bash {M4}/code_f/improve/proxy_run.sh T_unit_gt_pil_val600 {M4}/gen_f/T_unit_gt_pil_val600.jsonl T_unit_gt_val600 T_unit_gt_v3_val600 U_gt_val600 || true)",
]
src = open(f"{F}/jobs.txt").read().split("\n")
idx = [i for i, l in enumerate(src) if l.startswith("infer_T_unit_gt_v3|")]
assert len(idx) == 1 and src[idx[0] + 1].startswith("pre_U_gt_aux|"), "anchor"
assert not any(l.startswith(("pre_T_unit_gt_pil|", "pre_P_gt7b|")) for l in src)
out = src[:idx[0] + 1] + new + src[idx[0] + 1:]
# P_gt lines from the peer file (non-comment job lines between "---- jobs.txt lines" and "---- evals.txt line")
q = open(f"{M4}/code_p/QUEUE_LINES.txt").read().split("\n")
a = q.index("# ---- jobs.txt lines"); b = next(i for i, l in enumerate(q) if l.startswith("# ---- evals.txt line"))
pj = [l for l in q[a + 1:b] if l and not l.startswith("#")]
assert [l.split("|")[0] for l in pj] == ["pre_P_gt7b", "train_P_gt_s1", "train_P_gt", "infer_P_gt"], pj
pe = [l for l in q[b + 1:] if l and not l.startswith("#")][0]
assert pe.startswith("P_gt_val600|")
while out and out[-1] == "":
    out.pop()
out += ["# ---- agent H (11-12): option B P_gt (peer code_p/QUEUE_LINES.txt, verbatim) after U_unit_gt; compare with U_gt_aux"] + pj + [""]
tmp = f"{F}/jobs.txt.tmp_H"
open(tmp, "w").write("\n".join(out))
os.replace(tmp, f"{F}/jobs.txt")
ev = open(f"{F}/evals.txt").read().split("\n")
while ev and ev[-1] == "":
    ev.pop()
k = [i for i, l in enumerate(ev) if l.startswith("T_unit_gt_v3_val600|")]
assert len(k) == 1 and not any(l.startswith(("T_unit_gt_pil_val600|", "P_gt_val600|")) for l in ev)
ev = ev[:k[0] + 1] + [f"T_unit_gt_pil_val600|{M4}/gen_f/T_unit_gt_pil_val600.jsonl|infer_T_unit_gt_pil"] + ev[k[0] + 1:] + [pe, ""]
tmp = f"{F}/evals.txt.tmp_H"
open(tmp, "w").write("\n".join(ev))
os.replace(tmp, f"{F}/evals.txt")
print("ok")
