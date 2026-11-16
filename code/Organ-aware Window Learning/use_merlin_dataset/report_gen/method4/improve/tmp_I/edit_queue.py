import os, shutil, sys, time
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
T = "/home/advantech/Desktop/Tony"
PY = f"{T}/tools/vllm-env/bin/python"
F = f"{M4}/improve"
A = "T_unit_gt_pil_hy"
common = (f"--stage 2 --backbone lingshu7b --llm {T}/models/Lingshu-7B --meta {M4}/features/token_meta.csv --epochs 2 "
          f"--micro-bs 4 --grad-accum 4 --max-len 1024 --num-workers 2 --cue-source gt_dropout --cue-gt {M4}/cue/cue_gt.json "
          f"--cue-gt-map sample --cue-dropout 0.3 --cue-gt-unclear oof --meas-dropout 0 --data {F}/data_unit_pil_hy --text-only "
          f"--unit-cue-gt {F}/data_unit_pil_hy/unit_cue_pil_hy.json --unit-cue-grades --unit-cue-dropout 0.3")
pre = f"{F}/preflight/{A}"
v600 = f"{F}/data/val600_unit_pil_hy.jsonl"
gen = f"{M4}/gen_f/{A}_val600.jsonl"
new = [
 "# ---- agent I (11-12): arm T_unit_gt_pil_hy = A+ (T_unit_gt_pil) + hydronephrosis grade item in the grade line (improve/probe_hygrade, shown when the hydronephrosis cue is positive); after P_gt; proxy: hydronephrosis grade / side first vs T_unit_gt_pil",
 f"pre_{A}|cd {M4}/code_f && rm -rf {pre} && {PY} train.py {common} --out {pre} --max-steps 2 --train-limit 64 --val-n 8 --log-every 1 && {PY} infer.py --llm {T}/models/Lingshu-7B --run {pre}/final --data {v600} --out {pre}/gen4.jsonl --limit 4 --batch 4 --max-new-tokens 64 --text-only --cue-gt {M4}/cue/cue_gt.json && find {pre} -name '*.safetensors' -delete && find {pre} -name '*.pt' -delete",
 f"train_{A}|test -e {F}/state/pre_{A}.ok && cd {M4}/code_f && {PY} train.py {common} --val-n 400 --out {M4}/runs/{A} --log-every 20",
 f"infer_{A}|cd {M4}/code_f && {PY} infer.py --llm {T}/models/Lingshu-7B --run {M4}/runs/{A}/best --data {v600} --out {gen} --batch 32 --max-new-tokens 512 --cue-gt {M4}/cue/cue_gt.json --text-only && (PROXY_SUMMARY_FLAGS=--hy-first bash {M4}/code_f/improve/proxy_run.sh {A}_val600 {gen} T_unit_gt_pil_val600 T_unit_gt_val600 || true)",
]
ev_new = f"{A}_val600|{gen}|infer_{A}"
ts = time.strftime("%m%d_%H%M")
for name, add, guard in (("jobs.txt", new, f"pre_{A}|"), ("evals.txt", [ev_new], f"{A}_val600|")):
    p = f"{F}/{name}"
    raw = open(p).read()
    assert raw.endswith("\n")
    src = raw.split("\n")
    assert not any(l.startswith(guard) for l in src), "already queued"
    shutil.copy2(p, f"{p}.bak_I_{ts}")
    while src and src[-1] == "":
        src.pop()
    if name == "jobs.txt":
        assert src[-1].startswith("infer_P_gt|"), src[-1][:40]
    else:
        assert src[-1].startswith("P_gt_val600|"), src[-1][:40]
    out = "\n".join(src + add) + "\n"
    assert out.startswith(raw.rstrip("\n")) and open(p).read() == raw      # only appended; nobody edited meanwhile
    tmp = f"{p}.tmp_I"
    with open(tmp, "w") as f:
        f.write(out)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    print(name, "appended", len(add), "lines; backup", f"{p}.bak_I_{ts}")
