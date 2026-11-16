"""agent N: insert the T_unit_gt_pil_attr lines right after infer_T_unit_gt_pil_valfull (= first among the pending
jobs) and its Qwen evaluation before the pending P_gt entry. Backups, re-read before replace, atomic rename."""
import os, shutil, sys, time
M4 = "/home/advantech/Desktop/Tony/VLM/OWL/report_gen/m4"
T = "/home/advantech/Desktop/Tony"
PY = f"{T}/tools/vllm-env/bin/python"
F = f"{M4}/improve"
A = "T_unit_gt_pil_attr"
D = f"{F}/data_unit_pil_attr"
common = (f"--stage 2 --backbone lingshu7b --llm {T}/models/Lingshu-7B --meta {M4}/features/token_meta.csv --epochs 2 "
          f"--micro-bs 4 --grad-accum 4 --max-len 1024 --num-workers 2 --cue-source gt_dropout --cue-gt {M4}/cue/cue_gt.json "
          f"--cue-gt-map sample --cue-dropout 0.3 --cue-gt-unclear oof --meas-dropout 0 --data {D} --text-only "
          f"--unit-cue-gt {D}/unit_cue_pil_attr.json --unit-cue-grades --unit-cue-dropout 0.3")
pre = f"{F}/preflight/{A}"
v600 = f"{F}/data/val600_unit_pil_attr.jsonl"
gen = f"{M4}/gen_f/{A}_val600.jsonl"
new = [
 "# ---- agent N (11-12): arm T_unit_gt_pil_attr = A+ (T_unit_gt_pil) + the attributes-to-state line (improve/build_attr_data.py; train switches follow the target sentence, non-positive findings drawn from the train-positive patterns, val / inference all on); priority: right after infer_T_unit_gt_pil_valfull, before U_unit_gt; proxy: every attribute row with its stated rate vs T_unit_gt_pil",
 f"pre_{A}|cd {M4}/code_f && rm -rf {pre} && {PY} train.py {common} --out {pre} --max-steps 2 --train-limit 64 --val-n 8 --log-every 1 && {PY} infer.py --llm {T}/models/Lingshu-7B --run {pre}/final --data {v600} --out {pre}/gen4.jsonl --limit 4 --batch 4 --max-new-tokens 64 --text-only --cue-gt {M4}/cue/cue_gt.json && find {pre} -name '*.safetensors' -delete && find {pre} -name '*.pt' -delete",
 f"train_{A}|test -e {F}/state/pre_{A}.ok && cd {M4}/code_f && {PY} train.py {common} --val-n 400 --out {M4}/runs/{A} --log-every 20",
 f"infer_{A}|cd {M4}/code_f && {PY} infer.py --llm {T}/models/Lingshu-7B --run {M4}/runs/{A}/best --data {v600} --out {gen} --batch 32 --max-new-tokens 512 --cue-gt {M4}/cue/cue_gt.json --text-only && (PROXY_SUMMARY_FLAGS='--attr-all --stated' bash {M4}/code_f/improve/proxy_run.sh {A}_val600 {gen} T_unit_gt_pil_val600 T_unit_gt_val600 || true)",
]
for l in new[1:]:
    assert l.count("|") - 2 * l.count("||") == 1, "a single name|command separator per line"
ev_new = f"{A}_val600|{gen}|infer_{A}"
ts = time.strftime("%m%d_%H%M")
dry = "--dry" in sys.argv


def done(name):
    return any(os.path.exists(f"{F}/state/{name}.{s}") for s in ("ok", "failed"))


for name, add, guard, anchor, after in (("jobs.txt", new, f"pre_{A}|", "infer_T_unit_gt_pil_valfull|", True),
                                        ("evals.txt", [ev_new], f"{A}_val600|", "P_gt_val600|", False)):
    p = f"{F}/{name}"
    raw = open(p).read()
    assert raw.endswith("\n")
    src = raw.split("\n")[:-1]
    assert not any(l.startswith(guard) for l in src), "already queued"
    i = [k for k, l in enumerate(src) if l.startswith(anchor)]
    assert len(i) == 1, (anchor, i)
    i = i[0] + 1 if after else i[0]
    if name == "jobs.txt":
        # everything before the insertion point is finished or is the running job; everything after is still pending
        for l in src[:i]:
            if l and not l.startswith("#"):
                n = l.split("|")[0]
                assert done(n) or os.path.exists(f"{F}/state/{n}.running"), f"{n} before the insertion point is pending"
        for l in src[i:]:
            if l and not l.startswith("#"):
                n = l.split("|")[0]
                assert not done(n) and not os.path.exists(f"{F}/state/{n}.running"), f"{n} after the insertion point is not pending"
    else:
        assert not os.path.exists(f"{F}/state/eval_P_gt_val600.ok")
    out_lines = src[:i] + add + src[i:]
    out = "\n".join(out_lines) + "\n"
    assert [l for l in out_lines if l not in add] == src                    # nothing else changed, order kept
    if dry:
        print(name, "would insert", len(add), "lines at", i, "of", len(src))
        continue
    shutil.copy2(p, f"{p}.bak_N_{ts}")
    assert open(p).read() == raw, "file changed while editing"              # re-read right before replacing
    tmp = f"{p}.tmp_N"
    with open(tmp, "w") as f:
        f.write(out)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, p)
    print(name, "inserted", len(add), "lines at", i, "; backup", f"{p}.bak_N_{ts}")
