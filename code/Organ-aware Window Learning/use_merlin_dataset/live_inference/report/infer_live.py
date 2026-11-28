#!/usr/bin/env python3
"""Live report stage, step 2 (GPU host): run the ORIGINAL method-4 infer.py (m4src/, byte-identical to A6000 code_f)
on report_prompt.jsonl and record timing. Nothing in the generation path is changed; this wrapper only
  - optionally disables the cuDNN SDPA backend (--no-cudnn-sdp, default on: on H100 torch picks cuDNN attention, which
    re-plans every decode step (token_route fix 11-24) and is not the kernel the A6000 run used; flash / mem-efficient
    compute the same math),
  - times model load (Lingshu-7B + LoRA merge) and generation, writes --timing json.
usage: python infer_live.py --timing t.json -- <infer.py args>
  e.g. python infer_live.py --timing out/timing.json -- --llm $LLM --run $RUN --data in/report_prompt.jsonl \
          --out out/report_raw.jsonl --text-only --batch 8 --max-new-tokens 512 --num-workers 0
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "m4src"))


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    i = argv.index("--")
    own, rest = argv[:i], argv[i + 1:]
    timing_path = own[own.index("--timing") + 1] if "--timing" in own else ""
    cudnn_sdp = "--keep-cudnn-sdp" in own
    T = {"t_start": time.time()}
    t0 = time.perf_counter()
    import torch
    if not cudnn_sdp and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
        torch.backends.cuda.enable_cudnn_sdp(False)
    T["cudnn_sdp"] = cudnn_sdp
    import infer
    T["import_s"] = round(time.perf_counter() - t0, 2)
    orig_load, orig_model = infer.load_llm, infer.ReportGenModel

    def load_llm(*a, **k):
        t = time.perf_counter()
        r = orig_load(*a, **k)
        T["load_llm_s"] = round(time.perf_counter() - t, 2)
        return r

    def model(*a, **k):                                  # constructed right after the LoRA merge
        T["ready_s"] = round(time.perf_counter() - t0, 2)
        T["_ready"] = time.perf_counter()
        return orig_model(*a, **k)

    infer.load_llm, infer.ReportGenModel = load_llm, model
    sys.argv = ["infer.py"] + rest
    infer.main()
    T["generate_s"] = round(time.perf_counter() - T.pop("_ready"), 2)
    T["total_s"] = round(time.perf_counter() - t0, 2)
    if torch.cuda.is_available():
        T["gpu"] = torch.cuda.get_device_name(0)
        T["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    import transformers
    import peft
    T["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    print("[timing]", json.dumps(T), flush=True)
    if timing_path:
        Path(timing_path).write_text(json.dumps(T, indent=1))


if __name__ == "__main__":
    main()
