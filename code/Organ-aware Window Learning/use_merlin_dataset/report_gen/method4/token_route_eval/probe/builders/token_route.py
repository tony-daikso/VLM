"""Builder for the X1/X2/X3 token-route arms (extract_units.py --builder builders/token_route.py --code <token_route dir>).

The token-route model code (report_gen/method4/token_route/, written by the code agent) owns the model; this builder only
delegates so the probe never re-implements it. Resolution order inside --code:
  1. probe_hook.py with build(run_dir, llm_path, prompts_jsonl, device, opts) -> the dict documented in extract_units.py
  2. infer.py exposing load_for_probe(run_dir, llm_path, prompts_jsonl, device, opts) with the same return value
Unit layout: either build() returns unit_names (static: one name per image-token position, e.g. "kidney_right", "T8"),
or the collate adds batch["unit_names"] (per case, for layouts that drop missing units), or a unit_layout.json
{"unit_names": [...]} sits in --code (extract_units.py --layout auto). Non-standard names -> --name-map.
"""
import importlib.util
import sys
from pathlib import Path


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(run, llm_path, prompts, dev, opts):
    code = Path(opts["code"])
    sys.path.insert(0, str(code))
    if (code / "probe_hook.py").exists():
        return _load(code / "probe_hook.py", "tr_probe_hook").build(run, llm_path, prompts, dev, opts)
    if (code / "infer.py").exists():
        m = _load(code / "infer.py", "tr_infer")
        if hasattr(m, "load_for_probe"):
            return m.load_for_probe(run, llm_path, prompts, dev, opts)
    raise SystemExit(f"{code}: no probe_hook.py / infer.load_for_probe(); the token-route code must expose one "
                     "(contract in token_route_eval/probe/extract_units.py docstring)")
