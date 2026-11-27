"""Reference builder for extract_units.py: the P_gt arm (identical model pieces to probe_tokens/P_gt/code/extract_c.py).
opts: code=<dir with m4_common.py, m4_data.py, m4_model.py, train.py, pillar_arm/>, store=<Pillar store of the subset>.
Image tokens: 256 global + 52 Pillar units in pillar_units.UNITS order -> unit_names = 256 x "global" + UNITS."""
import functools
import json
import sys
from pathlib import Path

import torch


def build(run, llm_path, prompts, dev, opts):
    code = Path(opts["code"])
    sys.path.insert(0, str(code / "pillar_arm"))
    sys.path.insert(0, str(code))
    import p_arm
    from pillar_units import UNITS
    from m4_common import BACKBONES
    from m4_data import collate
    from m4_model import ReportGenModel
    from train import load_llm
    from peft import PeftModel

    margs = json.loads((run / "manifest.json").read_text())["args"]
    pc = json.loads((run / "pillar.json").read_text())
    assert margs["stage"] == 2 and pc["mode"] == "both" and pc["n_tokens"] == 308
    p_arm.CFG.root, p_arm.CFG.mode, p_arm.CFG.n_global, p_arm.CFG.allow_missing = opts["store"], "both", 256, False
    bbn = margs.get("backbone", "lingshu7b")
    tk, llm = load_llm(llm_path, torch.bfloat16, dev, bbn)
    llm = PeftModel.from_pretrained(llm, run / "lora").merge_and_unload()
    llm.eval()
    adapter = p_arm.PillarAdapter(llm.config.hidden_size, "both", 256, dim=margs["res_dim"], depth=margs["res_depth"],
                                  heads=margs["res_heads"]).to(dev)
    adapter.load_state_dict(torch.load(run / "adapter.pt", map_location=dev))
    adapter.eval()
    img_id = tk.convert_tokens_to_ids(BACKBONES[bbn]["img_token"])
    tk.padding_side = "left"
    ds = p_arm.PDataset(prompts, tk, True, backbone=bbn, allow_test=False, train=False)
    assert all(r["split"] in ("train", "val") for r in ds.rows) and ds.n_missing == 0
    names = ["global"] * 256 + [str(u) for u in pc.get("unit_names", UNITS)]
    return dict(tk=tk, llm=llm, model=ReportGenModel(llm, adapter, img_id), img_id=img_id, dataset=ds,
                collate=functools.partial(collate, pad_id=tk.pad_token_id, train=False), unit_names=names)
