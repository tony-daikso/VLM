"""CPU smoke test of extract_units.py + probe.py (no model, no GPU): a fake 'LLM' whose hidden states equal its input
embeddings; each case gets a random per-case unit order with distractor and missing units (exercises the per-case
batch["unit_names"] lookup); the unit's true label is written into its token embedding. Correct position lookup ->
probe AUROC ~1 and side / level near 1; a wrong lookup -> ~0.5. opts: labels=<probe_tokens/labels dir>."""
import json
import types

import numpy as np
import pandas as pd
import torch

H, IMG = 16, 7
LEVELS = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]


def build(run, llm_path, prompts, dev, opts):
    hy = pd.read_parquet(f"{opts['labels']}/hydronephrosis_side.parquet").set_index("case_id")
    fx = pd.read_parquet(f"{opts['labels']}/fracture_level.parquet").set_index("case_id")
    rows = [json.loads(l) for l in open(prompts)]
    rng = np.random.default_rng(0)

    def item(i):
        c = rows[i]["case_id"]
        lab = {"kidney_right": hy.at[c, "kid_right"], "kidney_left": hy.at[c, "kid_left"],
               **{f"vertebrae_{v}": fx.at[c, v] for v in LEVELS}}
        names = [n for n in lab if rng.random() > 0.05] + ["liver", "spleen", "stomach"]   # ~5% units missing
        names = list(np.random.default_rng(i).permutation(names))
        n_txt = int(np.random.default_rng(i + 1).integers(3, 9))
        ids = [5] * n_txt + sum([[9, IMG] for _ in names], []) + [3, 4]                      # label token + unit token
        emb = np.random.default_rng(i + 2).normal(0, 1, (len(ids), H)).astype(np.float32)
        img = [k for k, t in enumerate(ids) if t == IMG]
        for k, n in zip(img, names):
            y = lab.get(n, 0.0)
            emb[k, 0] += 3.0 * (0.0 if pd.isna(y) else float(y))
        return dict(case_id=c, ids=ids, emb=emb, names=names)

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return item(i)

    def collate(b):
        T = max(len(x["ids"]) for x in b)
        ids = torch.zeros(len(b), T, dtype=torch.long)
        att = torch.zeros(len(b), T, dtype=torch.long)
        emb = torch.zeros(len(b), T, H)
        for k, x in enumerate(b):                                   # left padding
            n = len(x["ids"])
            ids[k, T - n:], att[k, T - n:], emb[k, T - n:] = torch.tensor(x["ids"]), 1, torch.from_numpy(x["emb"])
        return dict(input_ids=ids, attention_mask=att, tok=torch.zeros(len(b), 1), mask=emb,
                    case_id=[x["case_id"] for x in b], unit_names=[x["names"] for x in b])

    class Inner:
        def __call__(self, inputs_embeds, **kw):
            return types.SimpleNamespace(hidden_states=tuple(inputs_embeds.float() for _ in range(29)))

    llm = types.SimpleNamespace(config=types.SimpleNamespace(hidden_size=H), model=Inner())
    model = types.SimpleNamespace(embed=lambda ids, tok, mask: mask)
    return dict(tk=None, llm=llm, model=model, img_id=IMG, dataset=DS(), collate=collate)
