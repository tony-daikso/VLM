#!/usr/bin/env python3
"""CPU checks of the token route items (tokenizer only, no LLM): image-placeholder count, unit order, X3 weights
(tokens of positive lines = 3, others 1, prompt 0; the count matches the positive lines' tokens), aux label tensor
(sources 0/1/2, --aux-fx-other variants), no test rows. Prints counts only (no report text).
  python dry_checks.py --root <data root> --tokenizer <Lingshu-7B dir> [--n 8]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE.parent, HERE / "m4lib", HERE):
    sys.path.insert(0, str(_p))
from m4_data import CueGT  # noqa: E402
from tr_data import TRDataset, collate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.tokenizer)
    root = Path(a.root)
    lay = json.loads((root / "data/unit_layout.json").read_text())
    cue = CueGT(str(root / "data/cue_gt.json"), 0.3, "sample", unclear="omit")
    ds = TRDataset(root / "data/train.jsonl", tk, lay, str(root / "features"), limit=a.n, train=True, cue_gt=cue,
                   pos_line_weight=3.0, aux=True)
    ds1 = TRDataset(root / "data/train.jsonl", tk, lay, str(root / "features"), limit=a.n, train=True, cue_gt=cue,
                    pos_line_weight=1.0, aux=False)
    img_id = ds.img_id
    for i in range(len(ds)):
        it, r = ds[i], ds.rows[i]
        p = it["prompt_ids"]
        pos = [k for k, x in enumerate(p) if x == img_id]
        assert len(pos) == lay["n_img"]
        w = it["loss_w"]
        tgt = [k for k, l in enumerate(it["labels"]) if l != -100]
        assert all(w[k] == 0 for k in range(len(p))) and len(tgt) == len(it["input_ids"]) - len(p)
        n3 = sum(1 for k in tgt if w[k] == 3.0)
        # expected: tokens of the positive lines (each line tokenised alone, +1 for its newline, approx.)
        lines = r["target"].split("\n")
        exp = sum(len(tk(l, add_special_tokens=False)["input_ids"]) for l, q in zip(lines, r["line_pos"]) if q)
        y = it["aux_y"]
        n_lab = int((y >= 0).sum())
        print(f"row {i}: prompt {len(p)} target {len(tgt)} img {len(pos)} (first {pos[0]}, last {pos[-1]}); "
              f"lines {len(lines)} pos_lines {sum(r['line_pos'])} w3_tokens {n3} (line tokens ~{exp}); "
              f"aux labels {n_lab} pos {int((y == 1).sum())}; "
              f"target ids equal to the unweighted path {[l for l in ds1[i]['labels'] if l != -100] == [l for l in it['labels'] if l != -100]}")
    for mode in ("case", "neg", "off"):
        ds.aux_fx_other = mode
        print(f"aux-fx-other {mode}: labelled {sum(int((ds.aux_tensor(r) >= 0).sum()) for r in ds.rows)}")
    b = collate([ds[0], ds[1]], tk.pad_token_id, True)
    print({k: tuple(v.shape) for k, v in b.items() if hasattr(v, "shape")})
    # the unit block: label tokens before each unit's first placeholder (decoded labels only, no report text)
    p = ds[0]["prompt_ids"]
    pos = [k for k, x in enumerate(p) if x == img_id]
    starts, i = [], 0
    for u in lay["units"]:
        starts.append(pos[i])
        i += u["q"]
    print("unit label check:", [tk.decode(p[s - 6:s]).split("\n")[-1] for s in starts[:4]], "...",
          [tk.decode(p[s - 6:s]).split("\n")[-1] for s in starts[-2:]])


if __name__ == "__main__":
    main()
