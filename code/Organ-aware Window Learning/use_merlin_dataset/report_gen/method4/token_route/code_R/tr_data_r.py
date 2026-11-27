"""R arms (2026-11-27): W plan (tr_data_w.TRWDataset) + report-token image-contrastive pair on report rows.

For a report-only plan row selected with probability rcon_p (deterministic per plan index and seed), the item gets
item["rc"] = dict(ids, lab, dm, dtok, dmask, n_tgt, n_diff, donor):
  prompt  = the case's own prompt with the classifier cue line AND the "Image measurements" line removed (the cue and the
            measurements (aortic diameter, spleen length / volume, liver / spleen HU, aortoiliac calcification) predict
            report words and sizes from text alone); scan line, patient line, task line and the unit image block kept.
  target  = the case's own reference report (teacher forcing) + <|im_end|>; labels on the target only.
  dm      = diff-token mask: 1 on own-report target tokens NOT inside a matching block of
            difflib.SequenceMatcher(own_ids, donor_ids, autojunk=False) (token-id alignment), 0 elsewhere
            (prompt, <|im_end|>, shared tokens).
  dtok / dmask = the donor case's OWL tokens. Donor = random other train case whose report token ids differ and
            give >= 1 diff token (up to 8 draws).
The trainer runs [own OWL, donor OWL] x same rc ids in one B=2 forward and adds
  L_rcon = mean_{t in D} relu(m - (logp_own(t) - logp_donor(t)))   (per-row mean, then mean over rc rows).
The main report sample (gt cue, dropout 0.3, LM loss) is unchanged.
"""
from __future__ import annotations

import difflib
import random

from m4_common import CUE_PREFIX, MEAS_PREFIX, replace_cue
from tr_data import chatml_tr
from tr_data_w import TRWDataset


def strip_cue_meas(prompt):
    p = replace_cue(prompt, {})
    lines = [ln for ln in p.split("\n") if not ln.startswith(MEAS_PREFIX)]
    assert not any(ln.startswith(CUE_PREFIX) for ln in lines)
    return "\n".join(lines)


def diff_mask(own, donor):
    """1 for own tokens outside the matching blocks of a token-id alignment with donor"""
    m = [1] * len(own)
    for blk in difflib.SequenceMatcher(None, own, donor, autojunk=False).get_matching_blocks():
        for k in range(blk.a, blk.a + blk.size):
            m[k] = 0
    return m


class TRRDataset(TRWDataset):
    def __init__(self, *args, rcon_p=0.0, rcon_seed=0, **kw):
        super().__init__(*args, **kw)
        self.rcon_p, self.rcon_seed = rcon_p, rcon_seed
        nr = sum(p["mode"] != "qa" for p in self.plan)
        print(f"[rcon] p {rcon_p} on {nr} report rows (expected {nr * rcon_p:.0f} contrastive pairs / epoch)", flush=True)

    def rc_item(self, i, r):
        rng = random.Random(self.rcon_seed * 1000003 + i)
        if rng.random() >= self.rcon_p:
            return None
        own = self.tk(r.get("target", ""), add_special_tokens=False)["input_ids"]
        if not own:
            return None
        dm = None
        for _ in range(8):
            d = self.rows[rng.randrange(len(self.rows))]
            if d["case_id"] == r["case_id"]:
                continue
            don = self.tk(d.get("target", ""), add_special_tokens=False)["input_ids"]
            if don == own:
                continue
            dm = diff_mask(own, don)
            if sum(dm):
                break
            dm = None
        if dm is None:
            return None
        p = self.tk(chatml_tr(strip_cue_meas(r["prompt"]), self.layout, self.backbone), add_special_tokens=False)["input_ids"]
        assert sum(x == self.img_id for x in p) == self.n_img
        t = own + self.end_ids
        n = self.max_len - len(p)
        if len(t) > n:
            t, dm = t[:max(n, 1)], dm[:max(n, 1)]
        dmf = [0] * len(p) + dm + [0] * (len(t) - len(dm))
        dtok, dmask = self.features(d)
        return {"ids": p + t, "lab": [-100] * len(p) + t, "dm": dmf, "dtok": dtok, "dmask": dmask,
                "n_tgt": len(own), "n_diff": sum(dm), "donor": d["case_id"]}

    def __getitem__(self, i):
        item = super().__getitem__(i)
        if self.rcon_p > 0 and not item["is_qa"]:
            rc = self.rc_item(i, self.rows[self.by_id[self.plan[i]["case_id"]]])
            if rc is not None:
                item["rc"] = rc
        return item
