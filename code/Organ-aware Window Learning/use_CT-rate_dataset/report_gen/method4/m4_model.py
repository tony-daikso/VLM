"""Method 4 model: OWL unit tokens (+ type embedding) -> Perceiver resampler (32 latents) -> MLP -> LLM hidden size,
scattered into the prompt at the 32 <|image_pad|> positions of a causal LM (Lingshu-7B LLM part = Qwen2.5-7B).

Text-only ablation = the same LLM / prompt / LoRA with no adapter and no image placeholder.
"""
from __future__ import annotations

import csv
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from m4_common import DISEASES, RES_GROUPS

FIELDS = ["group", "unit", "region", "window", "pool"]


def read_token_meta(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["tok"]))
    return rows


class TypeEmbedding(nn.Module):
    """Sum of learned embeddings of each token's (group, group/unit, region, window, pool) from token_meta.csv.
    Every study has the same token layout, so this tells the resampler which unit / window / pool a vector is."""

    def __init__(self, meta_rows, dim):
        super().__init__()
        ids, self.vocab = [], {}
        for f in FIELDS:
            vals = [(r["group"] + "/" + r[f]) if f == "unit" else r[f] for r in meta_rows]
            voc = {v: i for i, v in enumerate(sorted(set(vals)))}
            self.vocab[f] = voc
            ids.append([voc[v] for v in vals])
        self.register_buffer("ids", torch.tensor(ids, dtype=torch.long).T.contiguous(), persistent=False)  # [T, 5]
        self.embs = nn.ModuleList(nn.Embedding(len(self.vocab[f]), dim) for f in FIELDS)
        for e in self.embs:
            nn.init.normal_(e.weight, std=0.02)

    def forward(self):
        return sum(e(self.ids[:, i]) for i, e in enumerate(self.embs))  # [T, dim]


class ResamplerLayer(nn.Module):
    def __init__(self, dim, heads, ff_mult):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.GELU(), nn.Linear(dim * ff_mult, dim))

    def forward(self, lat, x, key_pad, attn_mask=None):
        q = self.ln_q(lat)
        kv = torch.cat([self.ln_kv(x), q], 1)                    # Flamingo: latents also attend to themselves
        # (11-14 fix) was zeros_like(key_pad[:, :n_latents]): too short when 1 + T < n_latents (RADAR-only 27 tokens);
        # identical values whenever 1 + T >= n_latents (every run so far)
        kp = torch.cat([key_pad, key_pad.new_zeros(key_pad.shape[0], q.shape[1])], 1)
        if attn_mask is not None:                                 # merge both into one float mask (no dtype clash)
            m = torch.zeros(kp.shape[0], q.shape[1], kp.shape[1], device=q.device, dtype=q.dtype)
            m = m.masked_fill(kp[:, None, :] | attn_mask[None], float("-inf"))
            m = m.repeat_interleave(self.attn.num_heads, 0)
            lat = lat + self.attn(q, kv, kv, attn_mask=m, need_weights=False)[0]
            return lat + self.ff(self.ln_ff(lat))
        lat = lat + self.attn(q, kv, kv, key_padding_mask=kp, need_weights=False)[0]
        return lat + self.ff(self.ln_ff(lat))


def group_attn_mask(meta_rows, n_latents):
    """--resampler-groups: bool [n_latents, 1 + T + n_latents], True = blocked. Latents of an anatomical group see the
    null token, the tokens of their group and the latents of their group only."""
    assert sum(n for _, n, _ in RES_GROUPS) == n_latents, "RES_GROUPS latents must add up to n_latents"
    tok_g = []
    for r in meta_rows:
        g = next((i for i, (_, _, mem) in enumerate(RES_GROUPS)
                  if any(r["group"] == mg and (mu == "*" or r["unit"] == mu) for mg, mu in mem)), None)
        if g is None:
            raise ValueError(f"token {r['group']}/{r['unit']} has no resampler group")
        tok_g.append(g)
    lat_g = [i for i, (_, n, _) in enumerate(RES_GROUPS) for _ in range(n)]
    T = len(meta_rows)
    m = torch.ones(n_latents, 1 + T + n_latents, dtype=torch.bool)
    m[:, 0] = False
    tg, lg = torch.tensor(tok_g), torch.tensor(lat_g)
    m[:, 1:1 + T] = lg[:, None] != tg[None, :]
    m[:, 1 + T:] = lg[:, None] != lg[None, :]
    return m


def source_layout(meta_rows):
    """Multi-source token_meta (columns "src" and "dim", e.g. pack_owl_radar.py): -> [(src, dim, first_tok, n_tok)]
    in token order (each source's tokens must be contiguous). Single-source meta (no "src"/"dim" column, e.g.
    pack_radar.py or Merlin pack_features.py) -> None = the original single LayerNorm + Linear input path."""
    if not meta_rows or not meta_rows[0].get("src") or not meta_rows[0].get("dim"):
        return None
    out = []
    for r in meta_rows:
        s, d = r["src"], int(r["dim"])
        if out and out[-1][0] == s:
            assert out[-1][1] == d, f"source {s}: mixed dims"
            out[-1][3] += 1
        else:
            assert s not in [o[0] for o in out], f"source {s}: tokens are not contiguous in token_meta"
            out.append([s, d, int(r["tok"]), 1])
    return [tuple(o) for o in out]


class ImageAdapter(nn.Module):
    """[B, T, 448] OWL vectors + mask -> [B, n_latents, llm_hidden].
    Options (off by default): aux_unit=True adds a per-token head predicting 14 unit-level abnormality logits
    (--aux-unit-loss); groups=True restricts each latent to one anatomical group (--resampler-groups).
    Multi-source (CT-RATE 11-14): when token_meta has "src" / "dim" columns, every source gets its own
    LayerNorm + Linear(dim -> res dim) on the first `dim` columns of its tokens (npz tok is zero-padded to the widest
    source); in_dim is then ignored. The source / unit identity comes from the type embedding (group = source,
    group/unit = unit). Without those columns nothing changes (same modules, same init order, same state_dict keys)."""

    def __init__(self, meta_rows, llm_hidden, in_dim=448, dim=1024, n_latents=32, depth=2, heads=8, ff_mult=4,
                 aux_unit=False, groups=False):
        super().__init__()
        self.aux_head = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, len(DISEASES))) if aux_unit else None
        if groups:
            self.register_buffer("grp_mask", group_attn_mask(meta_rows, n_latents), persistent=False)
        else:
            self.grp_mask = None
        self.last_aux_logits = None
        self.src_layout = source_layout(meta_rows)
        if self.src_layout is None:
            self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        else:
            self.inp_src = nn.ModuleDict({s: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dim))
                                          for s, d, _, _ in self.src_layout})
        self.type_emb = TypeEmbedding(meta_rows, dim)
        self.null = nn.Parameter(torch.zeros(1, 1, dim))          # always-valid key: no NaN when a study has no unit
        self.latents = nn.Parameter(torch.randn(n_latents, dim) * 0.02)
        self.layers = nn.ModuleList(ResamplerLayer(dim, heads, ff_mult) for _ in range(depth))
        self.out_ln = nn.LayerNorm(dim)
        self.proj = nn.Sequential(nn.Linear(dim, llm_hidden), nn.GELU(), nn.Linear(llm_hidden, llm_hidden))
        self.n_latents = n_latents

    def forward(self, tok, mask):
        B = tok.shape[0]
        if self.src_layout is None:
            x = self.inp(tok.float()) + self.type_emb()[None]
        else:
            assert tok.shape[1] == sum(n for _, _, _, n in self.src_layout), "token count differs from token_meta"
            x = torch.cat([self.inp_src[s](tok[:, t0:t0 + n, :d].float()) for s, d, t0, n in self.src_layout], 1)
            x = x + self.type_emb()[None]
        self.last_aux_logits = self.aux_head(x) if self.aux_head is not None else None   # [B, T, 14]
        x = torch.cat([self.null.expand(B, 1, -1), x], 1)
        key_pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=mask.device), ~mask.bool()], 1)
        lat = self.latents[None].expand(B, -1, -1)
        for layer in self.layers:
            lat = layer(lat, x, key_pad, self.grp_mask)
        return self.proj(self.out_ln(lat))


class ReportGenModel(nn.Module):
    def __init__(self, llm, adapter: ImageAdapter | None, img_token_id: int | None):
        super().__init__()
        self.llm, self.adapter, self.img_token_id = llm, adapter, img_token_id

    def embed(self, input_ids, tok=None, mask=None):
        emb = self.llm.get_input_embeddings()(input_ids)
        if self.adapter is None or tok is None:
            return emb
        img = self.adapter(tok, mask).to(emb.dtype)                # [B, 32, H]
        pos = input_ids == self.img_token_id
        assert int(pos.sum()) == img.shape[0] * img.shape[1], "every row needs exactly n_latents image placeholders"
        return emb.masked_scatter(pos.unsqueeze(-1), img.reshape(-1, img.shape[-1]))

    def forward(self, input_ids, attention_mask, labels=None, tok=None, mask=None, unit_labels=None, loss_w=None,
                aux_weight=0.0):
        """Baseline (no loss_w, aux_weight 0): exactly the HF causal-LM loss. Returns .loss, .lm_loss, .aux_loss."""
        emb = self.embed(input_ids, tok, mask)
        if loss_w is None:
            out = self.llm(inputs_embeds=emb, attention_mask=attention_mask, labels=labels)
            lm = out.loss
        else:                                                    # --attr-token-weight: weighted token CE
            out = self.llm(inputs_embeds=emb, attention_mask=attention_mask)
            lg, lb, w = out.logits[:, :-1].float(), labels[:, 1:], loss_w[:, 1:].float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), lb.reshape(-1), ignore_index=-100, reduction="none")
            w = w.reshape(-1) * (lb.reshape(-1) != -100)
            lm = (ce * w).sum() / w.sum().clamp_min(1e-6)
        aux = None
        if aux_weight and unit_labels is not None and self.adapter is not None and self.adapter.last_aux_logits is not None:
            al, ul = self.adapter.last_aux_logits.float(), unit_labels
            keep = ul >= 0
            aux = F.binary_cross_entropy_with_logits(al[keep], ul[keep].float()) if keep.any() else al.sum() * 0
        loss = lm if aux is None else lm + aux_weight * aux
        return SimpleNamespace(loss=loss, lm_loss=lm, aux_loss=aux, logits=getattr(out, "logits", None))

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, tok=None, mask=None, max_new_tokens=320, eos_token_id=None,
                 pad_token_id=None, **kw):
        emb = self.embed(input_ids, tok, mask)
        return self.llm.generate(inputs_embeds=emb, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                                 do_sample=False, num_beams=1, eos_token_id=eos_token_id, pad_token_id=pad_token_id,
                                 **kw)
