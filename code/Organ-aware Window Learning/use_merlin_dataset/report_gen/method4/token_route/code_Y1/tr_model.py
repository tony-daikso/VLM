"""Token route model (arms X1 / X2 / X3).

UnitTokenizer: no global resampler. OWL tokens [B, 1082, 448] (unit order, build_tr_data.py) -> LayerNorm + Linear
448->dim + type embedding (group / unit / region / window / pool, m4_model.TypeEmbedding) -> per unit, q_u learned
queries (2, or 3 for region-crop units) cross-attend over that unit's tokens only (+ a per-unit null key so a unit with
no valid token never gives NaN) -> LayerNorm -> MLP dim->H->H. Output [B, n_img, H] in unit order, scattered into the
prompt's <|image_pad|> positions (each unit's placeholders follow its text label).

TRModel: LM loss computed only at target positions (lm_head on the selected hidden states: same value as the HF
causal-LM loss, far less memory); optional per-token weights (X3); optional aux heads (X2 / X3) on decoder block
outputs at the unit token positions.
Layer numbering follows the probe convention (probe_tokens llm_U_gt extract_hs.py): layer k = hidden_states[k] =
output of decoder block k counted from 1, i.e. model.layers[k - 1]; 27 = output of block 27 of 28 (pre final norm).
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from m4_common import DISEASES
from m4_model import TypeEmbedding


class PoolLayer(nn.Module):
    def __init__(self, dim, heads, ff_mult):
        super().__init__()
        self.ln_q, self.ln_kv, self.ln_ff = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.GELU(), nn.Linear(dim * ff_mult, dim))

    def forward(self, q, kv, key_pad):
        q = q + self.attn(self.ln_q(q), self.ln_kv(kv), self.ln_kv(kv), key_padding_mask=key_pad, need_weights=False)[0]
        return q + self.ff(self.ln_ff(q))


class UnitTokenizer(nn.Module):
    def __init__(self, meta_rows, layout, llm_hidden, in_dim=448, dim=1024, depth=1, heads=8, ff_mult=2):
        super().__init__()
        units = layout["units"]
        U, T = len(units), len(meta_rows)
        tmax, qmax = max(u["n_tok"] for u in units), max(u["q"] for u in units)
        gidx = torch.full((U, tmax), T, dtype=torch.long)                   # T = index of an all-zero pad row
        gpad = torch.ones(U, tmax, dtype=torch.bool)
        qsel, tok_unit = [], []
        for i, u in enumerate(units):
            gidx[i, : u["n_tok"]] = torch.arange(u["start"], u["end"])
            gpad[i, : u["n_tok"]] = False
            qsel += [i * qmax + j for j in range(u["q"])]
            tok_unit += [i] * u["q"]
        self.register_buffer("gidx", gidx, persistent=False)
        self.register_buffer("gpad", gpad, persistent=False)
        self.register_buffer("qsel", torch.tensor(qsel), persistent=False)
        self.register_buffer("tok_unit", torch.tensor(tok_unit), persistent=False)   # image token -> unit index
        self.U, self.T, self.tmax, self.qmax, self.n_img = U, T, tmax, qmax, len(qsel)
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, dim))
        self.type_emb = TypeEmbedding(meta_rows, dim)
        self.queries = nn.Parameter(torch.randn(U, qmax, dim) * 0.02)
        self.null = nn.Parameter(torch.zeros(U, 1, dim))
        self.layers = nn.ModuleList(PoolLayer(dim, heads, ff_mult) for _ in range(depth))
        self.out_ln = nn.LayerNorm(dim)
        self.proj = nn.Sequential(nn.Linear(dim, llm_hidden), nn.GELU(), nn.Linear(llm_hidden, llm_hidden))

    def forward(self, tok, mask):
        """tok [B, T, 448], mask [B, T] -> [B, n_img, H]"""
        B = tok.shape[0]
        x = self.inp(tok.float()) + self.type_emb()[None]                    # [B, T, d]
        x = torch.cat([x, x.new_zeros(B, 1, x.shape[-1])], 1)
        m = torch.cat([mask.bool(), mask.new_zeros(B, 1, dtype=torch.bool)], 1)
        kv = x[:, self.gidx]                                                  # [B, U, tmax, d]
        pad = self.gpad[None] | ~m[:, self.gidx]                              # [B, U, tmax]
        d = kv.shape[-1]
        kv = torch.cat([self.null[None].expand(B, -1, -1, -1), kv], 2).reshape(B * self.U, 1 + self.tmax, d)
        pad = torch.cat([pad.new_zeros(B, self.U, 1), pad], 2).reshape(B * self.U, 1 + self.tmax)
        q = self.queries[None].expand(B, -1, -1, -1).reshape(B * self.U, self.qmax, d)
        for layer in self.layers:
            q = layer(q, kv, pad)
        q = q.reshape(B, self.U * self.qmax, d)[:, self.qsel]                 # [B, n_img, d]
        return self.proj(self.out_ln(q))


class AuxHeads(nn.Module):
    """one head per layer: LayerNorm(H) -> Linear(H, 256) -> GELU -> Linear(256, 14) on the mean hidden state of each
    unit's image tokens; logits for (unit, disease) pairs without a label are ignored by the loss."""

    def __init__(self, hidden, layers, n_out=len(DISEASES), mid=256):
        super().__init__()
        self.layers = list(layers)
        self.heads = nn.ModuleDict({str(l): nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, mid), nn.GELU(),
                                                          nn.Linear(mid, n_out)) for l in self.layers})

    def forward(self, l, h):
        return self.heads[str(l)](h.float())


def causal_lm_parts(llm):
    """(decoder Qwen2Model, lm_head) for a plain causal LM or a peft-wrapped one."""
    base = llm.get_base_model() if hasattr(llm, "get_base_model") else llm
    return base.model, base.lm_head


class TRModel(nn.Module):
    def __init__(self, llm, tokenizer_mod: UnitTokenizer, img_token_id: int, aux: AuxHeads | None = None):
        super().__init__()
        self.llm, self.unit_tok, self.img_token_id, self.aux = llm, tokenizer_mod, img_token_id, aux
        self._cap, self._capture = {}, False
        self._hooks = []
        if aux is not None:
            dec, _ = causal_lm_parts(llm)
            for l in aux.layers:
                self._hooks.append(dec.layers[l - 1].register_forward_hook(self._hook(l)))

    def _hook(self, l):
        def f(_mod, _inp, out):
            if self._capture:
                self._cap[l] = out[0] if isinstance(out, tuple) else out
        return f

    def embed(self, input_ids, tok, mask):
        emb = self.llm.get_input_embeddings()(input_ids)
        img = self.unit_tok(tok, mask).to(emb.dtype)                        # [B, n_img, H]
        pos = input_ids == self.img_token_id
        assert int(pos.sum()) == img.shape[0] * img.shape[1], "every row needs exactly n_img image placeholders"
        return emb.masked_scatter(pos.unsqueeze(-1), img.reshape(-1, img.shape[-1])), pos

    def forward(self, input_ids, attention_mask, labels, tok, mask, loss_w=None, aux_y=None, aux_weight=0.0):
        """labels [B, L] (-100 = no loss); loss_w [B, L] token weights (X3) or None; aux_y [B, U, 14] int8 (-1 = no
        label) or None. LM loss = sum(w * ce) / n_target_tokens (w = 1 -> the HF mean CE). Returns .loss, .lm_loss,
        .lm_loss_plain (unweighted mean CE, comparable across arms), .aux_loss, .aux_per_layer."""
        emb, img_pos = self.embed(input_ids, tok, mask)
        dec, lm_head = causal_lm_parts(self.llm)
        use_aux = self.aux is not None and aux_y is not None and aux_weight > 0
        self._capture, self._cap = use_aux, {}
        try:
            h = dec(inputs_embeds=emb, attention_mask=attention_mask).last_hidden_state
        finally:
            self._capture = False
        lab = labels[:, 1:]
        sel = lab != -100
        logits = lm_head(h[:, :-1][sel]).float()                            # [n_tgt, V]
        ce = F.cross_entropy(logits, lab[sel], reduction="none")
        n = ce.numel()
        plain = ce.sum() / max(n, 1)
        lm = (ce * loss_w[:, 1:][sel].float()).sum() / max(n, 1) if loss_w is not None else plain
        aux, per = None, {}
        if use_aux:
            B, U = aux_y.shape[0], self.unit_tok.U
            keep = aux_y >= 0
            cnt = torch.zeros(U, device=emb.device).index_add_(0, self.unit_tok.tok_unit,
                                                               torch.ones_like(self.unit_tok.tok_unit, dtype=torch.float))
            for l in self.aux.layers:
                hl = self._cap[l][img_pos].reshape(B, -1, h.shape[-1]).float()   # [B, n_img, H]
                hu = torch.zeros(B, U, hl.shape[-1], device=hl.device).index_add_(1, self.unit_tok.tok_unit, hl)
                hu = hu / cnt[None, :, None]
                lg = self.aux(l, hu)                                         # [B, U, 14]
                per[l] = (F.binary_cross_entropy_with_logits(lg[keep], aux_y[keep].float())
                          if keep.any() else lg.sum() * 0)
            aux = sum(per.values()) / len(per)
        self._cap = {}
        loss = lm if aux is None else lm + aux_weight * aux
        return SimpleNamespace(loss=loss, lm_loss=lm, lm_loss_plain=plain, aux_loss=aux, aux_per_layer=per,
                               n_target=n)

    @torch.no_grad()
    def aux_logits(self, input_ids, attention_mask, tok, mask):
        """val / analysis: {layer: [B, U, 14] logits}"""
        emb, img_pos = self.embed(input_ids, tok, mask)
        dec, _ = causal_lm_parts(self.llm)
        self._capture, self._cap = True, {}
        try:
            dec(inputs_embeds=emb, attention_mask=attention_mask)
        finally:
            self._capture = False
        B, U = emb.shape[0], self.unit_tok.U
        cnt = torch.bincount(self.unit_tok.tok_unit, minlength=U).float()
        out = {}
        for l in self.aux.layers:
            hl = self._cap[l][img_pos].reshape(B, -1, emb.shape[-1]).float()
            hu = torch.zeros(B, U, hl.shape[-1], device=hl.device).index_add_(1, self.unit_tok.tok_unit, hl)
            out[l] = self.aux(l, hu / cnt[None, :, None])
        self._cap = {}
        return out

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, tok, mask, max_new_tokens=320, eos_token_id=None, pad_token_id=None,
                 **gen_kwargs):
        """greedy by default; gen_kwargs (Y1: DECODE.json, e.g. repetition_penalty / no_repeat_ngram_size) override."""
        emb, _ = self.embed(input_ids, tok, mask)
        kw = dict(do_sample=False, num_beams=1)
        kw.update(gen_kwargs)
        return self.llm.generate(inputs_embeds=emb, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                                 eos_token_id=eos_token_id, pad_token_id=pad_token_id, **kw)
