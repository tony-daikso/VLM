"""Method-4 A+ per-unit / grade cues (OWL + Pillar-0 stacks of pillar/optionA optA.py + build_aplus.py), refit on Merlin
train and saved by refit_pillar_cues.py. Uses ONLY the files in this directory (models/report_cues/).

cue(name, inputs) -> probability (array; NaN where the unit is not scored)
  name "kidney"   : inputs owl=[2] peer OWL kidney unit-probe prob (right, left; NaN = unit absent),
                    pillar=dict(vec64=[118,384], vec16=[118,384], w64=[118], w16=[118])          -> [2]  (kid_right, kid_left)
  name "vertebra" : owl=[10] peer OWL vertebra unit-probe prob (T8..L5), pillar=..., m4=[10, 10] raw geometry
                    (columns M4_COLS["vertebra"], per level)                                       -> [10] (T8..L5)
  name "hs_grade" : owl=float calibrated production prob of hepatic_steatosis, pillar=..., liver_hu_med, spleen_hu_med -> float
  name "asc_amount" / "ath_grade": owl=float calibrated production prob of ascites / atherosclerosis, pillar=...       -> float
cue_batch(name, inputs) takes the same keys with a leading batch dimension."""
import os, numpy as np, joblib, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
VERT = {"T8": 36, "T9": 35, "T10": 34, "T11": 33, "T12": 32, "L1": 31, "L2": 30, "L3": 29, "L4": 28, "L5": 27}
LEVELS = list(VERT)
UNIT_LABELS = {"kidney": [[2], [3]], "vertebra": [[VERT[lv]] for lv in LEVELS]}        # TS total ids (right, left kidney)
GRADE_UNITS = {"hs_grade": [[5], [1]], "asc_amount": [[5], [1], [18], [20], [21]], "ath_grade": [[52], [65, 66]]}
M4_COLS = {"kidney": ["flcc_ml", "sinus_fl_ml", "lowhu_frac", "lowhu_ml", "flcc_ap_mm", "flcc_tr_mm", "shell_fl", "cyst_ml", "ml"],
           "vertebra": ["g15_loss", "g15_loss_a", "g15_loss_m", "g15_loss_p", "g15_wedge", "g15_crush", "g15_bicon", "ml_nb",
                        "zext_nb", "g15_hu_body"]}
_C = {}


def _load(f):
    if f not in _C:
        p = os.path.join(HERE, f)
        _C[f] = torch.load(p, map_location="cpu", weights_only=False) if f.endswith(".pt") else joblib.load(p)
    return _C[f]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def comp(pil, labels, res="64"):
    """optA.PF.comp: w-weighted composite of the TS labels (zeros if absent). pil arrays with batch dim [N,118,...]."""
    V, Wt = np.asarray(pil["vec" + res]), np.asarray(pil["w" + res])
    num = np.zeros((V.shape[0], 384), np.float32); den = np.zeros(V.shape[0], np.float32)
    for lb in labels:
        w = Wt[:, lb].astype(np.float32)
        num += w[:, None] * V[:, lb].astype(np.float32); den += w
    return np.where(den[:, None] > 0, num / np.maximum(den, 1e-9)[:, None], 0).astype(np.float32)


class UnitMLP(nn.Module):
    """verbatim copy of report_gen/m4/code_f/improve/unit_probe.py train_model.M (kind = mlp | logistic)."""
    def __init__(self, T, D, nU, kind):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(D)
        self.ue = nn.Embedding(nU, 64 if kind == "mlp" else 1)
        if kind == "mlp":
            self.proj = nn.Linear(D, 32)
            self.pos = nn.Parameter(torch.zeros(T, 32))
            self.head = nn.Sequential(nn.Linear(T * 32 + 64, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 1))
        else:
            self.lin = nn.Linear(T * D, 1)

    def forward(self, x, u):
        x = self.norm(x.float())
        if self.kind == "mlp":
            h = (self.proj(x) + self.pos).flatten(1)
            return self.head(torch.cat([h, self.ue(u)], 1)).squeeze(1)
        return self.lin(x.flatten(1)).squeeze(1) + self.ue(u).squeeze(1)


def pillar_unit_prob(task, pil):
    """[N, nU] Pillar unit-probe prob (p64_16 tokens: [64-composite, 16-composite] per unit, float16 as in optA.unit_feats)."""
    S = _load(f"{task}_pillar_unit_probe.pt")
    labs = UNIT_LABELS[task]
    F = np.stack([np.stack([comp(pil, lb, res) for lb in labs], 1) for res in ("64", "16")], 2).astype(np.float16)  # [N,nU,2,384]
    m = UnitMLP(S["T"], S["D"], S["nU"], S["kind"]); m.load_state_dict(S["state"]); m.eval()
    N, nU = F.shape[:2]
    u = np.tile(np.arange(nU), N)
    with torch.no_grad():
        p = torch.sigmoid(m(torch.from_numpy(F.reshape(N * nU, *F.shape[2:])), torch.from_numpy(u).long())).numpy()
    return p.reshape(N, nU)


def unit_stack_apply(S, Zu, present):
    N, nU, p = Zu.shape
    rn, ru = np.where(present)
    Z = np.c_[Zu[rn, ru], np.eye(nU)[ru]]
    miss = np.isnan(Z[:, :p]).astype(float)
    Z = np.c_[np.where(np.isnan(Z), S["med"], Z), miss[:, S["miss_keep"]]]
    out = np.full((N, nU), np.nan)
    if len(rn): out[rn, ru] = S["model"].predict_proba(Z)[:, 1]
    return out


def m4_signed(Z):
    Z = np.asarray(Z, float)
    return np.sign(Z) * np.log1p(np.abs(Z))


def cue_batch(name, x):
    if name in ("kidney", "vertebra"):
        owl = np.asarray(x["owl"], float)
        present = ~np.isnan(owl)
        pu = pillar_unit_prob(name, x["pillar"])
        parts = [logit(np.where(present, owl, np.nan))[..., None], logit(np.where(present, pu, np.nan))[..., None]]
        if name == "vertebra":
            parts.append(m4_signed(x["m4"]))
        return unit_stack_apply(_load(f"{name}_stack.joblib"), np.concatenate(parts, -1), present)
    G = _load(f"{name}.joblib")
    Xu = np.concatenate([comp(x["pillar"], g) for g in GRADE_UNITS[name]], 1)
    pu = (G["pillar_scaler"].transform(Xu) @ G["pillar_coef"].T).ravel() + G["pillar_intercept"][0]
    Z = np.c_[logit(x["owl"]), pu]
    if name == "hs_grade":
        Z = np.c_[Z, -(np.asarray(x["liver_hu_med"], float) - np.asarray(x["spleen_hu_med"], float))]
    Z = np.where(np.isnan(Z), G["stack_med"], Z)
    return 1 / (1 + np.exp(-G["stack_model"].decision_function(Z)))


def cue(name, inputs):
    b = {k: ({kk: np.asarray(vv)[None] for kk, vv in v.items()} if isinstance(v, dict) else np.asarray(v, float)[None])
         for k, v in inputs.items()}
    r = cue_batch(name, b)[0]
    return r if np.ndim(r) else float(r)
