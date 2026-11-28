"""Capture hook injected into the ORIGINAL head scripts by refit_*.py patchers (no recipe change).
- wrap(Probe)     : records constructor args on every Probe instance (m._ctor).
- stat(mu, sd)    : records every standardisation (mu, sd) computed by the script, in order.
- cap(m, loc, glb): called right after `m.load_state_dict(bst)`; keeps the fit iff the prediction index array
                    equals the script's val index array (global REFIT_VALVAR, default 'vai') = the full-train refit.
Everything is written to $REFIT_CAP (torch.save) after every capture, so nothing lives only in memory."""
import os, numpy as np, torch

CAP = {"fits": [], "stats": []}
OUT = os.environ.get("REFIT_CAP")
VALVAR = os.environ.get("REFIT_VALVAR", "vai")


def wrap(cls):
    class Wrapped(cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self._ctor = (cls.__name__, a, k)
    Wrapped.__name__ = cls.__name__
    Wrapped.__qualname__ = cls.__qualname__
    return Wrapped


def _small(v):
    return isinstance(v, (int, float, str, bool, dict, list, tuple, type(None))) and len(repr(v)) < 4000


def _dump():
    if OUT:
        torch.save(CAP, OUT + ".tmp"); os.replace(OUT + ".tmp", OUT)


def stat(mu, sd, loc=None):
    t = lambda x: x.detach().cpu().clone() if torch.is_tensor(x) else torch.as_tensor(np.asarray(x)).clone()
    tag = {k: int(v) for k, v in (loc or {}).items() if k in ("u", "r") and isinstance(v, (int, np.integer))}
    if loc is not None and "X" in loc and hasattr(loc["X"], "shape"): tag["X_shape"] = tuple(loc["X"].shape)
    CAP["stats"].append({"mu": t(mu), "sd": t(sd), "tag": tag}); _dump()


def cap(m, loc, glb):
    va = glb.get(VALVAR)
    full, key = False, None
    if va is not None:
        va = np.asarray(va)
        for k, v in loc.items():
            if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype.kind in "iu" and len(v) == len(va) and np.array_equal(v, va):
                full, key = True, k
    if not full and os.environ.get("REFIT_ALL") != "1":
        return
    CAP["fits"].append(dict(state={k: v.detach().cpu().clone() for k, v in m.state_dict().items()},
                            ctor=getattr(m, "_ctor", None), cls=type(m).__name__,
                            loc={k: v for k, v in loc.items() if _small(v)},
                            name=glb.get("name"), glb_small={k: glb[k] for k in ("VAR", "tg", "variant", "code", "vname", "vn", "view", "tgt") if k in glb and _small(glb[k])},
                            full=full, pred_key=key, n_val=None if va is None else int(len(va)),
                            stats_so_far=len(CAP["stats"])))
    _dump()
