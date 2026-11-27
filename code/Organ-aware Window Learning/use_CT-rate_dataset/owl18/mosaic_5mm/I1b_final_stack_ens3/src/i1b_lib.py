"""I1b (= I1 with MIL v2 3-seed ensemble) shared model classes; copied verbatim from I1_final_stack/src/i1_lib.py,
only SCHEMES/design gain the optional G block (S5).  I1 (importable so the joblib bundle can be re-loaded):
  hgb()      = D_full_stack first-level HistGBM config (unchanged)
  ResidHGB   = S4 first level: R_sd and res_mad are residualised on [lung volume, whole-lung HU p50, age] by OLS fitted on the
               training rows of THIS fit only, the covariate columns are then dropped, and the same HistGBM is fitted.
  Stacker    = StandardScaler -> LogisticRegression(C=1) on a named design (see i1_stack.design)."""
import numpy as np


def hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


class ResidHGB:
    """X columns = [het cols ..., res_mad, lung_ml, whole_p50, age]; resid_idx = column indices of R_sd and res_mad;
    cov_idx = indices of the 3 covariates (dropped after residualisation)."""

    def __init__(self, resid_idx, cov_idx):
        self.resid_idx = list(resid_idx); self.cov_idx = list(cov_idx)

    def _C(self, X):
        C = X[:, self.cov_idx].astype(float).copy()
        for j in range(C.shape[1]):
            C[np.isnan(C[:, j]), j] = self.med[j]
        return np.c_[np.ones(len(C)), C]

    def transform(self, X):
        C = self._C(X); Xr = X.astype(np.float64).copy()
        for c, b in zip(self.resid_idx, self.beta):
            Xr[:, c] = X[:, c] - C @ b
        keep = [j for j in range(X.shape[1]) if j not in self.cov_idx]
        return Xr[:, keep].astype(np.float32)

    def fit(self, X, y):
        self.med = np.nanmedian(X[:, self.cov_idx].astype(float), 0)
        C = self._C(X); self.beta = []
        for c in self.resid_idx:
            ok = ~np.isnan(X[:, c])
            self.beta.append(np.linalg.lstsq(C[ok], X[ok, c].astype(float), rcond=None)[0])
        self.m = hgb().fit(self.transform(X), y)
        return self

    def decision_function(self, X):
        return self.m.decision_function(self.transform(X))


# ---------------------------------------------------------------------------------------------------------------- designs
SCHEMES = {  # name: (het first-level key, extra blocks)  -- I1b runs S0 (sanity), S1 (official), S5 (S1 + G_dethead, optional)
    "S0_D重建": ("het", []),
    "S1_D+MIL": ("het", ["mil"]),
    "S5_S1+G": ("het", ["mil", "g"]),
}
INTER_NAMES = ["z_lv", "z_laa", "MIL×肺容積", "MIL×年齡", "MIL×LAA", "D×肺容積", "D×年齡", "D×LAA"]


def dcore_cols(d, hk):
    """D_best stacker inputs: [logit s5, f_dens, f_het(or f_hetres), age(filled), male, sex_missing]"""
    return np.c_[d["ls5"], d["f_dens"], d["f_" + hk], d["ag"], d["male"], d["sexna"]]


def design(scheme, d, st):
    """d: dict of 1-D arrays (+ 'o17' 2-D, 'Dz_<hk>' = D-core logit); st: standardisation stats from the training rows."""
    hk, blocks = SCHEMES[scheme]
    cols = [dcore_cols(d, hk)]
    if "mil" in blocks:
        cols.append(d["mil"][:, None])
    if "inter" in blocks:
        z = lambda k, v: (v - st[k][0]) / st[k][1]
        zlv, zag, zlaa, zmil, zD = z("lv", d["lv"]), z("ag", d["ag"]), z("laa", d["laa"]), z("mil", d["mil"]), z("Dz_" + hk, d["Dz_" + hk])
        cols.append(np.c_[zlv, zlaa, zmil * zlv, zmil * zag, zmil * zlaa, zD * zlv, zD * zag, zD * zlaa])
    if "o17" in blocks:
        cols.append(d["o17"])
    if "g" in blocks:
        cols.append(d["g"][:, None])
    return np.concatenate(cols, 1)


def predict(bundle, d):
    """Apply the saved final model.  d must hold: ls5 (logit s5), X_dens, X_het or X_hetres (first-level matrices, column order
    as bundle['columns']), age (NaN allowed), male, sexna, mil (MIL v2 3-seed z-logit ensemble score = I2_MILv2 'score'; NaN -> bundle['mil_fill']), g (G_dethead score, only for S5), lv (lung_ml_5mm),
    laa (whole_laa950), o17 (logit of the other 17 opt6_5mm final columns, order bundle['o17_names']).  Returns probability."""
    d = dict(d)
    hk = SCHEMES[bundle["scheme"]][0]
    d["ag"] = np.where(np.isnan(d["age"]), bundle["age_median"], d["age"])
    d["mil"] = np.where(np.isnan(d["mil"]), bundle["mil_fill"], d["mil"])
    d["f_dens"] = bundle["first_level"]["dens"].decision_function(d["X_dens"])
    d["f_" + hk] = bundle["first_level"][hk].decision_function(d["X_" + hk])
    sc, lr = bundle["dcore"][hk]
    d["Dz_" + hk] = lr.decision_function(sc.transform(dcore_cols(d, hk)))
    sc, lr = bundle["stacker"]
    return lr.predict_proba(sc.transform(design(bundle["scheme"], d, bundle["stats"])))[:, 1]
