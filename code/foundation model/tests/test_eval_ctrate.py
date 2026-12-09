import numpy as np
import pandas as pd
import pytest

from fm.data.cache import cache_path
from fm.eval.ctrate_data import DISEASES, build_ctrate_table, masked_auc
from fm.eval.ml_probe import fit_multilabel, per_disease_auc, predict_multilabel
import os


def _mk(tmp_path, rows):
    cr = tmp_path / "cache"
    recs, lab = [], []
    for r in rows:
        recs.append(dict(uid=f"ctrate/{r['c']}", dataset="ctrate", case_id=r["c"], patient_id=r["p"], split=r["s"],
                         orient_flag=r.get("o", "ok")))
        if r.get("cache", True):
            os.makedirs(os.path.dirname(cache_path(str(cr), "ctrate", r["c"])), exist_ok=True)
            open(cache_path(str(cr), "ctrate", r["c"]), "wb").write(b"x")
        l = {"volume": r["c"]}
        l.update({k: (np.nan if r.get("nan") == k else r.get("y", 0)) for k in DISEASES})
        lab.append(l)
    recs.append(dict(uid="inspect/x", dataset="inspect", case_id="x", patient_id="9", split="train", orient_flag="ok"))
    pd.DataFrame(recs).to_parquet(tmp_path / "ALL.parquet")
    pd.DataFrame(lab).to_csv(tmp_path / "lab.csv", index=False)
    return str(tmp_path / "ALL.parquet"), str(cr), str(tmp_path / "lab.csv")


def test_table_filters_and_no_test(tmp_path):
    rows = [dict(c="a", p="1", s="train", y=1), dict(c="b", p="2", s="val"),
            dict(c="t", p="3", s="test_locked"), dict(c="u", p="4", s="test"),
            dict(c="z", p="5", s="train", o="affine_suspect"), dict(c="m", p="6", s="train", cache=False),
            dict(c="n", p="7", s="train", y=1, nan="lung_nodule")]
    idx, cr, lp = _mk(tmp_path, rows)
    d, st = build_ctrate_table(idx, cr, lp)
    assert set(d.case_id) == {"a", "b", "n"} and set(d.split) == {"train", "val"}
    assert st["cache_missing"] == 1 and st["orient_not_ok"] == 1
    assert st["train"]["masked"] == {"lung_nodule": 1} and st["train"]["pos"]["cardiomegaly"] == 2


def test_table_patient_leak(tmp_path):
    idx, cr, lp = _mk(tmp_path, [dict(c="a", p="1", s="train"), dict(c="b", p="1", s="val")])
    with pytest.raises(AssertionError):
        build_ctrate_table(idx, cr, lp)


def test_masked_auc():
    y = np.array([0, 1, np.nan, 1, 0])
    assert masked_auc(y, np.array([0.1, 0.9, 5.0, 0.8, 0.2])) == 1.0
    assert np.isnan(masked_auc(np.array([1, 1, np.nan]), np.array([1.0, 2.0, 3.0])))


def test_multilabel_probe():
    rng = np.random.default_rng(0)
    N, K = 600, 3
    Y = rng.integers(0, 2, (N, K)).astype(float)
    X = rng.normal(size=(N, 12))
    X[:, 0] += 2.5 * Y[:, 0]; X[:, 1] += 2.5 * Y[:, 1]            # 疾病 0、1 可分，疾病 2 純雜訊
    Y[rng.random(N) < 0.1, 0] = np.nan                              # 遮罩
    Y[:, 1][:] = np.where(np.arange(N) < 5, np.nan, Y[:, 1])
    m = fit_multilabel(X[:450], Y[:450], seed=0, cv_max=200, n_jobs=1)
    auc = per_disease_auc(Y[450:], predict_multilabel(m, X[450:]))
    assert auc[0] > 0.85 and auc[1] > 0.85 and abs(auc[2] - 0.5) < 0.2
    Y2 = Y.copy(); Y2[:, 2] = 0                                      # 單一類別 -> clf None、AUC NaN
    m2 = fit_multilabel(X[:450], Y2[:450], seed=0, cv_max=200, n_jobs=1)
    assert m2["clfs"][2] is None and np.isnan(per_disease_auc(Y2[450:], predict_multilabel(m2, X[450:]))[2])
