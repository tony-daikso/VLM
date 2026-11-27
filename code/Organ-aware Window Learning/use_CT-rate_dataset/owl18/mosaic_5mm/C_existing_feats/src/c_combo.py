"""C 組 步驟 3：所有合格特徵集一起。
  ALL：固定 logistic 堆疊 [logit(s5) + 每個集合的 f]（不做任何挑選），同 fold cross-fit。
  NEST：巢狀前向挑選——外層 fold k 只在其餘 4 fold 內（內層 4-fold cross-fit 的 AUROC）貪婪加集合（增益 ≥ .001、最多 4 個），
        再用選到的集合擬合、預測 fold k；dev＝在全部 train 上同樣挑選後擬合一次。
注意：各集合的 f 本身是 OOF（train 時沒看過該 fold），堆疊層只有少數係數；仍有二階洩漏（f 的模型看過其他 fold），屬標準 stacking 做法。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c_common import *
from sklearn.linear_model import LogisticRegression

install_guard()
M = pd.read_pickle(W + "/master.pkl")
y = M.y.values; fold = M.fold.values; tr = (M.split == "train").values; dv = (M.split == "dev").values
lab = ~np.isnan(y); ls5 = logit(M.s5.values); N = len(M)
names = [n for n in ["dens", "lobe5", "disp", "d117q", "s17", "mil", "owl", "radar", "d117e", "d117x"] if os.path.exists(f"{W}/pred_{n}.pkl")]
F = {n: pd.read_pickle(f"{W}/pred_{n}.pkl").f.values for n in names}


def design(sel):
    X = np.column_stack([ls5] + [F[n] for n in sel])
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
    Z = (X - mu) / sd
    return np.where(np.isnan(Z), 0.0, Z)


def fit_pred(Z, a, b):
    m = LogisticRegression(C=1.0, max_iter=2000).fit(Z[a], y[a])
    return m.decision_function(Z[b]), m.coef_.ravel()


def crossfit(sel):
    Z = design(sel); out = np.full(N, np.nan); coefs = {}
    for k in list(range(5)) + [-1]:
        a = tr & lab & ((fold != k) if k >= 0 else True); b = (tr & (fold == k)) if k >= 0 else dv
        out[b], c = fit_pred(Z, a, b); coefs[k] = c
    return out, coefs


def inner_auc(sel, outer):
    """AUROC of cross-fitted stack within the training folds of outer fold `outer` (−1 = all train folds)."""
    Z = design(sel); ks = [k for k in range(5) if k != outer]
    p = np.full(N, np.nan)
    for k in ks:
        a = tr & lab & (fold != k) & (fold != outer); b = tr & (fold == k)
        p[b], _ = fit_pred(Z, a, b)
    r = tr & lab & (fold != outer)
    return wauc(y[r], p[r])


def greedy(outer):
    sel = []; best = inner_auc(sel, outer); path = [("s5", round(best, 4))]
    while len(sel) < 4:
        cand = [(inner_auc(sel + [n], outer), n) for n in names if n not in sel]
        a, n = max(cand)
        if a - best < 0.001:
            break
        sel.append(n); best = a; path.append((n, round(a, 4)))
    return sel, path


out = {}
allp, allc = crossfit(names)
out["ALL"] = allp
nest = np.full(N, np.nan); log = {}
for k in list(range(5)) + [-1]:
    sel, path = greedy(k)
    Z = design(sel)
    a = tr & lab & ((fold != k) if k >= 0 else True); b = (tr & (fold == k)) if k >= 0 else dv
    nest[b], c = fit_pred(Z, a, b)
    log[str(k)] = {"selected": sel, "path": path, "coef": dict(zip(["s5"] + sel, np.round(c, 3).tolist()))}
    print(k, sel, path, flush=True)
out["NEST"] = nest
pd.DataFrame(out, index=M.index).to_pickle(W + "/pred_combo.pkl")
json.dump({"sets": names, "ALL_coef_devfit": dict(zip(["s5"] + names, np.round(allc[-1], 3).tolist())), "nested": log},
          open(W + "/combo_log.json", "w"), indent=1, ensure_ascii=False)
print("DONE")
