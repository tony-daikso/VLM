"""Calibration + method-1 thresholds for the 膽結石 production score (gs15_ft full-train L2_h15cnn), same rules as the shared
ones so the live driver can switch from Exp N N_U:
  Platt  = report_gen/oof/calibrate.py   : LogisticRegression(C=1e6) on the single raw score, TRAIN OOF only (l2_oof_train.csv)
  thresh = report_gen/method1/m1_thresholds.py pick(): t_neg = train-OOF sensitivity >= .95, t_pos = specificity >= .95,
           t_f1 = F1-optimal cut, on the calibrated train-OOF prob (label = y_gs = definition A, unclear excluded).
Val is only reported (Brier, mean p). Test never read.
usage: gs15_calib.py WORK MODELS_GALLSTONES"""
import sys, json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
W, MO = sys.argv[1:3]
T = pd.read_csv(f"{W}/l2_oof_train.csv"); V = pd.read_csv(f"{W}/l2_val_scores.csv")
lr = LogisticRegression(C=1e6, max_iter=1000).fit(T[["L2_full"]].values, T.y.values.astype(int))
a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
pt = lr.predict_proba(T[["L2_full"]].values)[:, 1]; pv = lr.predict_proba(V[["L2_full"]].values)[:, 1]
cal = dict(a=a, b=b, score_kind="gs15_ft full-train L2_h15cnn LR decision_function (l2/l2_final.joblib)", prev_train=float(T.y.mean()),
           brier_train=float(np.mean((pt - T.y) ** 2)), mean_p_train=float(pt.mean()),
           brier_val=float(np.mean((pv - V.y) ** 2)), mean_p_val=float(pv.mean()), prev_val=float(V.y.mean()),
           fit="report_gen/oof/calibrate.py rule: LogisticRegression(C=1e6) on train OOF (code/gallstones_full/gs15_calib.py)")


def pick(s, y, SENS=.95, SPEC=.95):                    # verbatim m1_thresholds.pick
    pos = np.sort(s[y == 1]); neg = np.sort(s[y == 0])[::-1]
    t_neg = float(pos[int(np.floor((1 - SENS) * len(pos)))])
    t_pos = float(neg[int(np.floor((1 - SPEC) * len(neg)))])
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    f1 = 2 * tp / (tp + fp + ys.sum()); k = int(np.argmax(f1))
    return t_neg, t_pos, float(s[o][k]), float(f1[k])


y = T.y.values.astype(int); t_neg, t_pos, t_f1, f1 = pick(pt, y)
th = dict(t_neg=t_neg, t_pos=t_pos, t_f1=t_f1, train_f1_at_tf1=f1, train_n_pos=int(y.sum()), train_n_neg_defA=int((y == 0).sum()),
          rule="report_gen/method1/m1_thresholds.py pick() on gs15_ft calibrated train-OOF prob (code/gallstones_full/gs15_calib.py)")
yv = V.y.values.astype(int)
th["val_sens_at_t_neg"] = float((pv[yv == 1] >= t_neg).mean()); th["val_spec_at_t_pos"] = float((pv[yv == 0] <= t_pos).mean())
json.dump(cal, open(f"{MO}/calib.json", "w"), indent=1); json.dump(th, open(f"{MO}/thresholds.json", "w"), indent=1)
print(json.dumps(dict(calib=cal, thresholds=th), indent=1))
