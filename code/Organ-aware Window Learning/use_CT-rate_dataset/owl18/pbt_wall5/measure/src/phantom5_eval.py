"""pbt_wall5 phantom summary: tables/phantom5_runs.csv -> phantom5_bias_by_angle.csv, phantom5_bias_by_WT.csv,
phantom5_bias_by_factor.csv, figs/phantom5_bias.png.  Reference: thin native-grid phantom (pbt_wall/measure/tables/phantom_runs.csv,
orient z / obl / inplane = 0 / 45 / 90 deg) is summarised the same way as arm 'thin_native'.
Bias = measured - true (mm); slope/intercept = OLS of measured on true WT; valid = share of configs with >= 1 valid section;
for 5mm, the 3 slab phases are pooled (phase SD reported separately)."""
import os
import numpy as np, pandas as pd
ME = "/media/daikso/Tony/CT-rate/owl18/pbt_wall5/measure"
T = ME + "/tables/"
P = pd.read_csv(T + "phantom5_runs.csv")
P0 = pd.read_csv("/media/daikso/Tony/CT-rate/owl18/pbt_wall/measure/tables/phantom_runs.csv")
P0 = P0[P0.err.isna()] if "err" in P0 else P0
P0 = P0.assign(arm="thin_native", ang=P0.orient.map({"z": 0, "obl": 45, "inplane": 90}), phase_mm=0.0)
cols = ["Ri", "WT", "sp_xy", "sp_z", "sig", "sharp", "ang", "arm", "phase_mm", "n", "fval", "m_WT", "m_WTint", "m_Di", "m_Do",
        "m_WAp", "m_Pi", "m_Da_fwhm", "m_Da_mask", "m_Pp", "true_Di", "true_WAp", "true_Pi", "true_Da"]
A = pd.concat([P0.reindex(columns=cols), P.reindex(columns=cols)], ignore_index=True)
A["ok"] = A.n.fillna(0) > 0
A["b_fwhm"] = A.m_WT - A.WT; A["b_int"] = A.m_WTint - A.WT; A["b_Di"] = A.m_Di - A.true_Di
A["b_WAp"] = A.m_WAp - A.true_WAp; A["b_Pi"] = A.m_Pi - A.true_Pi; A["b_Da"] = A.m_Da_fwhm - A.true_Da


def summ(d):
    o = dict(n_cfg=len(d), valid=d.ok.mean())
    e = d[d.ok]
    o["fval"] = e.fval.mean()
    for k in ["b_fwhm", "b_int", "b_Di", "b_WAp", "b_Pi", "b_Da"]:
        o[k] = e[k].median()
    o["mae_int"] = e.b_int.abs().median()
    o["iqr_int"] = e.b_int.quantile(.75) - e.b_int.quantile(.25)
    for m, nm in [("m_WT", "fwhm"), ("m_WTint", "int")]:
        z = e[["WT", m]].dropna()
        if len(z) > 5 and z.WT.nunique() > 2:
            b, a = np.polyfit(z.WT, z[m], 1)
            o[f"slope_{nm}"], o[f"icpt_{nm}"] = b, a
            o[f"r_{nm}"] = np.corrcoef(z.WT, z[m])[0, 1]
    o["med_Pp"] = e.m_Pp.median()
    return pd.Series(o)


ORDER = {"thin_native": 0, "thinvs": 1, "5mm": 2}
by_ang = A.groupby(["arm", "ang"]).apply(summ).reset_index().sort_values(["ang", "arm"], key=lambda s: s.map(ORDER) if s.name == "arm" else s)
by_ang.to_csv(T + "phantom5_bias_by_angle.csv", index=False)
by_wt = A.groupby(["arm", "ang", "WT"]).apply(lambda d: pd.Series(dict(valid=d.ok.mean(), WT_fwhm=d[d.ok].m_WT.median(),
                                                                    WT_int=d[d.ok].m_WTint.median(), b_int=d[d.ok].b_int.median(),
                                                                    b_fwhm=d[d.ok].b_fwhm.median()))).reset_index()
by_wt.to_csv(T + "phantom5_bias_by_WT.csv", index=False)
rows = []
for fac in ["sp_xy", "sp_z", "sig", "sharp", "Ri", "WT"]:
    for (arm, lv), d in A[A.arm != "thin_native"].groupby(["arm", fac]):
        rows.append(dict(factor=fac, level=lv, arm=arm, **summ(d).to_dict()))
pd.DataFrame(rows).to_csv(T + "phantom5_bias_by_factor.csv", index=False)
ph = P[(P.arm == "5mm") & (P.n.fillna(0) > 0)].groupby(["Ri", "WT", "sp_xy", "sp_z", "sig", "sharp", "ang"]).agg(
    sd_int=("m_WTint", "std"), sd_fwhm=("m_WT", "std"), nph=("m_WT", "count")).reset_index()
phs = ph.groupby("ang")[["sd_int", "sd_fwhm"]].median().reset_index()
phs.to_csv(T + "phantom5_phase_sd.csv", index=False)
pd.set_option("display.width", 250)
print(by_ang.round(3).to_string(index=False)); print(phs.round(3).to_string(index=False))
print(by_wt[by_wt.ang.isin([0, 45, 90])].pivot_table(index=["ang", "WT"], columns="arm", values=["WT_int", "valid"]).round(2).to_string())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "WenQuanYi Zen Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
angs = [0, 30, 45, 60, 90]
fig, axs = plt.subplots(2, len(angs), figsize=(16, 6.5), sharex=True, sharey=True)
COL = {"thinvs": "#2a78d6", "5mm": "#eb6834"}
LAB = {"thinvs": "薄切（VS 網格）", "5mm": "5 mm 模擬"}
for r, (m, mn) in enumerate([("m_WTint", "積分法"), ("m_WT", "FWHM")]):
    for c, ang in enumerate(angs):
        ax = axs[r, c]
        for arm in ["thinvs", "5mm"]:
            d = A[(A.arm == arm) & (A.ang == ang) & A.ok]
            g = d.groupby("WT")[m].agg(["median", lambda s: s.quantile(.1), lambda s: s.quantile(.9)])
            g.columns = ["med", "lo", "hi"]
            ax.plot(g.index, g.med, color=COL[arm], lw=2, marker="o", ms=5, label=LAB[arm])
            ax.fill_between(g.index, g.lo, g.hi, color=COL[arm], alpha=.15, lw=0)
            v = A[(A.arm == arm) & (A.ang == ang)].ok.mean()
            if arm == "5mm":
                ax.text(.97, .04, f"5 mm 可量測 {v:.0%}", transform=ax.transAxes, ha="right", fontsize=8.5, color="#555555")
        ax.plot([0, 2.2], [0, 2.2], color="#888888", lw=1, ls="--")
        ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e5e5e5", lw=.6)
        if r == 0:
            ax.set_title(f"氣道與頭腳軸夾角 {ang}°", loc="left", fontsize=10.5)
        if c == 0:
            ax.set_ylabel(f"{mn} 量測壁厚 (mm)")
        if r == 1:
            ax.set_xlabel("真實壁厚 (mm)")
axs[0, 0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.suptitle("假體：5 mm boxcar 對壁厚量測的影響（中位數，帶＝p10–p90；0°＝頭腳向氣道，90°＝橫切面內氣道）", x=0.01, ha="left", fontsize=11)
fig.tight_layout(); fig.savefig(ME + "/figs/phantom5_bias.png", dpi=130); plt.close(fig)
print("done")
