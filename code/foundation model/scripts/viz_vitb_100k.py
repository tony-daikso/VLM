#!/usr/bin/env python
"""vitb_100k 預訓練成果圖：固定驗證集（val_volumes=424，與訓練時同一份）挑樣本，多 ckpt 重建對照、loss 曲線。
沿用 viz_mae.py 的模型載入與 mask/重建流程（--paste 風格：可見 patch 貼回原值）。需 1 張 GPU。
用法：python scripts/viz_vitb_100k.py --out _runs/viz_vitb_100k
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
try:
    import torch
except ImportError:  # --replot 只需 numpy/matplotlib
    torch = None

RUNS = ROOT / "_runs"
CHEST = {"ctrate", "inspect", "luna16", "bimcv_r", "radgenome"}
BONE = {"ctspine1k", "verse", "ribfrac", "totalsegmentator_v2", "seg_cq500", "han_seg", "lumos"}
# 樣本挑選：固定資料集清單（涵蓋胸／腹／骨／頭頸），各取一個，固定種子；不看影像品質
PICK_DS = ["ctrate", "inspect", "luna16", "merlin", "flare_task4", "abdomenatlas", "pants", "cancerverse",
           "ctspine1k", "verse", "ribfrac", "totalsegmentator_v2", "seg_cq500", "han_seg"]


def to_hu(x, hw):
    return (x + 1.0) / 2.0 * (hw[1] - hw[0]) + hw[0]


def load_model(T, ckpt, cfg0, dev):
    st = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = json.loads(json.dumps(cfg0))
    cc = (st.get("extra") or {}).get("cfg")
    if cc:
        cfg["model"] = cc["model"]
    m = T.build_model(cfg)
    m.load_state_dict(st["model"])
    return m.to(dev).eval(), int(st["step"]), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RUNS / "viz_vitb_100k"))
    ap.add_argument("--latest", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--replot", action="store_true", help="用已存的 recon_data.npz 重畫（CPU）")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.replot:
        z = np.load(out / "recon_data.npz"); mt = json.load(open(out / "meta.json"))
        res = {k: {"step": v["step"], "rec": z["rec_" + k], "mask": z["mask"], "ckpt": v["ckpt"]} for k, v in mt["ckpts"].items()}
        plot_all(out, z["x"], res, mt["samples"], {"data": {"hu_window": mt["hu_window"]}})
        return
    import train_mae as T
    dev = torch.device("cuda")
    cfg = T.load_config(str(RUNS / "vitb_100k/config.yaml"), [])
    from fm.data.ssl_dataset import CTCropDataset
    _, val_df, maps, info = T.load_pools(cfg)
    d = cfg["data"]
    ds = CTCropDataset(val_df, d["cache_root"], crop=tuple(d["crop"]), hu_window=tuple(d["hu_window"]), flip=False,
                       min_foreground_frac=d["min_foreground_frac"], rank=0, world_size=1, done_paths=maps)
    # --- 重現 build_val_set 的選取（同種子、同順序），保留資料集名稱 ---
    rs = np.random.default_rng(int(d["val_seed"]))
    per_ds = max(1, math.ceil(int(d["val_volumes"]) / max(1, len(ds.datasets))))
    chosen = []
    for items in ds.items:
        idx = rs.permutation(len(items))[:per_ds]
        chosen += [items[i] for i in sorted(idx)]
    chosen = sorted(chosen, key=lambda it: it[0])
    if len(chosen) > int(d["val_volumes"]):
        chosen = [chosen[i] for i in sorted(rs.permutation(len(chosen))[:int(d["val_volumes"])])]
    print("val volumes", len(chosen))
    rp = np.random.default_rng(a.seed)
    sel = []
    for dn in PICK_DS:
        cand = [i for i, c in enumerate(chosen) if c[2] == dn]
        if cand:
            sel.append(cand[int(rp.integers(len(cand)))])
    xs, meta = [], []
    for i in sel:
        uid, path, dn = chosen[i]
        vol = ds.factory(path)
        rng = np.random.default_rng(np.random.SeedSequence([int(d["val_seed"]), i]))
        arr = ds._sample_crop(vol, rng)
        x = ds._normalize(arr, (getattr(vol, "meta", None) or {}).get("intensity_kind") == "windowed_uint8")
        xs.append(torch.from_numpy(np.ascontiguousarray(x))[None].float())
        meta.append({"idx": i, "uid": uid, "dataset": dn})
    x = torch.stack(xs).to(dev)
    print("samples", [(m["dataset"], m["uid"]) for m in meta])

    ck = {"pilot 20k": RUNS / "pilot_vitb_20k/ckpt_ms00020000.pt",
          "100k-run 20k": RUNS / "vitb_100k/ckpt_ms00020000.pt",
          "100k-run 40k": RUNS / "vitb_100k/ckpt_ms00040000.pt",
          "100k-run 60k": RUNS / "vitb_100k/ckpt_ms00060000.pt"}
    if a.latest:
        ck["latest"] = Path(a.latest)
    res = {}
    for name, p in ck.items():
        model, step, mcfg = load_model(T, p, cfg, dev)
        patch = tuple(mcfg["model"]["patch_size"])
        grid = tuple(s // q for s, q in zip(x.shape[2:], patch))
        rec, msk = [], None
        with torch.no_grad():
            for b in range(x.shape[0]):
                g = torch.Generator(device=dev).manual_seed(a.seed)  # 每 ckpt、每樣本同種子 => 同一遮罩
                loss, pred, mask = model(x[b:b + 1], generator=g)
                r = model.reconstruct(pred.float(), grid)
                m = mask.reshape(1, 1, *grid)
                for ax, q in enumerate(patch):
                    m = m.repeat_interleave(q, dim=2 + ax)
                rec.append(r[0, 0].cpu().numpy()); msk = m if msk is None else torch.cat([msk, m])
        res[name] = {"step": step, "rec": np.stack(rec), "mask": msk[:, 0].cpu().numpy() > 0, "ckpt": str(p)}
        print(name, step, "mask ratio", res[name]["mask"].mean())
        del model; torch.cuda.empty_cache()
    xn = x[:, 0].cpu().numpy()
    np.savez_compressed(out / "recon_data.npz", x=xn, **{f"rec_{k}": v["rec"] for k, v in res.items()},
                        mask=res["pilot 20k"]["mask"])
    json.dump({"samples": meta, "ckpts": {k: {"step": v["step"], "ckpt": v["ckpt"]} for k, v in res.items()},
               "patch": list(patch), "mask_ratio_cfg": mcfg["model"]["mask_ratio"], "crop": list(d["crop"]),
               "hu_window": list(d["hu_window"]), "val_volumes": len(chosen)}, open(out / "meta.json", "w"),
              ensure_ascii=False, indent=1)
    plot_all(out, xn, res, meta, cfg)


WINS = {"lung": (-1000, 400), "soft": (-160, 240), "bone": (-400, 600)}


def win_for(dn):
    return "lung" if dn in CHEST else ("bone" if dn in BONE else "soft")


PLANE_AXIS = (2, 1, 0)  # 體積陣列軸序 (X,Y,Z)（RAS）：axial 取 Z=axis2、coronal 取 Y=axis1、sagittal 取 X=axis0（已用 14 個樣本中央切面目視驗證）


def view(v, k):  # k 0 axial / 1 coronal / 2 sagittal
    ax = PLANE_AXIS[k]
    return np.take(v, v.shape[ax] // 2, axis=ax)


def plot_all(out, xn, res, meta, cfg):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hw = cfg["data"]["hu_window"]
    names = ["axial", "coronal", "sagittal"]
    n = len(meta)
    ref = res["pilot 20k"]
    latest = res.get("latest", list(res.values())[-1])
    lname = "latest" if "latest" in res else list(res)[-1]

    def disp(v, k, w, mask=None):
        s = view(to_hu(v, hw), k)
        lo, hi = WINS[w]
        s = np.clip((s - lo) / (hi - lo), 0, 1)
        return s.T[::-1] if k else s  # 後面依預覽修正

    def tf(s):
        return ORIENT(s)

    def D(v, k, w):
        s = view(to_hu(v, hw), k); lo, hi = WINS[w]
        return ORIENT(np.clip((s - lo) / (hi - lo), 0, 1), k)

    def M(m, k):
        return ORIENT(view(m.astype(float), k), k) > 0.5

    # ---- 圖 1：重建對照（latest），每 4 樣本一張 ----
    mse_all = []
    for part in range(math.ceil(n / 4)):
        ids = list(range(part * 4, min(n, part * 4 + 4)))
        fig, axs = plt.subplots(len(ids) * 3, 4, figsize=(9.2, 2.3 * 3 * len(ids) + 0.9), squeeze=False)
        for j, i in enumerate(ids):
            w = win_for(meta[i]["dataset"])
            rec = latest["rec"][i]; mk = latest["mask"][i]; x0 = xn[i]
            pasted = np.where(mk, rec, x0)
            mr = mk.mean()
            mse = float(((rec - x0) ** 2)[mk].mean())
            for k in range(3):
                r = j * 3 + k
                org = D(x0, k, w); mm = M(mk, k)
                masked = np.stack([org] * 3, -1); masked[mm] = 0.35
                recd = D(pasted, k, w)
                err = ORIENT(view(np.abs(rec - x0) * mk, k), k) * (hw[1] - hw[0]) / 2  # HU
                for c, (im, t) in enumerate([(org, "original"), (masked, "masked input"), (recd, "reconstruction"), (err, "abs error (HU, masked only)")]):
                    ax = axs[r, c]
                    if c == 3:
                        ax.imshow(im, cmap="magma", vmin=0, vmax=300)
                    else:
                        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
                    ax.set_xticks([]); ax.set_yticks([])
                    if k == 0 and j == 0 and False:
                        ax.set_title(t, fontsize=8)
                axs[r, 0].set_ylabel(names[k], fontsize=7)
            axs[j * 3, 0].set_title(f"#{i+1} {meta[i]['dataset']}  window {WINS[w]} HU  mask {mr:.0%}  masked-patch MSE {mse:.4f}",
                                    fontsize=8, loc="left", color="darkred")
        fig.suptitle(f"MAE reconstruction, vitb_100k step {latest['step']} (val crops 128^3, patch 16^3, visible patches pasted back)\n"
                     "columns: original | masked input (grey = masked) | reconstruction | abs error in HU (masked patches only, colour 0-300 HU)", fontsize=8)
        fig.subplots_adjust(left=0.04, right=0.99, top=1 - 1.25 / (2.3 * 3 * len(ids) + 0.9), bottom=0.005, wspace=0.03, hspace=0.32); fig.savefig(out / f"fig1_recon_part{part+1}.png", dpi=100); plt.close(fig)

    # ---- 圖 2：訓練進展（軸向+冠狀；每樣本 2 列） ----
    keys = list(res.keys())
    cols = 1 + len(keys)
    for part in range(math.ceil(n / 4)):
        ids = list(range(part * 4, min(n, part * 4 + 4)))
        fig, axs = plt.subplots(len(ids) * 2, cols, figsize=(1.9 * cols, 1.9 * 2 * len(ids) + 0.6), squeeze=False)
        for j, i in enumerate(ids):
            w = win_for(meta[i]["dataset"])
            for q, k in enumerate((0, 1)):
                r = j * 2 + q
                axs[r, 0].imshow(D(xn[i], k, w), cmap="gray", vmin=0, vmax=1)
                if r == 0: axs[r, 0].set_title("original", fontsize=7)
                for c, kn in enumerate(keys):
                    pasted = np.where(res[kn]["mask"][i], res[kn]["rec"][i], xn[i])
                    axs[r, c + 1].imshow(D(pasted, k, w), cmap="gray", vmin=0, vmax=1)
                    mse = float(((res[kn]["rec"][i] - xn[i]) ** 2)[res[kn]["mask"][i]].mean())
                    if r == 0 and j == 0: axs[r, c + 1].set_title(f"{kn}\n(step {res[kn]['step']})", fontsize=7)
                    if q == 0:
                        axs[r, c + 1].text(2, 8, f"{mse:.4f}", color="yellow", fontsize=6)
                axs[r, 0].set_ylabel(f"#{i+1} {meta[i]['dataset']}\n{names[k]}" if q == 0 else names[k], fontsize=6)
        for ax in axs.ravel(): ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("Reconstruction vs training step (same crops, same mask; yellow = masked-patch MSE in normalised units)", fontsize=8)
        fig.tight_layout(); fig.savefig(out / f"fig2_progress_part{part+1}.png", dpi=100); plt.close(fig)

    # ---- 每 ckpt 各樣本 MSE 表 ----
    tab = {kn: [float(((res[kn]["rec"][i] - xn[i]) ** 2)[res[kn]["mask"][i]].mean()) for i in range(n)] for kn in keys}
    json.dump(tab, open(out / "mse_table.json", "w"), indent=1)


def ORIENT(s, k=0):
    """s 為兩軸切面（依陣列軸序）。axial: [x,y] -> 列=y（前在上）；coronal: [x,z] -> 列=z（頭在上）；
    sagittal: [y,z] -> 列=z（頭在上）、欄=y 反轉（前在左）。"""
    t = s.T[::-1]
    return t[:, ::-1] if k == 2 else t


if __name__ == "__main__":
    main()
