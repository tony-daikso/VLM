"""S2 input matrices (derived arrays only).
Merlin (train/val only; asserted against labels_trval.csv):
  data/merlin/l_matrix.npz (Exp L build, copied) -> v15/v15_matrix.npz (Exp J add layout: b17 mean + v15, == vert15 build),
  bones/bone_matrix.npz (17 bone units, mean pool only: E[N,17,3,1,448]), bones/rib_matrix.npz (18 single-rib 3 mm, mean)
  (the l_matrix b17 / r3 blocks ARE bone_matrix / rib_matrix E[..., 0] -- rib15_probe.build)
CG main (6,970 ids, split 'cg'): same layouts from cg_main_bones.npz / cg_main_ribs3.npz / v15_main / r15_main
  (rib15_probe.build logic; ribs3 aligned by id, missing -> absent)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import s2common as C

D = C.DATA
LV = ["T8", "T9", "T10", "T11", "T12", "L1", "L2", "L3", "L4", "L5"]
RIBU = ["rib_left_1_4"] + [f"rib_left_{i}" for i in range(5, 13)] + ["rib_right_1_4"] + [f"rib_right_{i}" for i in range(5, 13)]


def derived(lz, base):
    ids, S = lz["ids"].astype(str), lz["split"].astype(str)
    b17, Pb, Pv = lz["b17"], lz["Pb"], lz["Pv"]
    (base / "v15").mkdir(parents=True, exist_ok=True); (base / "bones").mkdir(parents=True, exist_ok=True)
    N = len(ids)
    E = np.zeros((N, 27, 3, 1, 448), np.float16); E[:, :17, :, 0] = b17; E[:, 17:, :, 0] = lz["v15"]
    P = np.zeros((N, 27), bool); P[:, :17] = Pb; P[:, 17:] = Pv
    units = list(lz["b17_units"]) + [f"v15_{l}" for l in LV]
    np.savez(base / "v15/v15_matrix.npz", E=E, P=P, ids=ids, split=S, units=np.array(units), has15=P[:, 17:].any(1))
    del E
    np.savez(base / "bones/bone_matrix.npz", E=b17[:, :, :, None], P=Pb, ids=ids, split=S, units=lz["b17_units"])
    np.savez(base / "bones/rib_matrix.npz", E=lz["r3"][:, :, :, None], P=lz["Pr3"], ids=ids, units=np.array(RIBU))
    print(base, "N", N, "v15 present any", int(Pv.any(1).sum()), flush=True)


def merlin():
    z = np.load(D / "merlin/l_matrix.npz", allow_pickle=True)
    lz = {k: z[k] for k in ("ids", "split", "b17", "Pb", "b17_units", "r3", "Pr3", "v15", "Pv")}
    assert set(lz["split"].astype(str)) <= {"train", "val"}
    C.assert_trval(lz["ids"], lz["split"])
    derived(lz, D / "merlin")


def emb_files(d):
    return {p.stem: p for p in Path(d).glob("*.npz") if ".tmp" not in p.name}


def cg():
    zb = np.load(D / "cg/cg_main_bones.npz"); zr = np.load(D / "cg/cg_main_ribs3.npz")
    ids = zb["ids"].astype(str); N = len(ids)
    assert not any(i.startswith("D_") or i.startswith("AC") for i in ids)
    assert [str(u) for u in zr["units"]] == RIBU
    zm = np.load(D / "merlin/l_matrix.npz", allow_pickle=True)
    assert list(zb["units"]) == list(zm["b17_units"])
    b17 = np.ascontiguousarray(zb["E"][:, :, :, 0]); Pb = zb["P"].astype(bool)
    rid = {str(i): j for j, i in enumerate(zr["ids"])}
    r3 = np.zeros((N, 18, 3, 448), np.float16); Pr3 = np.zeros((N, 18), bool); miss = 0
    Er, Prr = zr["E"], zr["P"]
    for n, i in enumerate(ids):
        j = rid.get(i)
        if j is None: miss += 1; continue
        r3[n] = Er[j, :, :, 0]; Pr3[n] = Prr[j]
    v15 = np.zeros((N, 10, 3, 448), np.float16); Pv = np.zeros((N, 10), bool); fv = emb_files(D / "cg/v15_main"); nv15 = 0
    for i, cid in enumerate(ids):
        p = fv.get(cid)
        if p is not None:
            e = np.load(p)
            assert list(e["levels"]) == LV and list(e["windows"]) == ["baseline", "soft_tissue", "bone"]
            v15[i] = e["emb"]; Pv[i] = e["present"]; nv15 += 1
    r15 = np.zeros((N, 18, 3, 448), np.float16); r15x = np.zeros_like(r15); nv = np.zeros((N, 18), np.int64); has = np.zeros(N, bool)
    fr = emb_files(D / "cg/r15_main")
    for i, cid in enumerate(ids):
        p = fr.get(cid)
        if p is None: continue
        e = np.load(p)
        assert list(e["units"]) == RIBU and list(e["windows"]) == ["baseline", "soft_tissue", "bone"]
        r15[i], r15x[i], nv[i] = e["emb"], e["emb_max"], e["nvox"]; has[i] = True
    S = np.array(["cg"] * N)
    np.savez(D / "cg/l_matrix.npz", ids=ids, split=S, b17=b17, Pb=Pb, b17_units=zm["b17_units"], r3=r3, Pr3=Pr3, v15=v15, Pv=Pv,
             r15=r15, r15x=r15x, nvox15=nv, has15=has)
    print(f"CG N={N} ribs3 missing {miss} v15 files {nv15} (any present {int(Pv.any(1).sum())}) r15 files {int(has.sum())}", flush=True)
    derived(dict(ids=ids, split=S, b17=b17, Pb=Pb, b17_units=zm["b17_units"], r3=r3, Pr3=Pr3, v15=v15, Pv=Pv), D / "cg")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "merlin"): merlin()
    if what in ("all", "cg"): cg()
