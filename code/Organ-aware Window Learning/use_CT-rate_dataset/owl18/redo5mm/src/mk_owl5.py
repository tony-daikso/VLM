"""one-off: build redo5mm/src/owl5_run.py from owl18/src/run_full.py (only _prep replaced) + host configs."""
O = "/media/daikso/Tony/CT-rate/owl18"
s = open(O + "/src/run_full.py").read()
a = s.index("def _prep(cid):"); b = s.index("def main():")
new_prep = '''def _prep(cid):
    """CPU stage for one case (5 mm redo): native5 cache (simulated 5 mm slabs, canonical RAS, 1 mm in-plane) + TS mask on the
    same grid -> nibabel images -> the unmodified patches.process (canonical, change_spacing to the encoder plan spacing, mask regrid)."""
    import blosc2
    import nibabel as nib
    from patches import process
    cfg, tm = _G["cfg"], {}
    try:
        if (cfg["out"] / "STOP_FULL").exists():
            return cid, "STOP", tm
        if (cfg["out"] / "patches" / f"{cid}.json").exists() and (cfg["out"] / "prep" / f"{cid}.npz").exists():
            return cid, None, {"reused_prep": 1}
        t = time.time()
        meta = json.loads((N5 / "meta" / f"{cid}.json").read_text())
        assert meta["spacing_zyx"][0] == 5.0, "not a 5 mm native5 case"
        I = blosc2.unpack_array2((N5 / "img" / f"{cid}.b2").read_bytes())
        Mk = blosc2.unpack_array2((N5 / "msk" / f"{cid}.b2").read_bytes())
        aff = np.array(meta["affine_xyz_ras"], dtype=float)
        img = nib.Nifti1Image(np.ascontiguousarray(I.transpose(2, 1, 0)).astype(np.int16), aff)
        msk = nib.Nifti1Image(np.ascontiguousarray(Mk.transpose(2, 1, 0)).astype(np.uint8), aff)
        tm["ct_mb"] = I.nbytes / 2**20
        process(cfg, cid, _G["plans"], _G["lookup"], img=img, msk=msk)
        tm["cpu_s"] = time.time() - t
        return cid, None, tm
    except Exception as e:  # noqa: BLE001
        return cid, repr(e)[:500], tm


'''
s = s[:a] + new_prep + s[b:]
s = s.replace('CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")',
              'CT = Path("/media/daikso/CTDATA/CT-RATE/dataset")   # not used in the 5 mm redo\n'
              'N5 = Path(os.environ.get("NATIVE5", "/media/daikso/Tony/CT-rate/owl18/redo5mm/native5"))')
s = ('"""5 mm REDO of the OWL extraction = owl18/src/run_full.py with ONLY _prep changed: input = redo5mm/native5 (simulated 5 mm cache;\n'
     'no CTDATA read).  Run with PYTHONPATH=<owl18>/src (common / patches / extract / encoder unchanged).  Original docstring:\n' + s.lstrip()[3:])
open(O + "/redo5mm/src/owl5_run.py", "w").write(s)
c = open(O + "/config/config_full.yaml").read()
assert "output_dir: /media/daikso/Tony/CT-rate/owl18\n" in c
open(O + "/redo5mm/config/config_owl5_ctrate.yaml", "w").write(c.replace("output_dir: /media/daikso/Tony/CT-rate/owl18\n", "output_dir: /media/daikso/Tony/CT-rate/owl18/redo5mm/owl5\n"))
print("ok")
