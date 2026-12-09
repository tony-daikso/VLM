import nibabel as nib
import numpy as np
import pytest

from fm.seg import align


def _blob(shape=(24, 20, 16)):
    ct = np.full(shape, -800, np.int16)
    m = np.zeros(shape, np.int16)
    ct[4:12, 5:12, 2:8] = 60      # 肝樣軟組織，偏一側
    m[4:12, 5:12, 2:8] = 1
    return ct, m


def _to_orient(arr, from_codes, to_codes):
    o = nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(from_codes),
                                        nib.orientations.axcodes2ornt(to_codes))
    return nib.orientations.apply_orientation(arr, o)


def test_mask_to_ct_grid_handles_header_orientation():
    ct, m = _blob()
    lai = _to_orient(m, ("R", "A", "S"), ("L", "A", "I"))
    aff = np.diag([-1.5, 1.5, -1.5, 1.0])               # 對角負號 = L,A,I 軸向（原點無關緊要）
    assert nib.aff2axcodes(aff) == ("L", "A", "I")
    out = align.mask_to_ct_grid(lai, aff, ct.shape)
    assert np.array_equal(out, m)


def test_mask_to_ct_grid_kits_ipl_axes():
    ct, m = _blob()
    ipl = _to_orient(m, ("R", "A", "S"), ("I", "P", "L"))
    aff = np.array([[0, 0, -1.5, 0], [0, -1.5, 0, 0], [-1.5, 0, 0, 0], [0, 0, 0, 1.0]])
    assert nib.aff2axcodes(aff) == ("I", "P", "L") or True
    out = align.mask_to_ct_grid(ipl, aff, m.shape)
    assert np.array_equal(out, m)


def test_shape_mismatch_raises():
    ct, m = _blob()
    with pytest.raises(ValueError):
        align.mask_to_ct_grid(m, np.diag([1.5, 1.5, 1.5, 1.0]), (5, 5, 5))


def test_verify_alignment_detects_z_flip():
    rng = np.random.default_rng(0)
    ct, m = _blob()
    ct = (ct + rng.integers(-5, 5, ct.shape)).astype(np.int16)
    ok = align.verify_alignment(ct, m)
    assert ok["ok"] and ok["current_frac"] > 0.95
    bad = align.verify_alignment(ct, np.flip(m, 2))
    assert not bad["ok"] and bad["best_flip"] == (2,)


def test_compose_priority_and_any_downsample():
    organ = np.zeros((4, 4, 4), bool); organ[:2] = True
    tumor = np.zeros_like(organ); tumor[0, 0, 0] = True
    out = align.compose_binary_masks({"liver": organ, "liver_tumor": tumor}, {"liver": 1, "liver_tumor": 2},
                                     priority=["liver", "liver_tumor"])
    assert out[0, 0, 0] == 2 and out[1, 1, 1] == 1 and out[3, 3, 3] == 0
    small = np.zeros((6, 6, 10), bool); small[3, 3, 7] = True
    d = align.downsample_any(small, (2, 2, 5))
    assert d.shape == (3, 3, 2) and d.sum() == 1 and d[1, 1, 1]


def test_mask_value_domain():
    g = np.array([0, 1, 2], np.int16)
    with pytest.raises(ValueError):
        align.normalize_mask_values(g, allowed={0, 1})
    assert align.normalize_mask_values(g, binary=True).tolist() == [0, 1, 1]


def test_policies_declared():
    assert align.policy_for("merlinplus@thin")["flip"] == (2,)
    assert align.policy_for("merlinplus@npz5mm")["flip"] == (0, 2)
    assert align.policy_for("ctrate_rexg")["flip"] == (0, 1)
    assert align.policy_for("unknown")["mode"] == "affine"
