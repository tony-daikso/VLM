import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fm.data import qc, schema  # noqa: E402
from test_nifti_utils import save  # noqa: E402


def rec(case, patient="p1", split="train", flags=(), kind="nifti", path="/x/a.nii.gz", ds="d"):
    return schema.normalize_record(dict(
        dataset=ds, case_id=case, patient_id=patient, img_path=path, img_kind=kind, label_sources=[],
        report_ref=None, region="chest", split=split, license_flags=list(flags), notes=""))


def test_validate_record():
    assert schema.validate_record(rec("a")) == []
    r = rec("a")
    r["split"] = "foo"
    r["img_path"] = "rel/path"
    e = schema.validate_record(r)
    assert any("bad_split" in x for x in e) and "img_path_not_absolute" in e


def test_annotate_nifti(tmp_path):
    p = save(tmp_path, "LAS", (0.8, 0.8, 22.0), inter=-1024)
    r = qc.annotate_record(rec("a", path=p))
    assert r["hdr_ok"] and r["orient_flag"] == "z_invalid" and r["z_axis"] == 2
    assert "inter=-1024" in r["qc_notes"]
    r = qc.annotate_record(rec("b", path=str(tmp_path / "missing.nii.gz")))
    assert r["orient_flag"] == "unreadable" and not r["hdr_ok"]
    p = save(tmp_path, "LSP", (0.7, 0.7, 5.0), name="s.nii.gz")
    assert qc.annotate_record(rec("c", path=p))["orient_flag"] == "affine_suspect"


def test_annotate_npz(tmp_path):
    p = str(tmp_path / "a.npz")
    np.savez(p, image=np.zeros((4, 5, 6), np.int16), spacing=np.array([1.0, 1.0, 5.0]))
    r = qc.annotate_record(rec("n", kind="npz", path=p))
    assert r["hdr_ok"] and r["orient_flag"] == "ok" and r["z_spacing"] == 5.0


def test_leakage_clean():
    df = schema.records_to_df([rec("a", "p1", "train"), rec("b", "p2", "val"), rec("c", "p3", "test_locked")])
    assert qc.check_leakage(df)["ok"]


def test_leakage_patient_conflict_and_dup():
    df = schema.records_to_df([rec("a", "p1", "train"), rec("b", "p1", "test_locked"),
                               rec("c", "p9", "unassigned"), rec("c", "p9", "train")])
    r = qc.check_leakage(df)
    assert not r["ok"]
    assert r["n_patient_split_conflicts"] == 1 and r["patient_split_conflicts"][0]["patient_id"] == "p1"
    assert r["n_duplicate_uid"] == 1


def test_leakage_license_and_cross_dataset():
    rows = [rec("a", "p1", "train", ["no_val_for_train"]), rec("b", "q", "test_locked", ds="d1"), rec("b", "q", "train", ds="d2")]
    df = schema.records_to_df(rows)
    df["trainable"] = [False, True, False]
    r = qc.check_leakage(df)
    assert r["n_license_split_conflicts"] == 2
    assert r["n_patient_split_conflicts"] == 0  # 不同資料集的相同 patient_id 不視為同人
    assert r["cross_dataset_patient_overlap"]["n"] == 1


def test_table_roundtrip(tmp_path):
    r = rec("a")
    r["label_sources"] = [{"name": "x", "kind": "seg", "provenance": "human", "path": "/p", "classes": None, "notes": ""}]
    df = schema.records_to_df([qc.annotate_record(r)])
    p = schema.write_table(df, str(tmp_path / "t"))
    back = schema.read_table(p)
    assert back.loc[0, "label_sources"][0]["kind"] == "seg"
