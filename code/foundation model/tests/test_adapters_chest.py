"""胸部／公開 CT adapter 的契約測試（在 taipei1 跑；資料不存在則 skip）。

  cd /mnt/shared/p01/Tony/foundation_model && PYTHONPATH=. \
    /mnt/shared/p01/Tony/envs/ctft/bin/python -m unittest tests.test_adapters_chest -v
"""
import importlib
import itertools
import os
import re
import unittest

TONY = "/mnt/shared/p01/Tony"
ADAPTERS = {  # name -> 判斷資料存在的路徑
    "ctrate": f"{TONY}/CT-RATE/vol5_5mm",
    "ctrate_rexg": f"{TONY}/ReXGroundingCT/segmentations",
    "radgenome": f"{TONY}/RadGenome/dataset/radgenome_files",
    "inspect": f"{TONY}/INSPECT/full/CTPA",
    "bimcv_r": f"{TONY}/BIMCV-R/_logs/zip_contents.tsv",
    "luna16": f"{TONY}/public_ct/LUNA16/zenodo_3723295",
    "lndb": f"{TONY}/public_ct/LNDb/zenodo_8348419",
    "luna25": f"{TONY}/public_ct/LUNA25",
    "lumos": f"{TONY}/public_ct/LUMOS/zenodo_18173664",
    "seg_cq500": f"{TONY}/public_ct/Seg-CQ500/zenodo_8063221",
    "han_seg": f"{TONY}/public_ct/HaN-Seg/zenodo_7442914",
}
FIELDS = ("dataset", "case_id", "patient_id", "img_path", "img_kind", "label_sources", "report_ref",
          "region", "split", "license_flags", "notes")
IMG_KINDS = {"nifti", "npz", "zip_nifti", "dicom_dir", "other"}
REGIONS = {"chest", "abdomen", "whole_body", "head_neck", "spine", "other"}
SPLITS = {"train", "val", "test", "test_locked", "unassigned"}
LKINDS = {"seg", "det_box", "cls", "report", "vqa"}
PROV = {"human", "pseudo", "mixed", "unknown"}
FLAGS = {"NC", "ND", "SA", "DUA", "no_public_annotation", "no_val_for_train",
         "non_commercial_research_only", "academic_only", "cc_by"}
PREFIXES = ("zip://", "rar://")


def check_record(tc, rec, name):
    for k in FIELDS:
        tc.assertIn(k, rec, f"{name}: missing {k}")
    tc.assertEqual(rec["dataset"], name)
    tc.assertIsInstance(rec["case_id"], str)
    tc.assertTrue(rec["case_id"])
    tc.assertTrue(rec["patient_id"] is None or isinstance(rec["patient_id"], str))
    p = rec["img_path"]
    tc.assertIsInstance(p, str)
    if p.startswith(PREFIXES):
        tc.assertIn("!", p)
        arch = p.split("://", 1)[1].split("!", 1)[0]
        tc.assertTrue(os.path.isabs(arch))
        tc.assertTrue(os.path.exists(arch), arch)
        tc.assertIn(rec["img_kind"], {"zip_nifti", "other", "dicom_dir"})
    else:
        tc.assertTrue(os.path.isabs(p))
        tc.assertTrue(os.path.exists(p), p)
    tc.assertIn(rec["img_kind"], IMG_KINDS)
    tc.assertIn(rec["region"], REGIONS)
    tc.assertIn(rec["split"], SPLITS)
    tc.assertTrue(rec["report_ref"] is None or isinstance(rec["report_ref"], str))
    tc.assertIsInstance(rec["notes"], str)
    tc.assertIsInstance(rec["license_flags"], list)
    for f in rec["license_flags"]:
        tc.assertIn(f, FLAGS)
    tc.assertIsInstance(rec["label_sources"], list)
    for ls in rec["label_sources"]:
        for k in ("name", "kind", "provenance", "path", "classes", "notes"):
            tc.assertIn(k, ls)
        tc.assertIn(ls["kind"], LKINDS)
        tc.assertIn(ls["provenance"], PROV)
        tc.assertIsInstance(ls["classes"], list)


def make_test(name, probe):
    def t(self):
        if not os.path.exists(probe):
            self.skipTest(f"data not present: {probe}")
        mod = importlib.import_module(f"fm.data.adapters.{name}")
        self.assertEqual(mod.NAME, name)
        recs = list(itertools.islice(mod.iter_records(), 20))
        if name == "luna25" and not recs:
            self.skipTest("LUNA25 not downloaded")
        self.assertGreater(len(recs), 0)
        for r in recs:
            check_record(self, r, name)
        # limit
        self.assertEqual(len(list(mod.iter_records(limit=3))), min(3, len(recs)) if len(recs) < 3 else 3)
        self.assertEqual(list(mod.iter_records(limit=0)), [])
        # case_id 唯一
        ids = [r["case_id"] for r in mod.iter_records(limit=200)]
        self.assertEqual(len(ids), len(set(ids)))
    return t


class TestAdaptersChest(unittest.TestCase):
    pass


for _n, _p in ADAPTERS.items():
    setattr(TestAdaptersChest, f"test_contract_{_n}", make_test(_n, _p))


class TestSplitAndSpecifics(unittest.TestCase):
    def test_hash_split_stable_and_distribution(self):
        from fm.data.adapters._chest_common import hash_split, stable_bucket
        self.assertEqual(stable_bucket("abc"), stable_bucket("abc"))
        self.assertEqual(hash_split("p1", "c1"), hash_split("p1", "c2"))  # 同 patient 同 split
        c = {"train": 0, "val": 0, "unassigned": 0}
        for i in range(20000):
            c[hash_split(f"p{i}", "x")] += 1
        self.assertAlmostEqual(c["train"] / 20000, 0.90, delta=0.01)
        self.assertAlmostEqual(c["val"] / 20000, 0.05, delta=0.01)
        self.assertNotIn("test", c)

    def test_rar4_names_lndb(self):
        p = f"{TONY}/public_ct/LNDb/zenodo_8348419/data0.rar"
        if not os.path.exists(p):
            self.skipTest("no LNDb")
        from fm.data.adapters._chest_common import rar4_names
        names = rar4_names(p)
        self.assertIn("LNDb-0001.mhd", [os.path.basename(n) for n in names])

    def test_ctrate_hidden_never_train(self):
        if not os.path.exists(ADAPTERS["ctrate"]):
            self.skipTest("no ctrate")
        from fm.data.adapters import ctrate
        from fm.data.adapters._chest_common import rexg_hidden_patients
        cases, pats = rexg_hidden_patients(f"{TONY}/ReXGroundingCT")
        if not cases:
            self.skipTest("no rexg json")
        seen = 0
        for r in ctrate.iter_records():
            if r["case_id"] in cases or r["patient_id"] in pats:
                seen += 1
                self.assertEqual(r["split"], "test_locked")
            else:
                self.assertIn(r["split"], ("train", "val"))
        self.assertGreater(seen, 0)

    def test_rexg_no_hidden_test(self):
        if not os.path.exists(ADAPTERS["ctrate_rexg"]):
            self.skipTest("no rexg")
        from fm.data.adapters import ctrate_rexg
        from fm.data.adapters._chest_common import rexg_hidden_patients
        cases, _ = rexg_hidden_patients(f"{TONY}/ReXGroundingCT")
        for r in ctrate_rexg.iter_records():
            self.assertNotIn(r["case_id"], cases)
            self.assertIn(r["split"], ("train", "val"))

    def test_inspect_only_complete_and_labeled(self):
        if not os.path.exists(ADAPTERS["inspect"]):
            self.skipTest("no inspect")
        from fm.data.adapters import inspect as ins
        pat = re.compile(r"/PE[0-9a-f]+\.nii\.gz$")
        sizes = {}
        with open(f"{TONY}/INSPECT/manifest.tsv") as f:
            for line in f:
                a = line.rstrip("\n").split("\t")
                if len(a) >= 2 and a[1].isdigit():
                    sizes[a[0]] = int(a[1])
        for r in itertools.islice(ins.iter_records(), 100):
            self.assertRegex(r["img_path"], pat)
            self.assertEqual(os.path.getsize(r["img_path"]), sizes["full/CTPA/" + os.path.basename(r["img_path"])])
            self.assertIn("DUA", r["license_flags"])
            self.assertIn("ND", r["license_flags"])
            self.assertIn("NC", r["license_flags"])
            self.assertIn(r["split"], ("train", "val", "test"))
            self.assertIsNotNone(r["patient_id"])

    def test_bimcv_zip_prefix_and_report(self):
        if not os.path.exists(ADAPTERS["bimcv_r"]):
            self.skipTest("no bimcv")
        from fm.data.adapters import bimcv_r
        for r in itertools.islice(bimcv_r.iter_records(), 50):
            self.assertTrue(r["img_path"].startswith("zip://"))
            self.assertEqual(r["img_kind"], "zip_nifti")
            self.assertRegex(r["patient_id"], r"^\d+$")
            self.assertIn("academic_only", r["license_flags"])
            self.assertIn("non_commercial_research_only", r["license_flags"])
            self.assertTrue(r["report_ref"] and "curated_ct_report_path_En.csv" in r["report_ref"])

    def test_luna16_only_complete_zips(self):
        if not os.path.exists(ADAPTERS["luna16"]):
            self.skipTest("no luna16")
        from fm.data.adapters import luna16
        from fm.data.adapters._chest_common import zenodo_complete
        for r in itertools.islice(luna16.iter_records(), 300):
            z = r["img_path"].split("://", 1)[1].split("!", 1)[0]
            self.assertTrue(zenodo_complete(z), z)


if __name__ == "__main__":
    unittest.main()
