"""腹部／全身／脊椎 adapters 的欄位契約與 limit 測試（用 taipei1 實際資料；缺資料就 skip）。

執行（taipei1，env 無 pytest，用 unittest）：
  cd /mnt/shared/p01/Tony/foundation_model && PYTHONPATH=. \
    /mnt/shared/p01/Tony/envs/ctft/bin/python -m unittest tests.test_adapters_abdomen -v
"""
import importlib
import os
import unittest

ROOT = '/mnt/shared/p01/Tony'
HAVE = os.path.isdir(ROOT)

MODULES = ['abdomenatlas', 'deeptumorvqa', 'merlin', 'cads', 'cancerverse', 'pants', 'flare_task4',
           'flare_pancancer', 'flare_task2', 'totalsegmentator', 'kits', 'msd', 'amos22', 'panorama',
           'chaos', 'uls23', 'ctspine1k', 'verse', 'ribfrac']
# 目前確定有資料、必須能產生記錄的模組
MUST_YIELD = {'abdomenatlas', 'merlin', 'cads', 'cancerverse', 'pants', 'flare_task4', 'flare_pancancer',
              'totalsegmentator', 'kits', 'msd', 'amos22', 'chaos', 'ctspine1k', 'verse', 'ribfrac'}

IMG_KINDS = {'nifti', 'npz', 'tar_nifti', 'zip_nifti', 'dicom_dir', 'other'}
LABEL_KINDS = {'seg', 'det_box', 'cls', 'report', 'vqa'}
PROV = {'human', 'pseudo', 'mixed', 'unknown'}
REGIONS = {'chest', 'abdomen', 'whole_body', 'head_neck', 'spine', 'other'}
SPLITS = {'train', 'val', 'test', 'test_locked', 'unassigned'}
LICENSE = {'NC', 'ND', 'SA', 'DUA', 'no_public_annotation', 'no_val_for_train',
           'non_commercial_research_only', 'academic_only', 'cc_by'}
KEYS = {'dataset', 'case_id', 'patient_id', 'img_path', 'img_kind', 'label_sources', 'report_ref',
        'region', 'split', 'license_flags', 'notes'}


def _mod(name):
    return importlib.import_module('fm.data.adapters.' + name)


@unittest.skipUnless(HAVE, '需要 taipei1 的資料目錄')
class AbdomenAdapters(unittest.TestCase):

    def check(self, rec):
        self.assertEqual(set(rec), KEYS)
        self.assertTrue(isinstance(rec['dataset'], str) and rec['dataset'])
        self.assertTrue(isinstance(rec['case_id'], str) and rec['case_id'])
        self.assertTrue(rec['patient_id'] is None or isinstance(rec['patient_id'], str))
        p = rec['img_path']
        self.assertTrue(p.startswith(('/', 'tar://', 'zip://')), p)
        if p.startswith('tar://'):
            self.assertIn('!', p)
            self.assertEqual(rec['img_kind'], 'tar_nifti')
        if p.startswith('zip://'):
            self.assertIn('!', p)
            self.assertIn(rec['img_kind'], ('zip_nifti', 'dicom_dir'))
        self.assertNotIn('.part', p)
        self.assertIn(rec['img_kind'], IMG_KINDS)
        self.assertIn(rec['region'], REGIONS)
        self.assertIn(rec['split'], SPLITS)
        self.assertTrue(rec['report_ref'] is None or isinstance(rec['report_ref'], str))
        self.assertIsInstance(rec['notes'], str)
        self.assertIsInstance(rec['license_flags'], list)
        self.assertLessEqual(set(rec['license_flags']), LICENSE)
        self.assertIsInstance(rec['label_sources'], list)
        for ls in rec['label_sources']:
            self.assertEqual(set(ls), {'name', 'kind', 'provenance', 'path', 'classes', 'notes'})
            self.assertIn(ls['kind'], LABEL_KINDS)
            self.assertIn(ls['provenance'], PROV)
            self.assertIsInstance(ls['path'], str)
            self.assertIsInstance(ls['classes'], list)

    def test_contract_and_limit(self):
        for name in MODULES:
            with self.subTest(name):
                m = _mod(name)
                self.assertEqual(m.NAME, name)
                recs = list(m.iter_records(limit=3))
                self.assertLessEqual(len(recs), 3)
                if name in MUST_YIELD:
                    self.assertGreaterEqual(len(recs), 1, '%s 應有記錄' % name)
                for r in recs:
                    self.check(r)
                self.assertLessEqual(len(list(m.iter_records(limit=1))), 1)
                self.assertEqual(list(m.iter_records(limit=0)), [])

    def test_missing_root_no_exception(self):
        for name in MODULES:
            with self.subTest(name):
                self.assertEqual(list(_mod(name).iter_records(root='/nonexistent_root_xyz', limit=2)), [])

    def test_flare_task4_no_labels_and_flag(self):
        for r in _mod('flare_task4').iter_records(limit=20):
            self.assertEqual(r['label_sources'], [])
            self.assertIn('no_public_annotation', r['license_flags'])

    def test_flare_pancancer_validation_rules(self):
        for r in _mod('flare_pancancer').iter_records(limit=60):
            if r['case_id'].startswith('val-'):
                self.assertIn(r['split'], ('test', 'test_locked'))
                self.assertIn('no_val_for_train', r['license_flags'])

    def test_merlin_split_and_plus(self):
        m = _mod('merlin')
        recs = list(m.iter_records(limit=300))
        self.assertTrue(recs)
        self.assertTrue(all(r['split'] in ('train', 'val', 'test_locked') for r in recs))
        self.assertTrue(all('DUA' in r['license_flags'] for r in recs))
        self.assertTrue(any(any(l['name'].startswith('merlinplus') for l in r['label_sources']) for r in recs))
        locked = m.locked_lesion_cases()
        self.assertEqual(len(locked), 235)
        ids = {r['case_id'] for r in m.iter_records(limit=None)}
        self.assertFalse(set(locked) & ids)

    def test_abdomenatlas_dtvqa_benchmark_locked(self):
        dt = _mod('deeptumorvqa')
        s = dt.case_sets()
        self.assertEqual(len(s['benchmark']), 991)
        self.assertEqual(len(s['train'] & s['val_pool']), 230)
        self.assertEqual(len(s['train'] & s['benchmark']), 68)
        n_bm = 0
        for r in _mod('abdomenatlas').iter_records(limit=1500):
            if r['case_id'] in s['benchmark']:
                n_bm += 1
                self.assertEqual(r['split'], 'test_locked')
                self.assertTrue(any(l['kind'] == 'vqa' for l in r['label_sources']))
            else:
                self.assertNotEqual(r['split'], 'test_locked')
        self.assertGreater(n_bm, 0)
        self.assertEqual(list(dt.iter_records(limit=5)), [])  # ATTACH_ONLY

    def test_cancerverse_size_matches_manifest(self):
        sizes = {}
        with open(os.path.join(ROOT, 'CancerVerse/images/manifest.tsv')) as f:
            for line in f:
                p = line.split('\t')
                sizes[p[0]] = int(p[1])
        for r in _mod('cancerverse').iter_records(limit=15):
            self.assertEqual(os.path.getsize(r['img_path']), sizes[r['case_id']])
            self.assertEqual(r['license_flags'], ['NC', 'ND'])

    def test_hash_split_stable_and_no_test(self):
        from fm.data.adapters import _abd_common as C
        self.assertEqual(C.hash_split('abc'), C.hash_split('abc'))
        self.assertEqual({C.hash_split(str(i)) for i in range(2000)}, {'train', 'val', 'unassigned'})
        frac = sum(C.hash_split(str(i)) == 'train' for i in range(5000)) / 5000
        self.assertTrue(0.86 < frac < 0.94)


if __name__ == '__main__':
    unittest.main()
