import json,unittest,hashlib,tempfile
from pathlib import Path
import numpy as np
from Tests import generate
from Code.CreateData.generate_data import generate as generate_observations
from Code.CreateData.reference_data import load_pool, select_tasks, DATA_DIR, pool_sha256, load_partition, select_partition_tasks, split_rows, DATASETS, load_gsq_pool
from Code.Method.dgsq import reputation,aggregate,reward,state,payment,QPolicy
from Tests import run_protocol
C=json.loads((Path(__file__).resolve().parents[1]/'configs/default.json').read_text())
class Core(unittest.TestCase):
    def test_generation(self):
        t=np.arange(1.,51.); a=generate(t,10,.2,17); b=generate(t,10,.2,17,.5)
        np.testing.assert_array_equal(a['gold_reports'],b['gold_reports']); self.assertEqual(a['reports'].shape,(50,10)); self.assertEqual(len(b['colluders']),5)
        np.testing.assert_array_equal(a['reports'],generate(t,10,.2,17)['reports'])
    def test_reference_data(self):
        for dataset in ('intel', 'metro'):
            pool = load_pool(dataset)
            self.assertEqual(pool.shape, (10000,))
            truth, indices = select_tasks(pool, 500, 17)
            self.assertEqual(len(np.unique(indices)), 500)
            np.testing.assert_array_equal(truth, pool[indices - 1])
            np.testing.assert_array_equal(indices, select_tasks(pool, 500, 17)[1])
            self.assertFalse(np.array_equal(indices, select_tasks(pool, 500, 42)[1]))
            np.testing.assert_array_equal(pool, select_tasks(pool, 10000, 17)[0])
            reports, mu, intensity, scale = generate_observations(truth, 10, .2, 17)
            d = generate(truth, 10, .2, 17)
            np.testing.assert_array_equal(d['reports'], reports)
            self.assertTrue(np.isfinite(reports).all())
        report = json.loads((DATA_DIR / 'preprocessing_report.json').read_text())
        for dataset in ('intel', 'metro'):
            pool = load_pool(dataset)
            expected = report['datasets'][dataset]
            self.assertEqual(pool_sha256(dataset), expected['sha256'])
            np.testing.assert_allclose([pool.mean(), pool.std(), pool.min(), pool.max()],
                [expected[k] for k in ('mean','std_ddof0','min','max')], atol=1e-10, rtol=0)
    def test_partition_integrity(self):
        expected_hashes = {'intel': {'train': '208f4297c5789c2969685aa767289d1ebabd4a2ea432835de502628554d9c67d', 'validation': '5da92a10e2701cd4c6429a78b7d8855a19c7ef6949b572c8c607ad3053570289', 'gsq': '45f03d7af000cf44bb91f82c0bf0a79da4a748ca2638039316066fbca5f74af2'}, 'metro': {'train': '208f4297c5789c2969685aa767289d1ebabd4a2ea432835de502628554d9c67d', 'validation': '5da92a10e2701cd4c6429a78b7d8855a19c7ef6949b572c8c607ad3053570289', 'gsq': '45f03d7af000cf44bb91f82c0bf0a79da4a748ca2638039316066fbca5f74af2'}}
        for dataset in DATASETS:
            full = load_pool(dataset)
            train, tr = load_partition(dataset, 'train')
            val, va = load_partition(dataset, 'validation')
            gold, gr = load_gsq_pool(dataset)
            self.assertEqual(len(gold), 1000)
            self.assertEqual(len(np.intersect1d(tr, gr)), 0)
            self.assertEqual(len(np.intersect1d(va, gr)), 0)
            self.assertEqual((len(train), len(val)), (7200, 1800))
            self.assertEqual(len(np.intersect1d(tr, va)), 0)
            np.testing.assert_array_equal(np.sort(np.r_[tr, va, gr]), np.arange(1, 10001))
            for split, rows, values in [('train', tr, train), ('validation', va, val), ('gsq', gr, gold)]:
                np.testing.assert_array_equal(full[rows - 1], values)
                digest = hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()
                self.assertEqual(digest, expected_hashes[dataset][split])
    def test_partition_sampling(self):
        for dataset in DATASETS:
            for split in ('train','validation'):
                values, rows = load_partition(dataset, split)
                for seed in C['seeds']:
                    truth, ids = select_partition_tasks(dataset, 500, seed, split)
                    self.assertEqual(len(np.unique(ids)), 500)
                    self.assertTrue(np.isin(ids, rows).all())
                    np.testing.assert_array_equal(truth, load_pool(dataset)[ids-1])
                    np.testing.assert_array_equal(ids, select_partition_tasks(dataset, 500, seed, split)[1])
            with self.assertRaises(ValueError):
                select_partition_tasks(dataset, 1801, 17)
            with self.assertRaises(ValueError):
                load_partition(dataset, 'test')
    def test_generator_partition(self):
        from Code.CreateData.generate_data import build
        with tempfile.TemporaryDirectory() as tmp:
            for dataset in DATASETS:
                for split in ('train','validation'):
                    pool, rows = load_partition(dataset, split)
                    path = Path(tmp)/'data.npz'
                    build(pool, 30, 4, np.array([17]), np.array([.2]), path, source_rows=rows, split=split)
                    t, ids = select_partition_tasks(dataset, 30, 17, split)
                    with np.load(path, allow_pickle=False) as d:
                        np.testing.assert_array_equal(d['source_pool_row'][0], ids)
                        np.testing.assert_array_equal(d['truth'][0], t)
                        np.testing.assert_array_equal(d['reports'][0,0], generate(t,4,.2,17)['reports'])
                        self.assertEqual(d['data_split'].item(), split)
    def test_independent_gsq(self):
        from Code.CreateData.generate import generate as generate_data
        from Code.Method.Baselines._common import GoldPool
        for dataset in DATASETS:
            gold_pool = load_gsq_pool(dataset)
            t, ids = select_partition_tasks(dataset, 90, 17)
            d = generate_data(t, 8, .2, 17, gold_pool=gold_pool)
            d['source_pool_row'] = ids
            gold = GoldPool(d, 8)
            self.assertIn(d['gold_source_pool_row'][d['initial_gold_index']], gold_pool[1])
            self.assertEqual(d['initial_truth'], gold_pool[0][d['initial_gold_index']])
            self.assertFalse(np.intersect1d(ids, gold_pool[1]).size)
            i = gold.order[0,0]
            self.assertEqual(gold.take(0)[0], d['gold_reports'][i,0])
            i = gold.order[1,0]
            self.assertEqual(gold.take(0)[0], d['gold_reports'][i,0])
            for strategy in ('DGSQ-TD','Fixed Low','Fixed High','Random','CrowdDQS','None'):
                c = dict(C, tasks=90, recruit_count=5)
                _, _, _, gs, _ = run_protocol(d,c,C['datasets'][dataset]['emax'],17,strategy)
                self.assertTrue(np.isin(gs.gsq_source_pool_row,gold_pool[1]).all())
                self.assertFalse(gs.duplicated(['user','gsq_source_pool_row']).any())
                self.assertFalse((gs.gsq_source_pool_row == gold.rows[gold.initial]).any())
                for user, group in gs.groupby('user'):
                    expected = gold.rows[gold.order[:len(group),user]]
                    np.testing.assert_array_equal(group.gsq_source_pool_row,expected)
                    np.testing.assert_allclose(group.gsq_truth,load_pool(dataset)[expected-1])
                    np.testing.assert_allclose(group.new_rep,reputation(group.gsq_report,group.gsq_truth,C['datasets'][dataset]['emax'],C['rmin']))
            overlap = dict(d, source_pool_row=gold_pool[1][:len(t)])
            with self.assertRaises(ValueError):
                GoldPool(overlap,8)

    def test_core(self):
        np.testing.assert_allclose(reputation([10,12,20],10,4,.01),[1,.5,.01]); t,w=aggregate([2,2,2],[.1,.5,.9],C); self.assertAlmostEqual(t,2); np.testing.assert_allclose(w,np.array([.1,.5,.9])/1.5); self.assertAlmostEqual(w.sum(),1)
        self.assertEqual(state(.95,11,[],[],C)[0],(4,4,0,0)); self.assertLessEqual(abs(reward(1,.2,.9,3,.1,C)),4)
        self.assertAlmostEqual(payment([.1],[.08],1,C),.096)
    def test_simulation(self):
        c=dict(C,tasks=30); d=generate(np.arange(1.,31.),4,.2,17); s,f,e,g,q=run_protocol(d,c,3.5,17); self.assertEqual(s['GSQ']+s['regular_tasks'],30); self.assertEqual(q.shape,(5,5,5,5,2)); self.assertTrue(np.max(abs(q))<=40)
        self.assertEqual(run_protocol(d,c,3.5,17,'None')[0]['GSQ'],0)
if __name__=='__main__':unittest.main()
