import importlib.util
from pathlib import Path
import unittest
import numpy as np
from lpspecnet import representation_backbones as b, representation_comparison as r

spec = importlib.util.spec_from_file_location('overview', Path(__file__).resolve().parents[1]/'tools/plot_representation_backbones.py')
overview = importlib.util.module_from_spec(spec)
spec.loader.exec_module(overview)


class OverviewTests(unittest.TestCase):
    def test_worst_is_mean_of_run_minima_and_groups_stay_separate(self):
        runs = []
        for backbone in b.BACKBONES:
            for rep in r.REPRESENTATIONS:
                for seed, values in [(42,[.9,.5]),(43,[.4,.8])]:
                    runs.append(dict(job=dict(backbone=backbone, representation=rep, seed=seed,
                                              run_id=f'{backbone}_{rep}_{seed}'),
                                     suites={'physical': {'balanced':np.array(values)}}))
        per_run, aggregate = overview.summarize(list(reversed(runs)), 'outex')
        self.assertEqual(len(per_run), 24)
        self.assertEqual(len(aggregate), 24)
        for row in aggregate:
            self.assertEqual(row['n'], 2)
            self.assertEqual(row['dataset'], 'outex')
            self.assertAlmostEqual(row['mean_percent'], 65 if row['metric']=='native' else 45)
            self.assertAlmostEqual(row['sd_percent'], (50 if row['metric']=='native' else 10)/np.sqrt(2))

    def test_native_partitions_three_backbones_and_missing_cell(self):
        runs = []
        for backbone, _ in overview.MODELS:
            for rep in r.REPRESENTATIONS:
                for partition in ('1','2'):
                    runs.append(dict(job=dict(backbone=backbone, representation=rep, seed=42,
                        partition=partition, run_id=f'{backbone}_{rep}_{partition}'),
                        suites={'physical': {'balanced':np.array([.9,.5])}}))
        per_run, aggregate = overview.summarize(runs, 'dtd')
        self.assertEqual({x['group'] for x in per_run}, {'1','2'})
        self.assertEqual(len(aggregate),36)
        self.assertTrue(all(x['n']==2 for x in aggregate))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            overview.summarize(runs[:-1], 'dtd')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            overview.summarize(runs+[runs[0]], 'dtd')


if __name__ == '__main__':
    unittest.main()
