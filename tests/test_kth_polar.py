import copy
import csv
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from lpspecnet import matched as m
from lpspecnet.kth_polar import inspect_data, validate_protocol
from lpspecnet.matched_analysis import analyze, load_study
from test_matched import transfer


def fixture(root):
    rng=np.random.default_rng(71)
    for material in ('alpha','beta'):
        for sample in 'abcd':
            folder=root/material/f'sample_{sample}';folder.mkdir(parents=True)
            for i in (1,2):
                Image.fromarray(rng.integers(0,256,(35,32,3),dtype=np.uint8)).save(folder/f'1{sample}-scale_2_im_{i}_col.png')


class KTHPolarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_fixed_budget_and_specimen_guards(self):
        cfg=m.read_json(m.REPO/'configs/matched_kth_polar_150.json')
        m.validate_config(cfg);validate_protocol(cfg,False)
        jobs=m.study_jobs(cfg)
        self.assertEqual(len(jobs),8)
        self.assertEqual(len({j['run_id'] for j in jobs}),8)
        for key,value in [('seeds',[42,43]),('folds',['a']),('epochs',151),('translations',[[0,0],[4,0]])]:
            bad=dict(cfg,**{key:value})
            with self.assertRaises(ValueError):
                m.validate_config(bad);validate_protocol(bad,False)
        with tempfile.TemporaryDirectory() as temp:
            data=Path(temp);fixture(data)
            manifest=inspect_data(data,True)
            heldout=[]
            for job in jobs[::2]:
                records=m.job_manifest(manifest,job)['records']
                train={r['id'] for r in records if r['split']=='train'}
                test={r['id'] for r in records if r['split']=='test'}
                self.assertFalse(train & test);self.assertEqual(len(train),12);self.assertEqual(len(test),4)
                self.assertEqual({r['specimen'] for r in records if r['split']=='test'},{job['fold']})
                heldout+=list(test)
            self.assertEqual(len(set(heldout)),16)
            with self.assertRaisesRegex(ValueError,'11 material'):inspect_data(data)
            a=next((data/'alpha/sample_a').glob('*.png'));b=next((data/'alpha/sample_b').glob('*.png'))
            b.write_bytes(a.read_bytes())
            with self.assertRaisesRegex(ValueError,'crosses specimens'):inspect_data(data,True)

    def test_eight_fits_analysis_compact_and_slurm(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data')
            cfg=m.read_json(m.REPO/'configs/matched_kth_polar_150.json')
            cfg.update(image_size=32,epochs=1,batch_size=4,rotation_degrees=[0,45,90])
            m.write_json(root/'cfg.json',cfg)
            _,manifest,jobs=m.prepare(root,'kth_smoke',root/'data',root/'cfg.json',True)
            # The unchanged submission helper must expose all eight jobs.
            import shutil
            shutil.copytree(m.REPO/'slurm',root/'slurm')
            result=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),'kth_smoke',str(root/'data'),'--dry-run'],
                capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL='8'))
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('--array=0-7%8',result.stdout)
            for job in jobs:m.run(root,'kth_smoke',job['index'],root/'data','cpu')
            _,_,runs=load_study(root/'results/kth_smoke')
            self.assertEqual(len(runs),8)
            for job in jobs:
                with np.load(root/'results/kth_smoke'/job['run_id']/'physical.npz') as arrays:
                    self.assertTrue(all(f'/sample_{job["fold"]}/' in source for source in arrays['source_ids']))
            dest=analyze(root/'results/kth_smoke')
            pair=m.read_json(dest/'paired_comparison.json')[0]
            expected=[100*(runs[i]['suites']['physical']['balanced'][0]-runs[i+1]['suites']['physical']['balanced'][0]) for i in range(0,8,2)]
            np.testing.assert_allclose(pair['per_fold_differences_pp'],expected)
            self.assertAlmostEqual(pair['mean_linearpolar_minus_logpolar_pp'],np.mean(expected))
            self.assertNotIn('class_bootstrap_lower_pp',pair)
            with (dest/'per_run_metrics.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual({r['fold'] for r in rows},set('abcd'))
            self.assertNotIn('Paired seeds',(dest/'SUMMARY.md').read_text())
            self.assertIsNone(m.read_json(dest/'analysis_manifest.json')['bootstrap'])
            self.assertEqual(len(list((dest/'figures').glob('*.png'))),6)
            if os.environ.get('LP_TEST_PREVIEW'):
                shutil.copytree(dest,Path(os.environ['LP_TEST_PREVIEW']),dirs_exist_ok=True)
            for rep in cfg['representations']:
                self.assertEqual(np.loadtxt(dest/f'confusion_{rep}.csv',delimiter=',').sum(),16)
            # Known asymmetric predictions catch reversed signs and accidental seed grouping.
            controlled=copy.deepcopy(runs)
            for run in controlled:
                job=run['job'];right=(job['representation']=='spatial_linearpolar') == (job['fold']!='d')
                labels=np.array([r['label'] for r in m.job_manifest(manifest,job)['records'] if r['split']=='test'])
                for suite in run['suites'].values():
                    suite['predicted'][:]=labels if right else 1-labels
                    suite['correct'][:]=right;suite['class_accuracy'][:]=float(right)
                    suite['balanced'][:]=float(right);suite['consistency'][:]=1.
            protocol=m.read_json(root/'runs/kth_smoke/protocol.json')
            with patch('lpspecnet.matched_analysis.load_study',return_value=(protocol,manifest,controlled)):
                known=analyze(root/'results/kth_smoke','known_contrast')
            contrast=m.read_json(known/'paired_comparison.json')[0]
            self.assertEqual(contrast['per_fold_differences_pp'],[100.,100.,100.,-100.])
            self.assertEqual(contrast['mean_linearpolar_minus_logpolar_pp'],50.)
            self.assertTrue(m.read_json(known/'decision_gate.json')['exploratory_gate_met'])
            archive=root/'compact.tar.gz';transfer.pack(root,'kth_smoke',archive)
            transfer.import_study(root/'imported',archive)
            _,_,imported=load_study(root/'imported/results/kth_smoke')
            self.assertFalse(list((root/'imported').rglob('*.pt')))
            for original,loaded in zip(runs,imported):
                np.testing.assert_array_equal(original['suites']['physical']['predicted'],loaded['suites']['physical']['predicted'])
            # A wrong fold's source IDs must be rejected even if its file hash is updated.
            directory=root/'imported/results/kth_smoke'/jobs[0]['run_id']
            path=directory/'physical.npz'
            with np.load(path) as data:arrays={key:data[key] for key in data.files}
            arrays['source_ids']=np.array([s.replace('sample_a','sample_b') for s in arrays['source_ids']])
            np.savez_compressed(path,**arrays)
            complete=m.read_json(directory/'complete.json');complete['artifacts']['physical.npz']=m.digest(path.read_bytes());m.write_json(directory/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'Held-out source'):load_study(root/'imported/results/kth_smoke')


if __name__=='__main__':unittest.main()
