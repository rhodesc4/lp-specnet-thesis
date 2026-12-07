import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, kth_backbone as k
from lpspecnet.matched_analysis import analyze, load_study
from test_kth_polar import fixture
from test_matched import transfer


class KTHBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_fixed_budget_and_protocol(self):
        config=m.read_json(m.REPO/'configs/matched_kth_backbone_224.json')
        k.validate_protocol(config)
        jobs=m.study_jobs(config)
        self.assertEqual(len(jobs),8)
        self.assertEqual(len({j['run_id'] for j in jobs}),8)
        self.assertEqual([(j['fold'],j['backbone']) for j in jobs],[(f,b) for f in 'abcd' for b in k.BACKBONES])
        self.assertTrue(all(j['circular'] and not j['blurpool'] and j['seed']==42 for j in jobs))
        for key,value in [('epochs',150),('learning_rate',.0003),('seeds',[42,43]),('folds',['a']),
                          ('image_size',200),('representations',['spatial_logpolar']),('exact_roll_bins',[0,1]),
                          ('translations',[[0,0],[4,0]])]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                k.validate_protocol(dict(config,**{key:value}))
        details=k.protocol_details(config)
        self.assertNotIn('decision_gate',details)
        self.assertNotIn('24-class',str(details))
        for job in jobs[:2]:
            torch.manual_seed(42)
            model=m.build_job_model(job,11)
            self.assertEqual(tuple(model(torch.randn(2,1,224,224)).shape),(2,11))

    def test_eight_fits_resume_fold_analysis_and_transfer(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data')
            cfg=m.read_json(m.REPO/'configs/matched_kth_backbone_224.json')
            cfg.update(epochs=2,batch_size=4,rotation_degrees=[0,90])
            m.write_json(root/'config.json',cfg)
            protocol,manifest,jobs=m.prepare(root,'kth_backbone_smoke',root/'data',root/'config.json',True)
            self.assertNotIn('decision_gate',protocol)
            self.assertNotIn('difference',protocol)
            shutil.copytree(m.REPO/'slurm',root/'slurm')
            result=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),'kth_backbone_smoke',str(root/'data'),'--dry-run'],
                                  capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL='8'))
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('--array=0-7%8',result.stdout)
            for a,b in zip(jobs[::2],jobs[1::2]):
                split=m.job_manifest(manifest,a)
                self.assertEqual(split,m.job_manifest(manifest,b))
                self.assertEqual({r['specimen'] for r in split['records'] if r['split']=='train'},set('abcd')-{a['fold']})
                self.assertEqual({r['specimen'] for r in split['records'] if r['split']=='test'},{a['fold']})
            real_save=m.save_checkpoint
            def interrupted(path,state):
                real_save(path,state);raise RuntimeError('test interruption')
            with patch.object(m,'save_checkpoint',side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError,'test interruption'):
                    m.run(root,'kth_backbone_smoke',0,root/'data','cpu')
            m.run(root,'kth_backbone_smoke',0,root/'data','cpu',resume=True)
            for j in jobs[1:]:m.run(root,'kth_backbone_smoke',j['index'],root/'data','cpu')
            _,_,runs=load_study(root/'results/kth_backbone_smoke')
            self.assertEqual(len(runs),8)
            seen={b:[] for b in k.BACKBONES}
            for r in runs:
                with np.load(root/'results/kth_backbone_smoke'/r['job']['run_id']/'physical.npz') as a:
                    seen[r['job']['backbone']].extend(a['source_ids'].tolist())
            self.assertTrue(all(len(ids)==len(set(ids))==16 for ids in seen.values()))
            self.assertEqual(seen[k.BACKBONES[0]],seen[k.BACKBONES[1]])
            archive=root/'compact.tar.gz'
            transfer.pack(root,'kth_backbone_smoke',archive);transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            _,_,imported=load_study(root/'mac/results/kth_backbone_smoke')
            for r,s in zip(runs,imported):
                np.testing.assert_array_equal(r['suites']['physical']['predicted'],s['suites']['physical']['predicted'])
            output=analyze(root/'mac/results/kth_backbone_smoke')
            self.assertEqual(len(list((output/'figures').glob('*.png'))),4)
            self.assertEqual(m.read_json(output/'analysis_manifest.json')['aggregation_unit'],'held_out_specimen_fold')
            self.assertIsNone(m.read_json(output/'analysis_manifest.json')['bootstrap'])
            for b in k.BACKBONES:
                self.assertEqual(np.loadtxt(output/f'confusion_{b}.csv',delimiter=',').sum(),16)
            with self.assertRaises(FileExistsError):analyze(root/'mac/results/kth_backbone_smoke')
            # Deliberately asymmetric fold outcomes detect reversed signs or pooling by seed.
            controlled=copy.deepcopy(runs)
            for r in controlled:
                right=(r['job']['backbone']==k.BACKBONES[0]) == (r['job']['fold']!='d')
                labels=np.array([x['label'] for x in m.job_manifest(manifest,r['job'])['records'] if x['split']=='test'])
                data=r['suites']['physical'];data['balanced'][:]=float(right)
                data['predicted'][:]=labels if right else 1-labels
            known=k.analyze(root/'results/kth_backbone_smoke','known',protocol,manifest,controlled)
            with (known/'paired_differences.csv').open() as f: paired=list(csv.DictReader(f))
            self.assertEqual([float(r['native_LP_minus_Squeeze_pp']) for r in paired],[100.,100.,100.,-100.])
            self.assertIn('+50.00',(known/'SUMMARY.md').read_text())
            # A copied result from another specimen must fail even with updated artifact hashes.
            directory=root/'mac/results/kth_backbone_smoke'/jobs[0]['run_id']
            path=directory/'physical.npz'
            with np.load(path) as a: arrays={key:a[key] for key in a.files}
            arrays['source_ids']=np.array([s.replace('sample_a','sample_b') for s in arrays['source_ids']])
            np.savez_compressed(path,**arrays)
            complete=m.read_json(directory/'complete.json');complete['artifacts']['physical.npz']=m.digest(path.read_bytes())
            m.write_json(directory/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'Held-out source'):load_study(root/'mac/results/kth_backbone_smoke')
            if os.environ.get('LP_KTH_BACKBONE_PREVIEW'):
                shutil.copytree(output,Path(os.environ['LP_KTH_BACKBONE_PREVIEW']),dirs_exist_ok=True)


if __name__=='__main__': unittest.main()
