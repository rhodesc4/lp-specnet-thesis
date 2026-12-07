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
from lpspecnet import matched as m, representation_backbones as b, representation_comparison as r
from lpspecnet.matched_analysis import analyze, load_study
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from test_matched import fixture as outex_fixture, transfer
from test_kth_polar import fixture as kth_fixture


class RepresentationBackboneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budgets_recipe_and_backbone(self):
        for dataset, count, classes in [('outex',18,24), ('kth',24,11)]:
            cfg=m.read_json(m.REPO/f'configs/matched_{dataset}_lpspecnet_representations_224.json')
            old=m.read_json(m.REPO/f'configs/matched_{dataset}_representations_224.json')
            b.validate_protocol(cfg)
            self.assertEqual(b.reference_config(cfg), old)
            jobs=m.study_jobs(cfg)
            self.assertEqual(len(jobs), count)
            self.assertEqual(len({j['run_id'] for j in jobs}),count)
            hashes=[]
            for job, control in zip(jobs[:6], m.study_jobs(old)[:6]):
                self.assertEqual({k:v for k,v in job.items() if k not in ('backbone','run_id')},
                                 {k:v for k,v in control.items() if k not in ('backbone','run_id')})
                self.assertEqual(job['backbone'],'lpspecnet')
                self.assertFalse(job['circular'] or job['blurpool'])
                torch.manual_seed(job['seed']); model=m.build_job_model(job,classes)
                self.assertFalse(any(isinstance(x,(BlurPool2d,CircularConv2d)) for x in model.modules()))
                self.assertTrue(any(isinstance(x,torch.nn.BatchNorm2d) for x in model.modules()))
                self.assertEqual(tuple(model(torch.randn(2,1,224,224)).shape),(2,classes))
                hashes.append(m.model_digest(model))
            self.assertEqual(len(set(hashes)),1)
            for key,value in [('epochs',150),('learning_rate',.0003),('image_size',200),('augmentation','rotation')]:
                with self.subTest(key=key),self.assertRaises(ValueError):
                    b.validate_protocol(dict(cfg,**{key:value}))

    def test_frozen_controls_transfer_pairing_and_analysis(self):
        for dataset,fixture,count in [('outex',outex_fixture,18),('kth',kth_fixture,24)]:
            with self.subTest(dataset=dataset),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);fixture(root/'data')
                cfg=m.read_json(m.REPO/f'configs/matched_{dataset}_representations_224.json')
                cfg.update(epochs=2,batch_size=4,rotation_degrees=[0,90])
                m.write_json(root/'old.json',cfg)
                reference=cfg['experiment']
                _,manifest,old_jobs=m.prepare(root,reference,root/'data',root/'old.json',True)
                for job in old_jobs:m.run(root,reference,job['index'],root/'data','cpu')
                current=root/'modified_source'
                shutil.copytree(m.REPO/'src',current/'src')
                shared=current/'src/lpspecnet/matched.py'
                shared.write_text(shared.read_text().replace('def represent(image, representation):',
                    'def represent(image, representation):\n    image = image + 1'))
                with patch.object(m,'REPO',current),self.assertRaisesRegex(ValueError,'Shared numerical source changed'):
                    b.compatible_source(root/'results'/reference)
                cfg['experiment']=f'{dataset}_lpspecnet_representations_224_v1'
                study=cfg['experiment'];m.write_json(root/'new.json',cfg)
                with self.assertRaisesRegex(ValueError,'datasets differ'):
                    b.prepare_reference(root,dict(manifest,classes=['wrong']),cfg,True)
                with self.assertRaisesRegex(ValueError,'settings differ'):
                    b.prepare_reference(root,manifest,dict(cfg,epochs=3),True)
                runtime=m.runtime(torch.device('cpu'))
                with patch.object(m,'runtime',return_value=dict(runtime,torch='wrong')):
                    with self.assertRaisesRegex(ValueError,'Preparation software'):
                        b.prepare_reference(root,manifest,cfg,True)
                protocol,_,jobs=m.prepare(root,study,root/'data',root/'new.json',True)
                shutil.copytree(m.REPO/'slurm',root/'slurm')
                dry=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),study,str(root/'data'),'--dry-run'],
                    capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL=str(count)))
                self.assertEqual(dry.returncode,0,dry.stderr)
                self.assertIn(f'--array=0-{count-1}%{count}',dry.stdout)
                real_save=m.save_checkpoint
                def interrupted(path,state):
                    real_save(path,state);raise RuntimeError('test interruption')
                with patch.object(m,'save_checkpoint',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'test interruption'):
                    m.run(root,study,0,root/'data','cpu')
                m.run(root,study,0,root/'data','cpu',resume=True)
                for job in jobs[1:]:m.run(root,study,job['index'],root/'data','cpu')
                result=root/'results'/study
                _,_,runs=load_study(result)
                with self.assertRaisesRegex(ValueError,'Supply --reference-results'):
                    analyze(result)
                self.assertFalse((result/'analysis/v1').exists())
                with self.assertRaisesRegex(ValueError,'software/device'):
                    meta=copy.deepcopy(runs[0]['metadata']);meta['runtime']['torch']='wrong'
                    b.validate_metadata(protocol,meta)
                bad=copy.deepcopy(protocol);bad['backbone_reference']['reference']['protocol_sha256']='wrong'
                with self.assertRaisesRegex(ValueError,'frozen contract'):
                    b.comparison_runs(bad,manifest,runs,root/'results'/reference)
                for name in [reference,study]:
                    archive=root/f'{name}.tar.gz'
                    transfer.pack(root,name,archive);transfer.import_study(root/'mac',archive)
                self.assertFalse(list((root/'mac').rglob('*.pt')))
                copied=root/'mac/results'/study;control=root/'mac/results'/reference
                output=analyze(copied,reference_results=control)
                comparison=output/'backbone_comparison'
                self.assertIn('LP-SpecNet backbone',(output/'SUMMARY.md').read_text())
                self.assertIn('SqueezeNet',(comparison/'SUMMARY.md').read_text())
                self.assertEqual(len(list((output/'figures').glob('*.png'))),6)
                self.assertEqual(len(list((comparison/'figures').glob('*.png'))),7)
                with (comparison/'convergence.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),2*count)
                with (comparison/'paired_differences.csv').open() as f:paired=list(csv.DictReader(f))
                self.assertEqual(len(paired),count)
                all_runs=b.comparison_runs(protocol,manifest,runs,control)
                indexed={(x['job']['backbone'],x['job']['representation'],r.group(x['job'])):x for x in all_runs}
                for row in paired:
                    a=indexed['lpspecnet',row['representation'],row['paired_group']]['suites']['physical']
                    c=indexed['squeezenet1_1',row['representation'],row['paired_group']]['suites']['physical']
                    self.assertAlmostEqual(float(row['native_LP_minus_SqueezeNet_pp']),100*(a['balanced'][0]-c['balanced'][0]))
                with self.assertRaises(FileExistsError):analyze(copied,reference_results=control)
                if os.environ.get('LP_BACKBONE_PREVIEW'):
                    shutil.copytree(output,Path(os.environ['LP_BACKBONE_PREVIEW'])/dataset,dirs_exist_ok=True)


if __name__=='__main__':unittest.main()
