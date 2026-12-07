import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import torch
from lpspecnet import matched as m, kth_squeezenet_flp as s, kth_flp_components as f
from lpspecnet.matched_analysis import load_study, analyze
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from lpspecnet.squeezenet_ablation import parameter_digest
from test_kth_polar import fixture
from test_matched import transfer


class KTHSqueezeNetFLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_four_fits_real_architecture_and_paired_signs(self):
        cfg=m.read_json(m.REPO/'configs/matched_kth_squeezenet_flp_224.json')
        s.validate_protocol(cfg);jobs=m.study_jobs(cfg)
        self.assertEqual(len(jobs),4)
        self.assertEqual([x['fold'] for x in jobs],list('abcd'))
        self.assertTrue(all(x['backbone']=='squeezenet1_1' and x['circular'] and x['blurpool'] for x in jobs))
        torch.manual_seed(42);model=m.build_job_model(jobs[0],11)
        torch.manual_seed(42);bare=m.build_job_model(dict(jobs[0],circular=False,blurpool=False),11)
        self.assertEqual(parameter_digest(model),parameter_digest(bare))
        self.assertEqual(sum(isinstance(x,BlurPool2d) for x in model.modules()),4)
        self.assertEqual(sum(isinstance(x,CircularConv2d) for x in model.modules()),8)
        self.assertFalse(any(isinstance(x,torch.nn.BatchNorm2d) for x in model.modules()))
        logits=model(torch.randn(2,1,224,224));self.assertEqual(tuple(logits.shape),(2,11))
        logits.sum().backward()
        self.assertTrue(all(torch.isfinite(x.grad).all() for x in model.parameters() if x.grad is not None))
        for key,value in [('epochs',150),('seeds',[43]),('folds',['a']),('representations',['spatial_ordinarypolar']),('augmentation','rotation')]:
            with self.subTest(key=key),self.assertRaises(ValueError):s.validate_protocol(dict(cfg,**{key:value}))
        metrics=[]
        for bb in s.BACKBONES:
            for rep,on in f.CELLS:
                for fold in 'abcd':
                    value=(.6 if bb=='lpspecnet' else .5)+(.1 if bb=='lpspecnet' else .05)*(int(on)+int(rep=='fourier_logpolar'))
                    metrics.append(dict(backbone=bb,representation=rep,components_on=on,fold=fold,native=value,worst_rotation=value-.2,mean_rotation=value-.1))
        rows=s.backbone_differences(metrics,list('abcd'))
        self.assertEqual(len(rows),16)
        primary=[x for x in rows if x['primary']]
        self.assertEqual(len(primary),4)
        for row in primary:self.assertAlmostEqual(row['native_LP_minus_SQ_pp'],20)

    def test_references_training_transfer_and_complete_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            # Cheap trainable fixtures test orchestration; the real SqueezeNet forward/backward is tested separately.
            def tiny(job,classes):
                return torch.nn.Sequential(torch.nn.Conv2d(1,3,1),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,classes))
            studies=[('matched_kth_backbone_224.json','kth_backbone_224_v1'),('matched_kth_blurpool_224.json',f.ENHANCED),
                     ('matched_kth_representations_224.json',s.SQ_BARE),('matched_kth_lpspecnet_representations_224.json',f.BARE),
                     ('matched_kth_flp_components_224.json',f.EXPERIMENT),('matched_kth_squeezenet_flp_224.json',s.EXPERIMENT)]
            with patch.object(m,'build_job_model',side_effect=tiny):
                for filename,study in studies:
                    cfg=m.read_json(m.REPO/'configs'/filename);cfg.update(epochs=2,batch_size=4,rotation_degrees=[0,90])
                    m.write_json(root/'config.json',cfg)
                    p,manifest,jobs=m.prepare(root,study,root/'data',root/'config.json',True)
                    if study==s.EXPERIMENT:
                        self.assertEqual(len(jobs),4)
                        shutil.copytree(m.REPO/'slurm',root/'slurm')
                        dry=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),study,str(root/'data'),'--dry-run'],capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL='4'))
                        self.assertEqual(dry.returncode,0,dry.stderr);self.assertIn('--array=0-3%4',dry.stdout)
                        self.assertFalse((root/'runs'/study/'slurm').exists())
                    for job in jobs:m.run(root,study,job['index'],root/'data','cpu')
            result=root/'results'/s.EXPERIMENT
            p,manifest,runs=load_study(result)
            self.assertEqual(len(s.comparison_runs(result,p,manifest,runs)),32)
            for field,value in [('runtime',dict(p['squeezenet_component_references']['runtime'],torch='bad')),
                                ('initializations',dict(p['squeezenet_component_references']['initializations'],squeezenet1_1={'parameters':-1}))]:
                bad=copy.deepcopy(p);bad['squeezenet_component_references'][field]=value
                with self.assertRaises(ValueError):s.validate_metadata(bad,runs[0]['metadata'])
            bad=copy.deepcopy(p);bad['squeezenet_component_references']['references'][s.SQ_BARE]['protocol_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'frozen SqueezeNet'):s.comparison_runs(result,bad,manifest,runs)
            with self.assertRaisesRegex(ValueError,'settings/datasets'):
                s.references(root/'results',dict(manifest,classes=['wrong']),p['config'],True)
            with self.assertRaisesRegex(ValueError,'settings/datasets'):
                s.references(root/'results',manifest,dict(p['config'],epochs=3),True)
            for study in (*s.REFERENCES,s.EXPERIMENT):
                archive=root/f'{study}.tar.gz';transfer.pack(root,study,archive);transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            output=analyze(root/'mac/results'/s.EXPERIMENT)
            with (output/'convergence.csv').open() as stream:convergence=list(csv.DictReader(stream))
            self.assertEqual(len(convergence),32)
            self.assertEqual(sum(x['reused_control']=='False' for x in convergence),4)
            with (output/'aggregate_metrics.csv').open() as stream:self.assertEqual(len(list(csv.DictReader(stream))),24)
            with (output/'backbone_differences.csv').open() as stream:diffs=list(csv.DictReader(stream))
            self.assertEqual(len(diffs),16);self.assertEqual(sum(x['primary']=='True' for x in diffs),4)
            with (output/'per_run_metrics.csv').open() as stream:metrics=list(csv.DictReader(stream))
            lookup={(x['backbone'],x['representation'],x['components_on'],x['fold']):x for x in metrics}
            for row in diffs:
                lp,sq=[lookup[bb,row['representation'],row['components_on'],row['fold']] for bb in s.BACKBONES]
                for key in s.METRICS:self.assertAlmostEqual(float(row[key+'_LP_minus_SQ_pp']),100*(float(lp[key])-float(sq[key])))
            self.assertEqual(len(list((output/'figures').glob('*.png'))),8)
            self.assertEqual(len(m.read_json(output/'analysis_manifest.json')['inputs']),32)
            with self.assertRaises(FileExistsError):analyze(root/'mac/results'/s.EXPERIMENT)
            if os.environ.get('LP_SQ_FLP_PREVIEW'):shutil.copytree(output,Path(os.environ['LP_SQ_FLP_PREVIEW']),dirs_exist_ok=True)


if __name__=='__main__':unittest.main()
