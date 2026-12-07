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
from lpspecnet import matched as m, kth_flp_ablation as a, kth_flp_components as f, representation_backbones as b
from lpspecnet.matched_analysis import load_study, analyze
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from lpspecnet.squeezenet_ablation import parameter_digest, convergence_metrics
from test_kth_polar import fixture
from test_matched import transfer


class KTHFLPAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_eight_jobs_real_architectures_and_effects(self):
        cfg=m.read_json(m.REPO/'configs/matched_kth_flp_ablation_224.json')
        a.validate_protocol(cfg);jobs=m.study_jobs(cfg)
        self.assertEqual(len(jobs),8)
        self.assertEqual([x['index'] for x in jobs],list(range(8)))
        self.assertEqual([(x['circular'],x['blurpool'],x['fold']) for x in jobs],
                         [(c,b,fold) for c,b in ((True,False),(False,True)) for fold in 'abcd'])
        self.assertEqual(len({x['run_id'] for x in jobs}),8)
        initial=None
        for circ,bp in a.CELLS:
            torch.manual_seed(42)
            model=m.build_job_model(dict(jobs[0],circular=circ,blurpool=bp),11)
            sha=parameter_digest(model)
            if initial is None:initial=sha
            self.assertEqual(sha,initial)
            self.assertEqual(sum(isinstance(x,BlurPool2d) for x in model.modules()),4 if bp else 0)
            self.assertEqual(any(isinstance(x,CircularConv2d) for x in model.modules()),circ)
            for module in model.modules():
                if isinstance(module,BlurPool2d):
                    self.assertEqual(module.circular,circ);self.assertFalse(module.circular_r)
            logits=model(torch.randn(2,1,224,224));self.assertEqual(tuple(logits.shape),(2,11))
            logits.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        for key,value in [('epochs',150),('seeds',[43]),('folds',['a']),('representations',['spatial_ordinarypolar']),('augmentation','rotation'),('learning_rate',.0003)]:
            with self.subTest(key=key),self.assertRaises(ValueError):a.validate_protocol(dict(cfg,**{key:value}))
        metrics=[dict(circular=c,blurpool=b,fold='a',native=v,worst_rotation=v-.1,mean_rotation=v-.05)
                 for (c,b),v in zip(a.CELLS,[.4,.5,.6,.9])]
        effects={x['contrast']:x for x in a.paired_differences(metrics,['a'])}
        expected={'circular_without_blurpool':10,'circular_with_blurpool':30,'blurpool_without_circular':20,
                  'blurpool_with_circular':40,'both_minus_neither':50,'interaction':20}
        for name,value in expected.items():
            for key in a.METRICS:self.assertAlmostEqual(effects[name][key+'_pp'],value)
        history=[dict(train_loss=.02,train_accuracy=.995,eval_train_loss=.02-i*.0002,eval_train_accuracy=.995) for i in range(25)]
        self.assertTrue(convergence_metrics(history)['still_improving_loss_flag'])
        history[-1]['eval_train_accuracy']=.9
        self.assertTrue(convergence_metrics(history)['low_training_fit_flag'])

    def test_frozen_controls_workflow_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            # Tiny trainable fixtures verify orchestration; all real component variants are checked above.
            def tiny(job,classes):
                return torch.nn.Sequential(torch.nn.Conv2d(1,3,1),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,classes))
            studies=[('matched_kth_backbone_224.json','kth_backbone_224_v1'),('matched_kth_blurpool_224.json',f.ENHANCED),
                     ('matched_kth_representations_224.json','kth_representations_224_v1'),('matched_kth_lpspecnet_representations_224.json',f.BARE),
                     ('matched_kth_flp_components_224.json',f.EXPERIMENT),('matched_kth_flp_ablation_224.json',a.EXPERIMENT)]
            with patch.object(m,'build_job_model',side_effect=tiny):
                for filename,study in studies:
                    cfg=m.read_json(m.REPO/'configs'/filename);cfg.update(epochs=2,batch_size=4,rotation_degrees=[0,90])
                    m.write_json(root/'config.json',cfg)
                    p,manifest,jobs=m.prepare(root,study,root/'data',root/'config.json',True)
                    if study==a.EXPERIMENT:
                        self.assertEqual(len(jobs),8)
                        shutil.copytree(m.REPO/'slurm',root/'slurm')
                        dry=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),study,str(root/'data'),'--dry-run'],capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL='8'))
                        self.assertEqual(dry.returncode,0,dry.stderr);self.assertIn('--array=0-7%8',dry.stdout)
                        self.assertFalse((root/'runs'/study/'slurm').exists())
                        with self.assertRaises(FileExistsError):m.prepare(root,study,root/'data',root/'config.json',True)
                    for job in jobs:m.run(root,study,job['index'],root/'data','cpu')
            result=root/'results'/a.EXPERIMENT
            p,manifest,runs=load_study(result)
            self.assertEqual(len(a.comparison_runs(result,p,manifest,runs)),16)
            for field,value in [('runtime',dict(p['component_references']['runtime'],torch='bad')),
                                ('initialization',dict(p['component_references']['initialization'],parameters=-1))]:
                bad=copy.deepcopy(p);bad['component_references'][field]=value
                with self.assertRaises(ValueError):a.validate_metadata(bad,runs[0]['metadata'])
            for circ,bp in ((False,False),(True,True)):
                bad=copy.deepcopy(runs[0]['metadata']);bad['job'].update(circular=circ,blurpool=bp)
                with self.assertRaisesRegex(ValueError,'ONE component'):a.validate_metadata(p,bad)
            bad=copy.deepcopy(p);bad['component_references']['references'][f.BARE]['protocol_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'frozen component'):a.comparison_runs(result,bad,manifest,runs)
            with self.assertRaisesRegex(ValueError,'16 runs'):a.comparison_runs(result,p,manifest,runs[:-1])
            for new_manifest,new_config in [(dict(manifest,classes=['wrong']),p['config']),(manifest,dict(p['config'],epochs=3))]:
                with self.assertRaisesRegex(ValueError,'settings/datasets'):a.references(root/'results',new_manifest,new_config,True)
            current=root/'modified';shutil.copytree(m.REPO/'src',current/'src')
            shared=current/'src/lpspecnet/matched.py'
            shared.write_text(shared.read_text().replace('def represent(image, representation):','def represent(image, representation):\n    image = image + 1'))
            with patch.object(m,'REPO',current),self.assertRaisesRegex(ValueError,'Shared numerical source changed'):
                b.compatible_source(root/'results'/f.BARE)
            for study in (*a.REFERENCES,a.EXPERIMENT):
                archive=root/f'{study}.tar.gz';transfer.pack(root,study,archive);transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            copied=root/'mac/results'/a.EXPERIMENT;output=analyze(copied)
            def rows(name):
                with (output/(name+'.csv')).open() as stream:return list(csv.DictReader(stream))
            convergence=rows('convergence')
            self.assertEqual(len(convergence),16);self.assertEqual(sum(x['reused_control']=='False' for x in convergence),8)
            self.assertEqual(len(rows('aggregate_metrics')),12)
            diffs=rows('paired_differences');self.assertEqual(len(diffs),24)
            metrics=rows('per_run_metrics')
            for row in metrics:
                for key in ('circular','blurpool'):row[key]=row[key]=='True'
                for key in a.METRICS:row[key]=float(row[key])
            for actual,expected in zip(diffs,a.paired_differences(metrics,list('abcd'))):
                self.assertEqual(actual['contrast'],expected['contrast'])
                for key in a.METRICS:self.assertAlmostEqual(float(actual[key+'_pp']),expected[key+'_pp'])
            self.assertEqual(len(list((output/'figures').glob('*.png'))),8)
            self.assertEqual(len(list((output/'figures').glob('*.pdf'))),8)
            self.assertEqual(len(m.read_json(output/'analysis_manifest.json')['inputs']),16)
            with self.assertRaises(FileExistsError):analyze(copied)
            # A modified imported payload must fail before plotting.
            history=next(copied.glob('*/history.csv'));history.write_text(history.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'Corrupt/changed'):load_study(copied)
            if os.environ.get('LP_FLP_ABLATION_PREVIEW'):shutil.copytree(output,Path(os.environ['LP_FLP_ABLATION_PREVIEW']),dirs_exist_ok=True)


if __name__=='__main__':unittest.main()
