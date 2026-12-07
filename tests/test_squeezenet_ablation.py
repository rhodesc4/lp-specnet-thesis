import copy
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from torchvision.models import squeezenet1_1
from lpspecnet import matched as m
from lpspecnet import squeezenet_ablation as a
from lpspecnet.matched_analysis import analyze, load_study
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from test_matched import fixture, transfer


class SqueezeNetAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config=m.read_json(m.REPO/'configs/matched_outex_squeezenet_224.json')

    def test_registered_cells_and_guards(self):
        a.validate_protocol(self.config)
        jobs=m.study_jobs(self.config)
        self.assertEqual(len(jobs),24)
        self.assertEqual(len({j['run_id'] for j in jobs}),24)
        self.assertEqual([j['index'] for j in jobs],list(range(24)))
        self.assertEqual({j['representation'] for j in jobs},{'spatial_linearpolar'})
        for change in ({'experiment':'typo'},{'seeds':[42]},{'image_size':200},{'representations':['fourier_logpolar']}):
            with self.assertRaises(ValueError):m.validate_config(dict(self.config,**change))
        with self.assertRaises(ValueError):a.validate_protocol(dict(self.config,epochs=149))

    def test_models_pair_weights_rng_and_downsampling_shapes(self):
        x=torch.randn(2,1,224,224)
        for backbone in a.BACKBONES:
            hashes=[];rngs=[];shapes=[];counts=[]
            for blur,circular in a.COMPONENTS:
                job=dict(backbone=backbone,blurpool=blur,circular=circular)
                torch.manual_seed(42);model=a.build_model(job,24)
                hashes.append(a.parameter_digest(model));rngs.append(torch.get_rng_state())
                counts.append(sum(p.numel() for p in model.parameters()))
                self.assertEqual(sum(isinstance(v,BlurPool2d) for v in model.modules()),4 if blur else 0)
                self.assertEqual(any(isinstance(v,CircularConv2d) for v in model.modules()),circular)
                model.eval()
                with torch.no_grad():
                    if backbone=='squeezenet1_1':
                        feature=model.features(x);shapes.append(feature.shape)
                    logits=model(x)
                self.assertEqual(logits.shape,(2,24));self.assertTrue(torch.isfinite(logits).all())
                model.train();loss=nn.functional.cross_entropy(model(x),torch.tensor([0,1]));loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertEqual(len(set(hashes)),1)
            self.assertTrue(all(torch.equal(rngs[0],r) for r in rngs))
            self.assertEqual(len(set(counts)),1)
            if shapes:self.assertEqual(set(shapes),{torch.Size([2,512,13,13])})
        # The no-component arm is exactly the stock one-channel, task-head model.
        torch.manual_seed(42);reference=squeezenet1_1(weights=None,num_classes=24)
        reference.features[0]=nn.Conv2d(1,64,3,stride=2)
        nn.init.kaiming_uniform_(reference.features[0].weight);nn.init.zeros_(reference.features[0].bias)
        torch.manual_seed(42);plain=a.build_model(dict(backbone='squeezenet1_1',blurpool=False,circular=False),24)
        self.assertEqual(m.model_digest(reference),m.model_digest(plain))
        with torch.no_grad():torch.testing.assert_close(reference.eval()(x),plain.eval()(x),rtol=0,atol=0)

    def test_circular_wrapper_and_convergence_flags(self):
        torch.manual_seed(42);model=a.build_model(dict(backbone='squeezenet1_1',blurpool=False,circular=True),24)
        conv=model.features[3].expand3x3
        x=torch.randn(2,16,14,14)
        torch.testing.assert_close(conv(torch.roll(x,3,2)),torch.roll(conv(x),3,2),rtol=0,atol=0)
        self.assertEqual(model.features[0].padding,(0,0))
        self.assertEqual(model.features[2].padding,0)
        history=[dict(train_loss=.2,train_accuracy=.9,eval_train_loss=.01,eval_train_accuracy=1.) for _ in range(150)]
        self.assertFalse(a.convergence_metrics(history)['review_needed'])
        history[-1]['eval_train_accuracy']=.5
        self.assertTrue(a.convergence_metrics(history)['low_training_fit_flag'])
        for i,h in enumerate(history):h['eval_train_loss']=1.-i*.005
        self.assertTrue(a.convergence_metrics(history)['still_improving_loss_flag'])
        history[-1]['eval_train_loss']=float('nan')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):a.convergence_metrics(history)

    def test_24_fit_synthetic_transfer_analysis_resume_and_slurm(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data')
            config=dict(self.config,epochs=2,batch_size=8,rotation_degrees=[0,90],translations=[[0,0]],exact_roll_bins=[0,1,56])
            m.write_json(root/'config.json',config)
            protocol,manifest,jobs=m.prepare(root,'ablation_smoke',root/'data',root/'config.json',smoke=True)
            self.assertIn('INCLUDING stem',protocol['blurpool'])
            for job in jobs:m.run(root,'ablation_smoke',job['index'],root/'data','cpu')
            _,_,runs=load_study(root/'results/ablation_smoke')
            self.assertEqual(len(runs),24)
            # Dropout RNG and loader state must survive a real checkpoint resume.
            m.prepare(root,'recovery',root/'data',root/'config.json',smoke=True)
            real_save=m.save_checkpoint
            def interrupt(path,state):
                real_save(path,state)
                raise RuntimeError('simulated interruption')
            with patch.object(m,'save_checkpoint',side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                    m.run(root,'recovery',7,root/'data','cpu')
            m.run(root,'recovery',7,root/'data','cpu',resume=True)
            recovered=m.read_json(root/'results/recovery'/jobs[7]['run_id']/'metadata.json')
            self.assertEqual(recovered['final_state_sha256'],runs[7]['metadata']['final_state_sha256'])
            archive=root/'compact.tar.gz';transfer.pack(root,'ablation_smoke',archive)
            transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            destination=analyze(root/'mac/results/ablation_smoke')
            self.assertIn('SYNTHETIC SMOKE',(destination/'SUMMARY.md').read_text())
            with (destination/'convergence.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),24)
            with (destination/'paired_effects.csv').open() as f:effects=list(csv.DictReader(f))
            self.assertEqual(len(effects),126)
            self.assertEqual(len(list((destination/'figures').glob('*.png'))),6)
            self.assertEqual(len(list((destination/'figures').glob('*.pdf'))),6)
            with self.assertRaises(FileExistsError):analyze(root/'mac/results/ablation_smoke')
            # Corrupt pairing metadata while preserving artifact hash: pairing validator must reject it.
            directory=root/'mac/results/ablation_smoke'/jobs[1]['run_id']
            meta=m.read_json(directory/'metadata.json');meta['initial_parameters_sha256']='wrong'
            m.write_json(directory/'metadata.json',meta)
            complete=m.read_json(directory/'complete.json');complete['artifacts']['metadata.json']=m.digest((directory/'metadata.json').read_bytes())
            m.write_json(directory/'complete.json',complete)
            with self.assertRaisesRegex(ValueError,'identical initialization'):load_study(root/'mac/results/ablation_smoke')
            # Wrapper derives the whole 24-task array from the manifest; no real scheduler.
            import os,shutil
            project=root/'submit';(project/'runs/ablation_smoke').mkdir(parents=True);(project/'slurm').mkdir()
            shutil.copy2(m.REPO/'slurm/submit_matched.sh',project/'slurm/submit_matched.sh')
            m.write_json(project/'runs/ablation_smoke/jobs.json',jobs)
            env=dict(os.environ,LP_MAX_PARALLEL='24')
            result=subprocess.run(['bash',str(project/'slurm/submit_matched.sh'),'ablation_smoke',str(root/'data'),'--dry-run'],capture_output=True,text=True,env=env)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('0-23%24',result.stdout)


if __name__=='__main__':unittest.main()
