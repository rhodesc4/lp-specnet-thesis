import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from lpspecnet import matched as m, native_data as d, native_representations as n, uiuc_components as u
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from lpspecnet.squeezenet_ablation import parameter_digest
from lpspecnet.matched_analysis import load_study, analyze
from test_native_representations import fixture, toy_model
from test_matched import transfer


class UIUCComponentsTests(unittest.TestCase):
    dataset = 'uiuc'
    experiment = u.EXPERIMENT
    reference = u.REFERENCE
    groups = [str(s) for s in range(10)]
    channels = 1

    def make_fixture(self, root):
        fixture(root, self.dataset)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, smoke=False):
        cfg=m.read_json(m.REPO/f'configs/native_{self.dataset}_components_224.json')
        if smoke:cfg.update(epochs=2,image_size=32,batch_size=2,rotation_degrees=[0,90])
        return cfg

    def test_budget_and_config(self):
        cfg=self.config();d.validate_config(cfg)
        jobs=d.study_jobs(cfg)
        self.assertEqual(len(jobs),6*len(self.groups));self.assertEqual(len({j['run_id'] for j in jobs}),6*len(self.groups))
        self.assertTrue(all(j['circular'] and j['blurpool'] and j['channels']==self.channels for j in jobs))
        self.assertEqual({(j['backbone'],j['representation'],j['partition']) for j in jobs},
                         {(b,r,str(s)) for b in u.BACKBONES for r in u.REPS for s in self.groups})
        self.assertEqual(len(d.study_jobs(u.reference_config(cfg))),18*len(self.groups))
        for changed in (dict(cfg,epochs=150),dict(cfg,dataset='kth' if self.dataset=='uiuc' else 'uiuc'),dict(cfg,representations=['fourier_logpolar'])):
            with self.assertRaises(ValueError):d.validate_config(changed)

    def test_real_models_parameters_rng_shapes_and_gradients(self):
        for backbone,blur_count in [('lpspecnet',4),('squeezenet1_1',4),('resnet18',8)]:
            job=next(j for j in d.study_jobs(self.config()) if j['backbone']==backbone)
            bare={k:v for k,v in job.items() if k!='component_package'};bare.update(circular=False,blurpool=False)
            torch.manual_seed(42);off=n.build_model(bare,25);off_rng=torch.get_rng_state().clone()
            torch.manual_seed(42);on=n.build_model(job,25)
            self.assertTrue(torch.equal(off_rng,torch.get_rng_state()))
            self.assertEqual(parameter_digest(off),parameter_digest(on))
            self.assertEqual(sum(p.numel() for p in off.parameters()),sum(p.numel() for p in on.parameters()))
            self.assertEqual(sum(isinstance(x,BlurPool2d) for x in on.modules()),blur_count)
            self.assertTrue(any(isinstance(x,CircularConv2d) for x in on.modules()))
            self.assertTrue(all(x.wrap_theta and not x.wrap_r for x in on.modules() if isinstance(x,CircularConv2d)))
            self.assertTrue(all(x.circular and not x.circular_r for x in on.modules() if isinstance(x,BlurPool2d)))
            y=on(torch.randn(2,self.channels,64,64));self.assertEqual(tuple(y.shape),(2,25))
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in on.parameters() if p.grad is not None))
            on.eval();off.eval()
            with torch.no_grad():
                x=torch.randn(1,self.channels,224,224);self.assertEqual(tuple(on(x).shape),(1,25))
                if backbone=='resnet18':
                    sizes=[]
                    hooks=[layer.register_forward_hook(lambda module,inputs,out:sizes.append(tuple(out.shape[-2:]))) for layer in (on.layer1,on.layer2,on.layer3,on.layer4)]
                    output=on(x)
                    for hook in hooks:hook.remove()
                    self.assertEqual(sizes,[(56,56),(28,28),(14,14),(7,7)])
                    torch.testing.assert_close(output,on(torch.roll(x,32,dims=-2)),rtol=1e-5,atol=1e-5)

    def test_source_contract_rejects_numerical_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);provenance=root/'reference/provenance';provenance.mkdir(parents=True)
            import zipfile
            names=('src/lpspecnet/native_data.py','src/lpspecnet/native_representations.py')
            source={name:m.digest((m.REPO/name).read_bytes()) for name in names}
            m.write_json(provenance/'source_manifest.json',source)
            with zipfile.ZipFile(provenance/'source_snapshot.zip','w') as archive:
                for name in names:archive.write(m.REPO/name,name)
            for name in names:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((m.REPO/name).read_bytes())
            with patch.object(m,'REPO',root):
                u.compatible_source(root/'reference')
                path=root/names[0];text=path.read_text();path.write_text(text.replace('values = image','values = image * 2'))
                with self.assertRaisesRegex(ValueError,'numerical source'):u.compatible_source(root/'reference')
                path.write_text(text)
                path=root/names[1];text=path.read_text();path.write_text(text.replace('loss.backward()','loss.backward()\n        optimizer.zero_grad()'))
                with self.assertRaisesRegex(ValueError,'numerical source'):u.compatible_source(root/'reference')

    def test_frozen_controls_resume_transfer_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_fixture(root/'data')
            cfg=self.config(True);base=u.reference_config(cfg)
            m.write_json(root/'off.json',base);m.write_json(root/'on.json',cfg)
            with patch.object(n,'build_model',side_effect=toy_model):
                _,_,off_jobs=n.prepare(root,self.reference,root/'data',root/'off.json',True)
                for job in off_jobs:n.run(root,self.reference,job['index'],root/'data','cpu')
                protocol,manifest,jobs=n.prepare(root,self.experiment,root/'data',root/'on.json',True)
                save=m.save_checkpoint
                def interrupted(path,state):
                    save(path,state);raise RuntimeError('simulated interruption')
                with patch.object(m,'save_checkpoint',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'simulated'):
                    n.run(root,self.experiment,0,root/'data','cpu')
                n.run(root,self.experiment,0,root/'data','cpu',resume=True)
                for job in jobs[1:]:n.run(root,self.experiment,job['index'],root/'data','cpu')
            result=root/'results'/self.experiment
            _,_,runs=load_study(result);self.assertEqual(len(runs),6*len(self.groups))
            controls,_=u.references(root/'results',manifest,cfg,True)
            first=next(r for r in controls if r['job']['backbone']==jobs[0]['backbone'] and r['job']['representation']==jobs[0]['representation'] and r['job']['partition']==self.groups[0])
            self.assertEqual(first['metadata']['final_state_sha256'],runs[0]['metadata']['final_state_sha256'])
            altered=copy.deepcopy(runs[0]['metadata']);altered['parameters']+=1
            with self.assertRaisesRegex(ValueError,'initialization'):u.validate_metadata(protocol,altered)
            with self.assertRaisesRegex(ValueError,'recipe'):u.references(root/'results',manifest,dict(cfg,epochs=3),True)
            restored=root/'restored'
            for study in (self.reference,self.experiment):
                archive=root/(study+'.tar.gz');transfer.pack(root,study,archive);transfer.import_study(restored,archive)
            self.assertFalse(list(restored.rglob('*.pt')))
            output=analyze(restored/'results'/self.experiment)
            self.assertTrue((output/'figures/accuracy_comparison.png').exists())
            self.assertTrue((output/'figures/convergence/resnet18__eval_train_accuracy.png').exists())
            self.assertEqual((output/'figures/convergence/resnet18__val_accuracy.png').exists(), self.dataset in ('uiuc','dtd'))
            if self.dataset == 'dtd':
                self.assertIn('Official native (%)', (output/'SUMMARY.md').read_text())
                self.assertIn('duplicate-screened', (output/'SUMMARY.md').read_text())
                self.assertEqual(len(runs[0]['suites']['physical']['labels']), 6)
                self.assertEqual(len(runs[0]['suites']['official']['labels']), 8)
            import os, shutil
            if os.environ.get('LP_TEST_PREVIEW') and self.dataset=='kth':
                shutil.copytree(output,Path(os.environ['LP_TEST_PREVIEW']),dirs_exist_ok=True)
            import csv
            with (output/'paired_component_differences.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),15*len(self.groups))
            self.assertTrue(all(abs(float(row[k]))<1e-8 for row in rows for k in ('native_pp','worst_rotation_pp','mean_rotation_pp')))
            with self.assertRaises(FileExistsError):analyze(restored/'results'/self.experiment)
            ref=restored/'results'/self.reference/controls[0]['job']['run_id']/'history.csv'
            ref.write_text(ref.read_text()+'corrupt')
            with self.assertRaisesRegex(ValueError,'Corrupt'):analyze(restored/'results'/self.experiment,'v2')


if __name__=='__main__':unittest.main()
