import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch
from lpspecnet import matched as m, native_data as d, native_representations as n
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from lpspecnet.matched_analysis import load_study, analyze
from test_matched import transfer


def fixture(root, dataset):
    rng = np.random.default_rng(51)
    for c in range(2):
        folder = root/('images' if dataset == 'dtd' else '')/f'T{c+1:02d}'
        folder.mkdir(parents=True)
        for i in range(12):
            shape = (40, 48, 3) if dataset == 'dtd' else (40, 48)
            Image.fromarray(rng.integers(0, 256, shape, dtype=np.uint8)).save(folder/f'{i:02d}.png')
    if dataset == 'dtd':
        # A train/test identity collision and a within-test duplicate, with different names.
        folder = root/'images/T01'
        (folder/'08.png').write_bytes((folder/'00.png').read_bytes())
        (folder/'11.png').write_bytes((folder/'10.png').read_bytes())
        (root/'labels').mkdir()
        for split in range(1, 11):
            for name, start in [('train',0),('val',4),('test',8)]:
                (root/'labels'/f'{name}{split}.txt').write_text(''.join(f'T{c+1:02d}/{i:02d}.png\n' for c in range(2) for i in range(start,start+4)))


def toy_model(job, classes):
    return torch.nn.Sequential(torch.nn.Conv2d(job['channels'], 4, 3, padding=1), torch.nn.ReLU(),
                               torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Dropout(.2), torch.nn.Linear(4, classes))


class NativeRepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def config(self, dataset, smoke=False):
        cfg=m.read_json(m.REPO/f'configs/native_{dataset}_224.json')
        if smoke:cfg.update(epochs=2,image_size=32,batch_size=2,rotation_degrees=[0,90])
        return cfg

    def test_budget_partitions_and_original_gate(self):
        for ds,count,channels in [('uiuc',180,1),('dtd',180,3),('kth',72,3),('outex',18,1)]:
            cfg=self.config(ds);d.validate_config(cfg)
            jobs=d.study_jobs(cfg);self.assertEqual(len(jobs),count)
            self.assertEqual(len({j['run_id'] for j in jobs}),count)
            self.assertTrue(all(j['channels']==channels and not j['circular'] and not j['blurpool'] for j in jobs))
            with self.assertRaises(ValueError):d.validate_config(dict(cfg,epochs=150))
        for ds in ('uiuc','dtd'):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);fixture(root,ds);cfg=self.config(ds,True)
                manifest=d.inspect_data(root,cfg,True)
                self.assertEqual(len(manifest['partitions']),10)
                self.assertEqual(manifest,d.inspect_data(root,cfg,True))
                for part in manifest['partitions'].values():
                    self.assertFalse(set(part['train'])&set(part['test']))
                    if ds=='dtd':
                        self.assertEqual(len(part['primary_test']),6)
                        self.assertNotIn('images/T01/08.png',part['primary_test'])
                        self.assertNotIn('images/T01/11.png',part['primary_test'])
                with self.assertRaises(ValueError):d.inspect_data(root,self.config(ds))
                path=root/manifest['records'][0]['id'];path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'Image bytes'):d.verify_data(root,manifest)

    def test_rgb_geometry_normalization_and_legacy_parity(self):
        rng=np.random.default_rng(12);gray=rng.uniform(0,255,(32,32)).astype(np.float32)
        repeated=np.repeat(gray[:,:,None],3,axis=2)
        for rep in self.config('dtd')['representations']:
            np.testing.assert_array_equal(d.represent(gray,rep)[0],m.represent(gray,rep))
            rgb=d.represent(repeated,rep)
            self.assertEqual(rgb.shape,(3,32,32))
            np.testing.assert_allclose(rgb[0],m.represent(gray,rep),rtol=1e-6,atol=1e-6)
            np.testing.assert_array_equal(rgb[0],rgb[1])
        image=np.stack([np.full_like(gray,.5),gray,gray*.2],axis=2)
        # One shared intensity decision, FFT on H/W only, then one shared normalization.
        magnitude=np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image/255.,axes=(0,1)),axes=(0,1))))
        expected=(magnitude-magnitude.min())/(magnitude.max()-magnitude.min())
        np.testing.assert_allclose(d.represent(image,'fourier_cartesian'),expected.transpose(2,0,1),atol=1e-7)
        constant=np.broadcast_to(np.array([10.,128.,255.],np.float32),(32,32,3)).copy()
        result=d.represent(constant,'spatial_cartesian')
        np.testing.assert_allclose(result[:,0,0],[0,118/245,1],atol=1e-7)
        np.testing.assert_array_equal(d.represent(np.ones((32,32,3),np.float32),'spatial_cartesian'),0)

    def test_model_shapes_pairing_and_training_gradients(self):
        for channels in (1,3):
            for backbone in ('lpspecnet','squeezenet1_1','resnet18'):
                job=dict(backbone=backbone,channels=channels,circular=False,blurpool=False)
                torch.manual_seed(42);model=n.build_model(job,7)
                self.assertFalse(any(isinstance(x,(BlurPool2d,CircularConv2d)) for x in model.modules()))
                x=torch.randn(2,channels,32,32);y=model(x)
                self.assertEqual(tuple(y.shape),(2,7));y.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                torch.manual_seed(42);other=n.build_model(dict(job,representation='fourier_logpolar'),7)
                self.assertEqual(n.parameter_digest(model),n.parameter_digest(other))
                if channels==1 and backbone!='resnet18':
                    torch.manual_seed(42);legacy=m.build_job_model(job,7)
                    self.assertEqual(n.parameter_digest(other),n.parameter_digest(legacy))

    def test_resume_transfer_integrity_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data','dtd');cfg=self.config('dtd',True)
            m.write_json(root/'cfg.json',cfg)
            protocol,manifest,jobs=n.prepare(root,'smoke',root/'data',root/'cfg.json',True)
            n.prepare(root,'resume',root/'data',root/'cfg.json',True)
            save=m.save_checkpoint
            def interrupted(path,state):
                save(path,state);raise RuntimeError('simulated interruption')
            with patch.object(n,'build_model',side_effect=toy_model):
                with patch.object(m,'save_checkpoint',side_effect=interrupted),self.assertRaisesRegex(RuntimeError,'simulated'):
                    n.run(root,'resume',0,root/'data','cpu')
                n.run(root,'resume',0,root/'data','cpu',resume=True)
                for job in jobs:n.run(root,'smoke',job['index'],root/'data','cpu')
            first=m.read_json(root/'results/smoke'/jobs[0]['run_id']/'metadata.json')
            resumed=m.read_json(root/'results/resume'/jobs[0]['run_id']/'metadata.json')
            self.assertEqual(first['final_state_sha256'],resumed['final_state_sha256'])
            _,_,runs=load_study(root/'results/smoke');self.assertEqual(len(runs),180)
            self.assertTrue(all('val_balanced_accuracy' in run['history'][0] for run in runs))
            archive=root/'compact.tar.gz';transfer.pack(root,'smoke',archive)
            restored=root/'restored';transfer.import_study(restored,archive)
            result=restored/'results/smoke';_,_,loaded=load_study(result)
            self.assertEqual(len(loaded),180);self.assertFalse(list(restored.rglob('*.pt')))
            output=analyze(result)
            self.assertTrue((output/'figures/accuracy_comparison.png').exists())
            self.assertTrue((output/'figures/convergence/resnet18__val_accuracy.png').exists())
            with self.assertRaises(FileExistsError):analyze(result)
            target=result/jobs[0]['run_id']/'history.csv';target.write_text(target.read_text()+'bad')
            with self.assertRaisesRegex(ValueError,'Corrupt'):load_study(result)


if __name__=='__main__':unittest.main()
