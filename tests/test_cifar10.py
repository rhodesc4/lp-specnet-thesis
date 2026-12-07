from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from lpspecnet import matched as m, native_data as d, native_representations as n, eurosat as e, cifar10 as c
from lpspecnet.models.lpspecnet import BlurPool2d
from lpspecnet.matched_analysis import load_study, analyze
from test_matched import transfer
from test_native_representations import toy_model


def fixture(root):
    root.mkdir(parents=True)
    rng = np.random.default_rng(218)
    for name in c.BATCHES:
        rows = rng.integers(0, 256, (10,3073), dtype=np.uint8)
        rows[:,0] = np.arange(10)
        (root/name).write_bytes(rows.tobytes())
    (root/'batches.meta.txt').write_text('\n'.join(c.CLASSES)+'\n\n')
    (root/'readme.html').write_text('Synthetic test fixture only')


def config(smoke=False):
    cfg=m.read_json(m.REPO/'configs/native_cifar10_32.json')
    if smoke: cfg.update(epochs=2,batch_size=2,rotation_degrees=[0,90])
    return cfg


class CIFAR10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_budget_split_source_and_decode(self):
        cfg=config();d.validate_config(cfg);jobs=d.study_jobs(cfg)
        self.assertEqual(len(jobs),72);self.assertEqual(len({j['run_id'] for j in jobs}),72)
        self.assertTrue(all(not j['circular'] and not j['blurpool'] for j in jobs[:54]))
        self.assertTrue(all(j['circular'] and j['blurpool'] and j['representation'] in e.REPS for j in jobs[54:]))
        self.assertEqual({j['partition'] for j in jobs},{c.SPLIT})
        for seed in cfg['seeds']:
            for backbone in cfg['backbones']:
                self.assertEqual(sum(j['seed']==seed and j['backbone']==backbone for j in jobs),8)
        with self.assertRaises(ValueError): d.validate_config(dict(cfg,image_size=64))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'data';fixture(root);manifest=d.inspect_data(root,config(True),True)
            part=manifest['partitions'][c.SPLIT]
            self.assertEqual([len(part[s]) for s in ('train','val','test')],[40,10,10])
            self.assertTrue(all(i.startswith('test_batch.bin/') for i in part['test']))
            self.assertEqual(c.partitions(list(reversed(manifest['records'])),True),manifest['partitions'])
            record=manifest['records'][0];raw=np.frombuffer((root/c.BATCHES[0]).read_bytes(),dtype=np.uint8).reshape(-1,3073)
            np.testing.assert_array_equal(d.load_image(root,record,config(True)),raw[0,1:].reshape(3,32,32).transpose(1,2,0))
            d.verify_data(root,manifest)
            with self.assertRaisesRegex(ValueError,'source bytes'):d.inspect_data(root,cfg)
            altered=deepcopy(manifest);altered['partitions'][c.SPLIT]['val'][0]=part['test'][0]
            with self.assertRaises(ValueError):c.validate_manifest(altered,True)
            # Label corruption is rejected even in a synthetic fixture.
            content=bytearray((root/c.BATCHES[0]).read_bytes());content[0]=10;(root/c.BATCHES[0]).write_bytes(content)
            with self.assertRaisesRegex(ValueError,'source bytes'):d.verify_data(root,manifest)
            with self.assertRaisesRegex(ValueError,'class index'):d.inspect_data(root,config(True),True)
            (root/c.BATCHES[0]).write_bytes(b'broken');c.batch.cache_clear()
            with self.assertRaisesRegex(ValueError,'3073'):c.batch(str(root/c.BATCHES[0]))

    def test_actual_geometry_and_singleton_blur(self):
        for circular in (False,True):
            blur=BlurPool2d(2,circular=circular)
            x=torch.randn(2,2,7,9,requires_grad=True)
            expected=F.conv2d(F.pad(F.pad(x,(0,0,1,1),mode='circular' if circular else 'reflect'),(1,1,0,0),mode='reflect'),blur.filt,stride=2,groups=2)
            torch.testing.assert_close(blur(x),expected,rtol=0,atol=0)
            for height,width in ((1,1),(1,7),(7,1)):
                value=torch.ones(2,2,height,width,requires_grad=True)
                out=blur(value);torch.testing.assert_close(out,torch.ones_like(out));out.sum().backward()
                self.assertTrue(torch.isfinite(value.grad).all())
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'data';fixture(root);cfg=config(True);manifest=d.inspect_data(root,cfg,True)
            report=e.preflight(root,manifest,cfg)
            self.assertEqual(len(report['paired_initializations']),9)
            self.assertTrue(all(shape==[3,32,32] for shape in report['representation_shapes'].values()))
            for on in (0,1):
                suffix='.conv' if on else ''
                trace=report['feature_map_shapes'][f'lpspecnet/components-{on}']
                self.assertEqual(trace['cnn.stage3.1.pool' if on else 'cnn.stage3.1.conv'],[2,2])
                self.assertEqual(report['feature_map_shapes'][f'squeezenet1_1/components-{on}']['classifier.1'],[1,1])
                self.assertEqual(report['feature_map_shapes'][f'resnet18/components-{on}']['layer4.1.conv2'+suffix],[1,1])

    def test_completed_study_transfer_and_both_analysis_sections(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');m.write_json(root/'config.json',config(True))
            with patch.object(n,'build_model',side_effect=toy_model):
                _,_,jobs=n.prepare(root,'smoke',root/'data',root/'config.json',True)
                for job in jobs:n.run(root,'smoke',job['index'],root/'data','cpu')
            protocol,manifest,runs=load_study(root/'results/smoke')
            self.assertEqual(len(runs),72)
            self.assertTrue(all('val_balanced_accuracy' in r['history'][0] for r in runs))
            archive=root/'compact.tar.gz';transfer.pack(root,'smoke',archive)
            restored=root/'restored';transfer.import_study(restored,archive)
            self.assertFalse(list(restored.rglob('*.pt')))
            output=analyze(restored/'results/smoke')
            for section in ('baseline','components'):
                self.assertTrue((output/section/'figures/accuracy_comparison.png').exists())
                self.assertTrue((output/section/'figures/convergence/resnet18__val_accuracy.png').exists())
                self.assertTrue((output/section/'convergence.csv').exists())
            import csv
            def rows(path):
                with path.open() as handle: return list(csv.DictReader(handle))
            baseline=rows(output/'baseline/aggregate_metrics.csv')
            self.assertEqual(len(baseline),72)
            self.assertTrue(all(r['n_groups']=='3' for r in baseline))
            self.assertTrue(all(r['n_splits']=='3' for r in rows(output/'components/aggregate_metrics.csv')))
            self.assertEqual(len(rows(output/'components/paired_component_differences.csv')),45)
            self.assertEqual(len(rows(output/'baseline/per_run_metrics.csv')),54)
            self.assertEqual(len(rows(output/'components/per_run_metrics.csv')),36)
            self.assertEqual(m.read_json(output/'analysis_manifest.json')['unique_fits'],72)
            import os, shutil
            if os.environ.get('LP_TEST_PREVIEW'):
                shutil.copytree(output,Path(os.environ['LP_TEST_PREVIEW']),dirs_exist_ok=True)
            with self.assertRaises(FileExistsError):analyze(restored/'results/smoke')
            path=restored/'results/smoke'/jobs[0]['run_id']/'physical.npz';path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'Corrupt'):load_study(restored/'results/smoke')


if __name__=='__main__':unittest.main()
