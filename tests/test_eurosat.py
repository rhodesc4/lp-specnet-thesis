from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from lpspecnet import matched as m, native_data as d, native_representations as n, eurosat as e
from lpspecnet.matched_analysis import load_study, analyze
from test_matched import transfer
from test_native_representations import toy_model


def fixture(root):
    rng = np.random.default_rng(218)
    classes = sorted(m.read_json(m.REPO/'configs/native_dataset_sources.json')['eurosat']['class_counts'])
    for name in classes:
        folder=root/name;folder.mkdir(parents=True)
        for i in range(3):
            Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8)).save(folder/f'{name}_{i+1}.jpg')


def config(smoke=False):
    cfg=m.read_json(m.REPO/'configs/native_eurosat_64.json')
    if smoke:cfg.update(epochs=2,batch_size=2,rotation_degrees=[0,90])
    return cfg


class EuroSATTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_budget_split_checksums_and_rejection(self):
        cfg=config();d.validate_config(cfg);jobs=d.study_jobs(cfg)
        self.assertEqual(len(jobs),72);self.assertEqual(len({j['run_id'] for j in jobs}),72)
        self.assertTrue(all(not j['circular'] and not j['blurpool'] for j in jobs[:54]))
        self.assertTrue(all(j['circular'] and j['blurpool'] and j['representation'] in e.REPS for j in jobs[54:]))
        for seed in cfg['seeds']:
            for backbone in cfg['backbones']:
                subset=[j for j in jobs if j['seed']==seed and j['backbone']==backbone]
                self.assertEqual(len(subset),8)
        with self.assertRaises(ValueError):d.validate_config(dict(cfg,image_size=224))
        registry=m.read_json(m.REPO/'configs/native_dataset_sources.json')['eurosat']
        parts=e.published_partitions(registry)[e.SPLIT]
        self.assertEqual([len(parts[s]) for s in ('train','val','test')],[16200,5400,5400])
        self.assertEqual(len(set.union(*(set(parts[s]) for s in ('train','val','test')))),27000)
        wrong=dict(registry,split_sha256=dict(registry['split_sha256'],train='bad'))
        with self.assertRaisesRegex(ValueError,'checksum'):e.published_partitions(wrong)

    def test_native_decode_source_gate_and_actual_models(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root);cfg=config(True)
            manifest=d.inspect_data(root,cfg,True)
            record=manifest['records'][0]
            with Image.open(root/record['id']) as image:original=np.asarray(image,dtype=np.float32)
            np.testing.assert_array_equal(d.load_image(root,record,cfg),original)
            report=e.preflight(root,manifest,cfg)
            self.assertEqual(len(report['paired_initializations']),9)
            self.assertTrue(all(shape==[3,64,64] for shape in report['representation_shapes'].values()))
            with self.assertRaises(ValueError):d.inspect_data(root,config())
            path=root/record['id'];Image.new('RGB',(224,224)).save(path)
            with self.assertRaisesRegex(ValueError,'64x64'):d.inspect_data(root,cfg,True)
            with self.assertRaisesRegex(ValueError,'Image bytes'):d.verify_data(root,manifest)

    def test_completed_study_transfer_and_both_analysis_sections(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');cfg=config(True);m.write_json(root/'config.json',cfg)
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
            rows=lambda path:list(csv.DictReader(path.open()))
            baseline=rows(output/'baseline/aggregate_metrics.csv')
            self.assertEqual(len(baseline),72)
            self.assertTrue(all(r['n_groups']=='3' for r in baseline))
            components=rows(output/'components/aggregate_metrics.csv')
            self.assertTrue(all(r['n_splits']=='3' for r in components))
            self.assertEqual(len(rows(output/'components/paired_component_differences.csv')),45)
            self.assertEqual(len(rows(output/'baseline/per_run_metrics.csv')),54)
            self.assertEqual(len(rows(output/'components/per_run_metrics.csv')),36)
            self.assertEqual(m.read_json(output/'analysis_manifest.json')['unique_fits'],72)
            import os, shutil
            if os.environ.get('LP_TEST_PREVIEW'):
                shutil.copytree(output, Path(os.environ['LP_TEST_PREVIEW']), dirs_exist_ok=True)
            with self.assertRaises(FileExistsError):analyze(restored/'results/smoke')
            path=restored/'results/smoke'/jobs[0]['run_id']/'physical.npz';path.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'Corrupt'):load_study(restored/'results/smoke')


if __name__=='__main__': unittest.main()
