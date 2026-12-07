import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, kth_flp_components as f, representation_backbones as b
from lpspecnet.matched_analysis import load_study, analyze
from lpspecnet.models.lpspecnet import BlurPool2d, CircularConv2d
from lpspecnet.squeezenet_ablation import parameter_digest
from test_kth_polar import fixture
from test_matched import transfer


class KTHFLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_budget_architecture_and_interaction(self):
        cfg=m.read_json(m.REPO/'configs/matched_kth_flp_components_224.json')
        f.validate_protocol(cfg)
        jobs=m.study_jobs(cfg)
        self.assertEqual(len(jobs),4)
        self.assertEqual([j['fold'] for j in jobs],list('abcd'))
        self.assertTrue(all(j['circular'] and j['blurpool'] and j['backbone']=='lpspecnet' for j in jobs))
        torch.manual_seed(42);model=m.build_job_model(jobs[0],2)
        torch.manual_seed(42);bare=m.build_job_model(dict(jobs[0],circular=False,blurpool=False),2)
        self.assertEqual(parameter_digest(model),parameter_digest(bare))
        self.assertEqual(sum(isinstance(x,BlurPool2d) for x in model.modules()),4)
        self.assertTrue(any(isinstance(x,CircularConv2d) for x in model.modules()))
        logits=model(torch.randn(2,1,224,224));self.assertEqual(tuple(logits.shape),(2,2))
        logits.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        image=np.arange(224*224,dtype=np.float32).reshape(224,224)%255
        np.testing.assert_array_equal(m.represent(image,'spatial_linearpolar'),m.represent(image,'spatial_ordinarypolar'))
        for key,value in [('epochs',150),('representations',['fourier_ordinarypolar']),('seeds',[43]),('folds',['a']),('augmentation','rotation')]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                f.validate_protocol(dict(cfg,**{key:value}))
        metrics=[dict(representation=rep,components_on=on,fold='a',native=v,worst_rotation=v-.1,mean_rotation=v-.05)
                 for (rep,on),v in zip(f.CELLS,[.6,.7,.5,.8])]
        differences={x['contrast']:x for x in f.paired_differences(metrics,['a'])}
        self.assertAlmostEqual(differences['enhanced_FLP_minus_SP']['native_pp'],10)
        self.assertAlmostEqual(differences['package_interaction']['native_pp'],20)

    def test_exact_legacy_alias_migration_rejects_numerical_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); current=root/'checkout'; (current/'src/lpspecnet').mkdir(parents=True)
            path=current/'src/lpspecnet/matched.py'
            source=(m.REPO/'src/lpspecnet/matched.py').read_text()
            old=source.replace(', "spatial_ordinarypolar", "fourier_ordinarypolar")', ')', 1)
            start=old.index('    elif representation == "fourier_ordinarypolar":')
            end=old.index('    elif representation in {"spatial_linearpolar", "spatial_ordinarypolar"}:', start)
            old=old[:start]+old[end:]
            old=old.replace('representation in {"spatial_linearpolar", "spatial_ordinarypolar"}', 'representation == "spatial_linearpolar"')
            provenance=root/'reference/provenance';provenance.mkdir(parents=True)
            m.write_json(provenance/'source_manifest.json',{'src/lpspecnet/matched.py':m.digest(old.encode())})
            with zipfile.ZipFile(provenance/'source_snapshot.zip','w') as archive:
                archive.writestr('src/lpspecnet/matched.py',old)
            path.write_text(source)
            with patch.object(m,'REPO',current):
                with self.assertRaises(ValueError):b.compatible_source(root/'reference')
                b.compatible_source(root/'reference',allow_polar_alias=True)
                for altered in [source.replace('def represent(image, representation):','def represent(image, representation):\n    image = image + 1'),
                                source.replace('compute_fft_magnitude(image, window=False)','compute_fft_magnitude(image, window=True)')]:
                    path.write_text(altered)
                    with self.assertRaises(ValueError):b.compatible_source(root/'reference',allow_polar_alias=True)

    def test_end_to_end_frozen_references_transfer_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            # A small trainable model keeps the 64 reference-fixture fits cheap; real architecture is checked above.
            def tiny(job,classes):
                return torch.nn.Sequential(torch.nn.Conv2d(1,3,1),torch.nn.AdaptiveAvgPool2d(1),torch.nn.Flatten(),torch.nn.Linear(3,classes))
            with patch.object(m,'build_job_model',side_effect=tiny):
                studies=[('matched_kth_backbone_224.json','kth_backbone_224_v1'),
                         ('matched_kth_blurpool_224.json',f.ENHANCED),
                         ('matched_kth_representations_224.json','kth_representations_224_v1'),
                         ('matched_kth_lpspecnet_representations_224.json',f.BARE),
                         ('matched_kth_flp_components_224.json',f.EXPERIMENT)]
                for filename,study in studies:
                    cfg=m.read_json(m.REPO/'configs'/filename)
                    cfg.update(epochs=2,batch_size=4,rotation_degrees=[0,90])
                    m.write_json(root/'config.json',cfg)
                    protocol,manifest,jobs=m.prepare(root,study,root/'data',root/'config.json',True)
                    if study==f.EXPERIMENT:
                        self.assertEqual(len(jobs),4)
                        shutil.copytree(m.REPO/'slurm',root/'slurm')
                        dry=subprocess.run(['bash',str(root/'slurm/submit_matched.sh'),study,str(root/'data'),'--dry-run'],
                                           capture_output=True,text=True,env=dict(os.environ,LP_MAX_PARALLEL='4'))
                        self.assertEqual(dry.returncode,0,dry.stderr)
                        self.assertIn('--array=0-3%4',dry.stdout)
                        self.assertFalse((root/'runs'/study/'slurm').exists())
                    for job in jobs:m.run(root,study,job['index'],root/'data','cpu')
            result=root/'results'/f.EXPERIMENT
            protocol,manifest,runs=load_study(result)
            self.assertEqual(len(f.comparison_runs(result,protocol,manifest,runs)),16)
            for field,value in [('runtime',dict(protocol['component_references']['runtime'],torch='bad')),
                                ('initialization',dict(protocol['component_references']['initialization'],parameters=-1))]:
                bad=copy.deepcopy(protocol);bad['component_references'][field]=value
                with self.assertRaises(ValueError):f.validate_metadata(bad,runs[0]['metadata'])
            bad=copy.deepcopy(protocol);bad['component_references']['references'][f.BARE]['protocol_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'frozen component'):
                f.comparison_runs(result,bad,manifest,runs)
            with self.assertRaisesRegex(ValueError,'settings/datasets'):
                f.references(root/'results',dict(manifest,classes=['bad']),protocol['config'],True)
            current=root/'modified';shutil.copytree(m.REPO/'src',current/'src')
            shared=current/'src/lpspecnet/matched.py'
            shared.write_text(shared.read_text().replace('def represent(image, representation):',
                                                        'def represent(image, representation):\n    image = image + 1'))
            with patch.object(m,'REPO',current),self.assertRaisesRegex(ValueError,'Shared numerical source changed'):
                b.compatible_source(root/'results'/f.BARE)
            for study in (f.BARE,f.ENHANCED,f.EXPERIMENT):
                archive=root/f'{study}.tar.gz'
                transfer.pack(root,study,archive);transfer.import_study(root/'mac',archive)
            copied=root/'mac/results'/f.EXPERIMENT
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            output=analyze(copied)
            with (output/'convergence.csv').open() as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),16)
            self.assertEqual(sum(x['reused_control']=='False' for x in rows),4)
            self.assertEqual(len(list((output/'figures').glob('*.png'))),7)
            with (output/'per_run_metrics.csv').open() as stream:metrics=list(csv.DictReader(stream))
            for row in metrics:
                row['components_on']=row['components_on']=='True'
                for key in ('native','worst_rotation','mean_rotation'):row[key]=float(row[key])
            expected=f.paired_differences(metrics,list('abcd'))
            with (output/'paired_differences.csv').open() as stream:actual=list(csv.DictReader(stream))
            for a,e in zip(actual,expected):
                for key in ('native_pp','worst_rotation_pp','mean_rotation_pp'):self.assertAlmostEqual(float(a[key]),e[key])
            with self.assertRaises(FileExistsError):analyze(copied)
            if os.environ.get('LP_FLP_PREVIEW'):
                shutil.copytree(output,Path(os.environ['LP_FLP_PREVIEW']),dirs_exist_ok=True)


if __name__=='__main__':unittest.main()
