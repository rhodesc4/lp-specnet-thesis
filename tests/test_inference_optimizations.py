from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, inference_timing as t, inference_optimizations as o, training_check as c
from lpspecnet.matched_analysis import load_study, analyze
from test_matched import fixture, transfer


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_rewrites_preserve_boundaries_and_nontrivial_bn(self):
        torch.manual_seed(17)
        from lpspecnet.models.lpspecnet import CircularConv2d
        for k in (3,5):
            for stride in (1,2):
                conv=CircularConv2d(2,3,k,stride).eval()
                from copy import deepcopy
                rewrite=o.AngularPadConv(deepcopy(conv))
                for shape in ((1,2,17,20),(2,2,20,17)):
                    x=torch.randn(shape);x[:,:,0,:]+=7;x[:,:,:,-1]-=5
                    torch.testing.assert_close(conv(x),rewrite(x),atol=1e-6,rtol=1e-5)
        with self.assertRaisesRegex(ValueError,'angular wrap'):
            o.AngularPadConv(CircularConv2d(1,2,wrap_r=True).eval())
        for backbone in o.VARIANTS:
            job=dict(backbone=backbone,circular=True,blurpool=False)
            model=m.build_job_model(job,3).eval()
            for mod in model.modules():
                if isinstance(mod,torch.nn.BatchNorm2d):
                    with torch.no_grad():
                        mod.running_mean.normal_(0,.2);mod.running_var.uniform_(.5,1.5)
                        mod.weight.uniform_(.5,1.5);mod.bias.normal_(0,.1)
            before=m.model_digest(model)
            for variant in o.VARIANTS[backbone]:
                changed,counts=o.optimize(model,variant)
                self.assertEqual(counts['bn_folded'],10 if variant in ('bn_fold','combined') else 0)
                self.assertEqual(counts['padding_rewritten'],(10 if backbone=='lpspecnet' else 8) if variant in ('radial_padding','combined') else 0)
                with torch.inference_mode():
                    for batch in (1,2):
                        x=torch.randn(batch,1,224,224)
                        torch.testing.assert_close(changed(x),model(x),rtol=1e-4,atol=1e-5)
                self.assertEqual(m.model_digest(model),before)
            with self.assertRaisesRegex(ValueError,'eval mode'):o.optimize(model.train(),'combined')
        cfg={'rtol':1e-3,'atol':1e-4};expected=np.array([[1.,1.00001],[.2,.8]])
        actual=expected.copy();actual[0,0]+=2e-5
        report=o.compare(actual,expected,np.array([0,1]),cfg)
        self.assertEqual(report['logits_outside_tolerance'],0)
        self.assertEqual(report['prediction_disagreements'],1);self.assertFalse(report['eligible'])

    def test_frozen_end_to_end_transfer_analysis_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            cfg=m.read_json(m.REPO/'configs/matched_outex_training_check.json')
            cfg.update(epochs=1,batch_size=2,rotation_degrees=[0,90],translations=[[0,0],[1,0]],exact_roll_bins=[0,1])
            m.write_json(root/'config.json',cfg)
            _,_,jobs=m.prepare(root,'source',root/'data',root/'config.json',True)
            for job in jobs[:6]:m.run(root,'source',job['index'],root/'data','cpu')
            c.select(root,'source')
            for job in jobs[6:]:m.run(root,'source',job['index'],root/'data','cpu')
            before={str(p):m.digest(p.read_bytes()) for p in (root/'runs/source').rglob('*.pt')}
            with self.assertRaisesRegex(ValueError,'24|outex_squeezenet'):t.prepare(root,'wrong_source','source',True)
            with self.assertRaisesRegex(ValueError,'Smoke'):t.prepare(root,'wrong_label','source',optimize=True)
            t.prepare(root,'optimized','source',True,optimize=True)
            with patch.object(m,'build_job_model',side_effect=AssertionError('Must use frozen source')):
                t.run(root,'optimized',root/'data','cpu')
            _,_,runs=load_study(root/'results/optimized')
            self.assertEqual(len(runs[0]['timings']),6*4*2)
            parity=m.read_json(root/'results/optimized/benchmark/parity.json')
            self.assertTrue(all(parity['eligible'].values()))
            self.assertEqual(len(parity['conditions']),6*(1+4+2+1))
            self.assertEqual(len(parity['timing_probe_checks']),6)
            from copy import deepcopy
            protocol=m.read_json(root/'results/optimized/provenance/protocol.json')
            reference=m.read_json(root/'results/optimized/provenance/reference.json')
            manifest=m.read_json(root/'results/optimized/provenance/manifest.json')
            incomplete=deepcopy(parity);incomplete['conditions'].pop()
            with self.assertRaisesRegex(ValueError,'grid incomplete'):o.validate_report(incomplete,protocol,reference,manifest)
            failed=deepcopy(parity);check=failed['timing_probe_checks'][0]
            check.update(prediction_disagreements=1,eligible=False)
            with self.assertRaisesRegex(ValueError,'Overall parity'):o.validate_report(failed,protocol,reference,manifest)
            failed['eligible'][check['execution_id']]=False
            o.validate_report(failed,protocol,reference,manifest)

            self.assertEqual(before,{str(p):m.digest(p.read_bytes()) for p in (root/'runs/source').rglob('*.pt')})
            with self.assertRaises(FileExistsError):t.run(root,'optimized',root/'data','cpu')
            archive=root/'optimized.tar.gz';transfer.pack(root,'optimized',archive)
            transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            output=analyze(root/'mac/results/optimized')
            for name in ('latency_summary.csv','equivalence.csv','paired_speedups.csv','figures/latency.png','figures/latency.pdf'):
                self.assertTrue((output/name).is_file(),name)
            self.assertIn('PARITY', (output/'SUMMARY.md').read_text().upper())
            with self.assertRaisesRegex(ValueError,'do not contain'):transfer.pack(root,'optimized',root/'full.tar.gz',include_checkpoints=True)
            report=root/'mac/results/optimized/benchmark/parity.json';report.write_text('{}')
            with self.assertRaisesRegex(ValueError,'checksum'):load_study(root/'mac/results/optimized')


if __name__=='__main__':unittest.main()
