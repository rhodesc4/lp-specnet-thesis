from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m, inference_timing as t
from lpspecnet.matched_analysis import analyze, load_study
from test_matched import fixture, transfer


class InferenceTimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_timing_frozen_checkpoints_transfer_and_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fixture(root/'data')
            config=m.read_json(m.REPO/'configs/matched_outex_squeezenet_224.json')
            config.update(epochs=1,batch_size=8,rotation_degrees=[0],translations=[[0,0]],exact_roll_bins=[0])
            m.write_json(root/'config.json',config)
            _,_,jobs=m.prepare(root,'source',root/'data',root/'config.json',True)
            for job in jobs:m.run(root,'source',job['index'],root/'data','cpu')
            with self.assertRaisesRegex(ValueError,'Smoke'):t.prepare(root,'wrong_label','source')
            checkpoint=root/'runs/source'/jobs[0]['run_id']/'last.pt';original=checkpoint.read_bytes();checkpoint.write_bytes(b'broken')
            with self.assertRaisesRegex(ValueError,'checkpoint'):t.prepare(root,'bad','source',True)
            checkpoint.write_bytes(original)
            t.prepare(root,'timing','source',True)
            # The worker must use the archived code in its own process, not this patched builder.
            with patch.object(m,'build_job_model',side_effect=AssertionError('Current builder was used')):
                t.run(root,'timing',root/'data','cpu')
            p,_,runs=load_study(root/'results/timing')
            self.assertEqual(len(runs[0]['timings']),8*4*2)
            self.assertEqual(runs[0]['metadata']['runtime']['cpu_threads'],1)
            self.assertEqual(checkpoint.read_bytes(),original)
            with self.assertRaises(FileExistsError):t.run(root,'timing',root/'data','cpu')
            archive=root/'timing.tar.gz';transfer.pack(root,'timing',archive);transfer.import_study(root/'mac',archive)
            self.assertFalse(list((root/'mac').rglob('*.pt')))
            output=analyze(root/'mac/results/timing')
            self.assertTrue((output/'figures/latency.png').exists())
            self.assertIn('SYNTHETIC SMOKE',(output/'SUMMARY.md').read_text())
            with self.assertRaisesRegex(ValueError,'do not contain'):transfer.pack(root,'timing',root/'full.tar.gz',include_checkpoints=True)
            path=root/'mac/results/timing/benchmark/timings.csv';path.write_text(path.read_text()+'bad\n')
            with self.assertRaisesRegex(ValueError,'checksum'):load_study(root/'mac/results/timing')

    def test_measurement_and_profile(self):
        calls=[]
        values=t.measure(lambda i:calls.append(i),torch.device('cpu'),2,3)
        self.assertEqual(len(calls),5);self.assertEqual(len(values),3);self.assertTrue(all(v>0 for v in values))
        from lpspecnet.models.lpspecnet import BlurPool2d
        model=torch.nn.Sequential(torch.nn.Conv2d(1,2,3,padding=1),BlurPool2d(2)).eval();x=torch.randn(1,1,16,16)
        before=m.model_digest(model)
        with torch.inference_mode():profile=t.profile_pipeline(model,lambda i:model(x),torch.device('cpu'))
        self.assertIn('component::BlurPool2d',{r['operator'] for r in profile})
        self.assertEqual(m.model_digest(model),before)
        self.assertFalse(model[1]._forward_hooks)


if __name__=='__main__':unittest.main()
