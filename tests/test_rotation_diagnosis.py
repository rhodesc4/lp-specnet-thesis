import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from test_matched import fixture, smoke_config
from lpspecnet import matched as m
sys.path.insert(0,str(m.REPO/'tools'))
import diagnose_rotation as d
import analyze_rotation_diagnosis as analysis


class RotationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_render_geometry_and_signed_roll(self):
        base=d.render_gratings(200,0)
        np.testing.assert_allclose(d.render_gratings(200,90),np.rot90(base,axes=(1,2)),atol=2e-5)
        for angle in d.ANGLES:
            image=d.render_gratings(200,angle)
            self.assertTrue(np.isfinite(image).all())
            self.assertGreaterEqual(image.min(),0);self.assertLessEqual(image.max(),255)
        y,x=np.mgrid[:200,:200].astype(np.float32)
        image=x+2*y
        before=m.represent(image,'spatial_logpolar')
        after=m.represent(np.rot90(image).copy(),'spatial_logpolar')
        np.testing.assert_allclose(after,np.roll(before,-50,axis=0),atol=.001)

    def test_frozen_inference_analysis_and_tamper_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');config=smoke_config(root/'config.json')
            config.update(representations=['spatial_logpolar','fourier_logpolar'],rotation_degrees=d.ANGLES,epochs=1)
            m.write_json(root/'config.json',config)
            m.prepare(root,'smoke',root/'data',root/'config.json',smoke=True)
            for index in range(2):
                m.run(root,'smoke',index,root/'data','cpu')
                subprocess.run([sys.executable,str(m.REPO/'tools/diagnose_rotation.py'),'--root',str(root),
                                '--study','smoke','--data-root',str(root/'data'),'--job-index',str(index),
                                '--device','cpu'],check=True,env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            data=analysis.load(root/'results/smoke','rotation_v1')
            self.assertEqual(len(data),2)
            subprocess.run([sys.executable,str(m.REPO/'tools/analyze_rotation_diagnosis.py'),
                            '--results',str(root/'results/smoke'),'--check-only'],check=True)

            for row in data:
                self.assertEqual(row['heldout']['physical_vs_roll_rms'].shape,(5,4,7))
                np.testing.assert_array_equal(row['heldout']['physical_prediction'][0],row['heldout']['baseline_prediction'])
                self.assertEqual(row['synthetic']['image_border_rmse'][0].sum(),0)
                self.assertLess(row['synthetic']['image_interior_rmse'][2].max(),1e-4)
            analysis.analyze(root/'results/smoke','rotation_v1','v1')
            output=root/'results/smoke/diagnostics/rotation_v1/analysis/v1'
            self.assertEqual(len(list((output/'figures').glob('*.png'))),5)
            with self.assertRaises(FileExistsError):analysis.analyze(root/'results/smoke','rotation_v1','v1')
            if os.environ.get('LP_TEST_PREVIEW'):
                shutil.copytree(output,Path(os.environ['LP_TEST_PREVIEW']),dirs_exist_ok=True)
            run=data[0]['job']['run_id'];path=root/'results/smoke/diagnostics/rotation_v1'/run/'metadata.json'
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'Checksum'):analysis.load(root/'results/smoke','rotation_v1')
            checkpoint=root/'runs/smoke'/run/'last.pt';checkpoint.write_bytes(b'corrupt')
            process=subprocess.run([sys.executable,str(m.REPO/'tools/diagnose_rotation.py'),'--root',str(root),
                                    '--study','smoke','--data-root',str(root/'data'),'--job-index','0',
                                    '--diagnosis-id','corrupt','--device','cpu'],capture_output=True,text=True,
                                   env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            self.assertNotEqual(process.returncode,0)
            self.assertIn('Checkpoint hash mismatch',process.stderr)
            self.assertFalse((root/'results/smoke/diagnostics/corrupt'/run/'complete.json').exists())


if __name__=='__main__':unittest.main()
