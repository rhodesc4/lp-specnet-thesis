import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from lpspecnet import matched as m
from lpspecnet import polar_control as p
from lpspecnet.matched_analysis import analyze, load_study
from test_matched import fixture, smoke_config, transfer


class PolarControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_sampling_and_model(self):
        for n in (32,200):
            geometry=p.sampling_geometry(n)
            log=np.array(geometry['radii_pixels']['spatial_logpolar'])
            linear=np.array(geometry['radii_pixels']['spatial_linearpolar'])
            np.testing.assert_allclose(linear[[0,-1]],log[[0,-1]])
            np.testing.assert_allclose(np.diff(linear),np.diff(linear)[0])
            self.assertLess(log[n//2],linear[n//2])
            yy,xx=np.mgrid[:n,:n];image=(xx+2*yy).astype(np.float32)
            actual=m.represent(image,'spatial_linearpolar')
            expected=m.cv2.warpPolar(image,(n,n),((n-1)/2,(n-1)/2),p.linear_radius(n),m.cv2.INTER_LINEAR)
            np.testing.assert_array_equal(actual,m._normalize(expected))
        torch.manual_seed(42);a=m.build_model('spatial_logpolar',2)
        torch.manual_seed(42);b=m.build_model('spatial_linearpolar',2)
        self.assertEqual(str(a),str(b));self.assertEqual(m.model_digest(a),m.model_digest(b))

    def test_reference_reuse_and_compact_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);fixture(root/'data');cfg=smoke_config(root/'cfg.json')
            cfg.update(representations=['spatial_logpolar','fourier_logpolar'],epochs=1)
            m.write_json(root/'cfg.json',cfg)
            _,_,jobs=m.prepare(root,'reference',root/'data',root/'cfg.json',smoke=True)
            for job in jobs:m.run(root,'reference',job['index'],root/'data','cpu')
            cfg['representations']=['spatial_linearpolar'];m.write_json(root/'cfg.json',cfg)
            reference=root/'results/reference'
            # Reject a changed recipe before creating any control directories.
            bad=dict(cfg,epochs=2);m.write_json(root/'bad.json',bad)
            with self.assertRaisesRegex(ValueError,'settings differ'):
                p.prepare(root,'bad',root/'data',root/'bad.json','reference',True)
            self.assertFalse((root/'runs/bad').exists())
            with patch.object(m,'REPO',root):
                with self.assertRaises((ValueError,FileNotFoundError)):p.compatible_source(reference)
            protocol=p.prepare(root,'linear',root/'data',root/'cfg.json','reference',True)
            jobs=m.read_json(root/'runs/linear/jobs.json')
            self.assertEqual([j['representation'] for j in jobs],['spatial_linearpolar'])
            m.run(root,'linear',0,root/'data','cpu')
            _,manifest,runs=load_study(root/'results/linear')
            self.assertIn('exact_roll',runs[0]['suites'])
            with self.assertRaisesRegex(ValueError,'reference'):
                analyze(root/'results/linear')
            changed=copy.deepcopy(runs);changed[0]['metadata']['runtime']['torch']='different'
            with self.assertRaisesRegex(ValueError,'software/device'):
                p.comparison_runs(protocol,manifest,changed,reference)
            changed=copy.deepcopy(protocol);changed['polar_control']['reference']['protocol_sha256']='bad'
            with self.assertRaisesRegex(ValueError,'contract'):
                p.comparison_runs(changed,manifest,runs,reference)
            destination=analyze(root/'results/linear','v1',reference)
            self.assertEqual(len(list((destination/'figures').glob('*.png'))),8)
            pair=m.read_json(destination/'paired_comparison.json')
            self.assertIn('mean_logpolar_minus_linearpolar_pp',pair[0])
            _,_,ref_runs=load_study(reference)
            expected=100*(ref_runs[0]['suites']['physical']['balanced'][0]-runs[0]['suites']['physical']['balanced'][0])
            self.assertAlmostEqual(pair[0]['mean_logpolar_minus_linearpolar_pp'],expected)
            self.assertIn('spatial linear-polar',(destination/'SUMMARY.md').read_text())
            for study in ('reference','linear'):
                archive=root/f'{study}.tar.gz';transfer.pack(root,study,archive)
                transfer.import_study(root/'imported',archive)
            imported=root/'imported/results'
            rp,_,rr=load_study(imported/'reference')
            self.assertEqual(p.reference_identity(rp,rr),protocol['polar_control']['reference'])
            lp,lm,lr=load_study(imported/'linear')
            self.assertEqual(len(p.comparison_runs(lp,lm,lr,imported/'reference')),2)
            self.assertFalse(list((root/'imported').rglob('*.pt')))


if __name__=='__main__':unittest.main()
