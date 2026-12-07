import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from lpspecnet import matched as m, representation_comparison as r
from lpspecnet.features.logpolar import compute_fft_magnitude, _normalize
from lpspecnet.polar_control import linear_radius, sampling_geometry
from lpspecnet.matched_analysis import analyze, load_study
from test_matched import fixture as outex_fixture, transfer
from test_kth_polar import fixture as kth_fixture


class RepresentationComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_registered_budgets_architecture_and_recipe(self):
        from lpspecnet.matched_analysis import COLORS, LABELS
        self.assertTrue(set(r.REPRESENTATIONS) <= set(COLORS))
        self.assertIn("ordinary polar", LABELS["fourier_ordinarypolar"])
        for dataset, count in [('outex', 18), ('kth', 24)]:
            cfg = m.read_json(m.REPO/f'configs/matched_{dataset}_representations_224.json')
            r.validate_protocol(cfg)
            jobs = m.study_jobs(cfg)
            self.assertEqual(len(jobs), count)
            self.assertEqual(len({j['run_id'] for j in jobs}), count)
            self.assertTrue(all(j['backbone']=='squeezenet1_1' and not j['circular'] and not j['blurpool'] for j in jobs))
            self.assertEqual([j['representation'] for j in jobs[:6]], list(r.REPRESENTATIONS))
            for key, value in [('epochs', 150), ('learning_rate', .0003), ('image_size', 200),
                               ('representations', list(r.REPRESENTATIONS[:-1])), ('augmentation', 'rotation')]:
                with self.subTest(dataset=dataset, key=key), self.assertRaises(ValueError):
                    r.validate_protocol(dict(cfg, **{key: value}))
        hashes = []
        for job in jobs[:6]:
            torch.manual_seed(42); model = m.build_job_model(job, 11)
            hashes.append(m.model_digest(model))
            self.assertEqual(tuple(model(torch.randn(2, 1, 224, 224)).shape), (2, 11))
        self.assertEqual(len(set(hashes)), 1)

    def test_representations_geometry_and_information(self):
        n = 224
        image = np.random.default_rng(31).integers(0, 256, (n,n)).astype(np.float32)
        outputs = {rep: m.represent(image, rep) for rep in r.REPRESENTATIONS}
        self.assertEqual(len({m.digest(x.tobytes()) for x in outputs.values()}), 6)
        for rep, x in outputs.items():
            self.assertEqual(x.shape, (n,n)); self.assertEqual(x.dtype, np.float32)
            self.assertTrue(x.flags.c_contiguous and np.isfinite(x).all())
            self.assertGreaterEqual(x.min(), 0); self.assertLessEqual(x.max(), 1)
            np.testing.assert_array_equal(x, m.represent(image, rep))
            self.assertTrue(np.isfinite(m.represent(np.zeros_like(image), rep)).all())
        np.testing.assert_array_equal(outputs['spatial_ordinarypolar'], m.represent(image, 'spatial_linearpolar'))
        mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image/255.))))
        np.testing.assert_allclose(compute_fft_magnitude(image), mag, rtol=1e-6, atol=1e-6)
        for domain, source, center in [('spatial', image, ((n-1)/2,)*2), ('fourier', mag, (n//2,)*2)]:
            for coords, flag, radius in [('ordinarypolar', cv2.WARP_POLAR_LINEAR, linear_radius(n)),
                                         ('logpolar', cv2.WARP_POLAR_LOG, n//2)]:
                expected = _normalize(cv2.warpPolar(source, (n,n), center, radius, flag+cv2.INTER_LINEAR))
                np.testing.assert_allclose(outputs[f'{domain}_{coords}'], expected, atol=1e-6)
        radii = sampling_geometry(n)['radii_pixels']
        self.assertAlmostEqual(radii['spatial_linearpolar'][-1], radii['spatial_logpolar'][-1])
        # Translation changes spatial inputs but not Fourier magnitude under periodic shifting.
        shifted = np.roll(image, 7, axis=1)
        for rep in r.REPRESENTATIONS:
            other = m.represent(shifted, rep)
            if rep.startswith('fourier'):
                np.testing.assert_allclose(other, outputs[rep], atol=1e-6)
            else:
                self.assertGreater(np.linalg.norm(other-outputs[rep]), 1)

    def test_both_studies_end_to_end_transfer_convergence_and_pairing(self):
        for dataset, fixture, count in [('outex', outex_fixture, 18), ('kth', kth_fixture, 24)]:
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); fixture(root/'data')
                cfg = m.read_json(m.REPO/f'configs/matched_{dataset}_representations_224.json')
                cfg.update(epochs=2, batch_size=4, rotation_degrees=[0,90])
                m.write_json(root/'config.json', cfg)
                study = f'{dataset}_representations_smoke'
                protocol, manifest, jobs = m.prepare(root, study, root/'data', root/'config.json', True)
                self.assertEqual(protocol['augmentation'], 'none')
                shutil.copytree(m.REPO/'slurm', root/'slurm')
                dry = subprocess.run(['bash', str(root/'slurm/submit_matched.sh'), study, str(root/'data'), '--dry-run'],
                                     capture_output=True, text=True, env=dict(os.environ, LP_MAX_PARALLEL=str(count)))
                self.assertEqual(dry.returncode, 0, dry.stderr)
                self.assertIn(f'--array=0-{count-1}%{count}', dry.stdout)
                real_save = m.save_checkpoint
                def interrupted(path, state):
                    real_save(path, state); raise RuntimeError('test interruption')
                with patch.object(m, 'save_checkpoint', side_effect=interrupted), self.assertRaisesRegex(RuntimeError, 'test interruption'):
                    m.run(root, study, 0, root/'data', 'cpu')
                m.run(root, study, 0, root/'data', 'cpu', resume=True)
                for job in jobs[1:]:
                    m.run(root, study, job['index'], root/'data', 'cpu')
                result = root/'results'/study
                _, _, runs = load_study(result)
                self.assertEqual(len(runs), count)
                self.assertEqual(len({x['metadata']['parameters'] for x in runs}), 1)
                for g in {r.group(j) for j in jobs}:
                    ids = []
                    for run in runs:
                        if r.group(run['job']) == g:
                            with np.load(result/run['job']['run_id']/'physical.npz') as arr:
                                ids.append(arr['source_ids'].tolist())
                    self.assertTrue(all(x == ids[0] for x in ids))
                archive = root/'compact.tar.gz'; transfer.pack(root, study, archive)
                transfer.import_study(root/'mac', archive)
                self.assertFalse(list((root/'mac').rglob('*.pt')))
                copied = root/'mac/results'/study
                _, _, imported = load_study(copied)
                for a,b in zip(runs,imported):
                    np.testing.assert_array_equal(a['suites']['physical']['predicted'], b['suites']['physical']['predicted'])
                output = analyze(copied)
                self.assertEqual(len(list((output/'figures').glob('*.png'))), 6)
                with (output/'convergence.csv').open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), count)
                self.assertIn('Spatial ordinary polar', (output/'SUMMARY.md').read_text())
                for path in output.glob('confusion_*.csv'):
                    self.assertEqual(np.loadtxt(path, delimiter=',').sum(), 16 if dataset=='kth' else 12)
                with self.assertRaises(FileExistsError):
                    analyze(copied)
                controlled = copy.deepcopy(runs)
                for run in controlled:
                    i = r.REPRESENTATIONS.index(run['job']['representation'])
                    run['suites']['physical']['balanced'][:] = i/10
                known = r.analyze(result, 'known', protocol, manifest, controlled)
                with (known/'paired_differences.csv').open() as f:
                    paired = list(csv.DictReader(f))
                self.assertTrue(all(abs(float(x['native_left_minus_right_pp'])-30)<1e-9 for x in paired if x['contrast']=='Fourier_minus_spatial'))
                self.assertTrue(all(abs(float(x['native_left_minus_right_pp'])-10)<1e-9 for x in paired if x['contrast']=='log_minus_ordinary'))
                if os.environ.get('LP_REPRESENTATION_PREVIEW'):
                    shutil.copytree(output, Path(os.environ['LP_REPRESENTATION_PREVIEW'])/dataset, dirs_exist_ok=True)


if __name__ == '__main__':
    unittest.main()
