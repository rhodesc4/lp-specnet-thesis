from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from lpspecnet import full_images as full, native_data as d, matched as m, native_representations as n


class FullMatrixTests(unittest.TestCase):
    def test_registered_cells_and_frozen_splits(self):
        for ds, size in full.SIZES.items():
            cfg = m.read_json(m.REPO/f'configs/native_{ds}_{size}.json')
            d.validate_config(cfg)
            jobs = d.study_jobs(cfg)
            self.assertEqual(len({j['run_id'] for j in jobs}), 180)
            self.assertEqual(Counter((j['circular'], j['blurpool']) for j in jobs),
                             {(False,False):54,(False,True):54,(True,False):36,(True,True):36})
            self.assertTrue(all(j['index']==i and j['channels']==3 and j['partition']=='fixed'
                                and not (j['circular'] and j['representation'].endswith('cartesian'))
                                for i,j in enumerate(jobs)))
            ref, rows = full.frozen_rows(ds)
            self.assertEqual(len(rows), len({r['path'] for r in rows}))
            for split in ('train','val','test'):
                selected = [r for r in rows if r['split']==split]
                self.assertEqual(len(selected), ref['counts'][split])
                self.assertEqual({r['label'] for r in selected}, {r['label'] for r in rows})
            if ds=='1200tex':
                self.assertEqual(len({(r['leaf_id'],r['split']) for r in rows}),400)

    def test_rgb_components_match_existing_off_and_both_on(self):
        cfg = m.read_json(m.REPO/'configs/native_ucmerced_224.json')
        image = torch.ones(2, 3, 64, 64)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            for name in cfg['backbones']:
                for on in (False, True):
                    job = dict(backbone=name, representation='spatial_ordinarypolar', channels=3,
                               circular=on, blurpool=on)
                    if on:
                        job['component_package'] = 'kth_rgb_both_on'
                    torch.manual_seed(42)
                    expected = n.build_model(job, 21).eval()(image)
                    torch.manual_seed(42)
                    model = n.build_model(dict(job,component_package='image_full_factorial'),21)
                    torch.testing.assert_close(model.eval()(image),expected,rtol=0,atol=0)

    def test_prepare_rejects_pixel_overlap_and_changed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows, hashes = [], {}
            for i, split in enumerate(('train','val','test')):
                for label in ('a','b'):
                    key=f'{label}{i}.png'
                    path=root/key
                    Image.new('RGB',(4,4),(i+(label=='b')*10,0,0)).save(path)
                    hashes[key]=m.digest(path.read_bytes())
                    rows.append(dict(path=key,split=split,label=label,primary_test=str(int(split=='test'))))
            ref=dict(image_bytes_sha256=m.digest(m.canonical(hashes)),split_sha256='fixture')
            with patch.object(full, 'frozen_rows',return_value=(ref,rows)):
                manifest=d.inspect_data(root, {'dataset':'aid'})
                self.assertEqual(len(manifest['partitions']['fixed']['primary_test']),2)
                (root/'a2.png').write_bytes((root/'a1.png').read_bytes())
                with self.assertRaises(ValueError):
                    d.inspect_data(root, {'dataset':'aid'})
                with self.assertRaises(ValueError):
                    d.verify_data(root,manifest)
