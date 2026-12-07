import unittest

from lpspecnet import component_backfill as b, native_data as d


class ComponentBackfillTests(unittest.TestCase):
    def test_previous_and_new_cover_each_legal_cell_once(self):
        for ds, count in b.COUNTS.items():
            with self.subTest(dataset=ds):
                cfg = b.config(ds)
                d.validate_config(cfg)
                rows = list(b.matrix(cfg))
                new = d.study_jobs(cfg)
                keys = {b.key(job) for _, job in rows}
                groups = {k[:3] for k in keys}
                self.assertEqual(len(rows), len(keys))
                self.assertEqual(len(keys), 20 * len(groups))
                self.assertEqual(len(new), count)
                self.assertEqual(len({j['run_id'] for j in new}), count)
                self.assertEqual({b.key(j) for j in new}, {b.key(j) for old, j in rows if not old})
                self.assertFalse(any(k[4] and k[3].endswith('cartesian') for k in keys))

    def test_both_on_then_singles_matches_original_plan(self):
        for ds, count in b.BOTH_ON.items():
            with self.subTest(dataset=ds):
                configs = [b.config(ds, scope) for scope in ('full', 'both-on', 'singles')]
                for cfg in configs:
                    d.validate_config(cfg)
                self.assertEqual(len({b.study_name(c) for c in configs}), 3)
                full, both, singles = [{b.key(job) for job in d.study_jobs(c)} for c in configs]
                self.assertEqual(len(both), count)
                self.assertTrue(all(k[-2:] == (True, True) and 'polar' in k[3] for k in both))
                self.assertEqual(full, both | singles)
                self.assertFalse(both & singles)
                controls = [{b.key(j) for old, j in b.matrix(c) if old} for c in configs]
                self.assertEqual(controls[0], controls[1])
                self.assertEqual(controls[2], controls[0] | both)
