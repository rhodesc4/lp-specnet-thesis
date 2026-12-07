import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('advisor',Path(__file__).resolve().parents[1]/'tools/make_advisor_overview.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


class AdvisorOverviewTests(unittest.TestCase):
    def fixture(self):
        studies=[('example','Example','synthetic',None,None,2)];rows=[]
        for backbone,_ in a.MODELS:
            for on in (False,True):
                for rep in a.u.REPS if on else a.REPRESENTATIONS:
                    value={'SC':90,'SP':80,'FLP':70}.get(a.REPS[rep],60)
                    if on:value=85 if a.REPS[rep]=='SP' else 95
                    for group,offset in [('a',-2),('b',2)]:
                        rows.append(dict(dataset='example',backbone=backbone,representation=rep,components_on=on,
                                         group=group,native=value+offset,worst_rotation=value-10+offset))
        return rows,studies

    def test_winner_and_paired_gain_are_different_comparisons(self):
        rows,studies=self.fixture();aggregate,effects,winners=a.summarize(rows,studies)
        best=[x for x in winners if x['metric']=='native' and x['scope']=='best_tested']
        self.assertEqual(len(best),3)
        self.assertTrue(all(x['representation']=='fourier_logpolar' and x['components_on'] and x['mean_percent']==95 for x in best))
        baseline=[x for x in winners if x['metric']=='native' and x['scope']=='baseline']
        self.assertTrue(all(x['representation']=='spatial_cartesian' and x['mean_percent']==90 for x in baseline))
        self.assertTrue(all(x['mean_gain_pp']==25 for x in effects if x['representation']=='fourier_logpolar'))
        self.assertTrue(all(x['n']==2 for x in aggregate))

    def test_exact_ties_and_negative_effects_are_retained(self):
        rows,studies=self.fixture()
        for row in rows:
            if row['representation']=='spatial_ordinarypolar':
                row['native']+=10 if not row['components_on'] else -10
        _,effects,winners=a.summarize(rows,studies)
        tied=[x for x in winners if x['metric']=='native' and x['scope']=='baseline']
        self.assertEqual(len(tied),6);self.assertTrue(all(x['tie_count']==2 for x in tied))
        self.assertTrue(all(x['mean_gain_pp']==-15 and x['positive_groups']==0 for x in effects if x['representation']=='spatial_ordinarypolar' and x['metric']=='native'))

    def test_incomplete_duplicate_and_mismatched_groups_fail(self):
        rows,studies=self.fixture()
        with self.assertRaises(ValueError):a.summarize(rows[:-1],studies)
        with self.assertRaises(ValueError):a.summarize(rows+[rows[0]],studies)
        rows[-1]=dict(rows[-1],group='c')
        with self.assertRaises(ValueError):a.summarize(rows,studies)


if __name__=='__main__':unittest.main()
