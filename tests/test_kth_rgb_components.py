from test_uiuc_components import UIUCComponentsTests as BaseComponentsTests
from test_kth_polar import fixture
from lpspecnet import uiuc_components as u


class KTHRGBComponentsTests(BaseComponentsTests):
    dataset = 'kth'
    experiment = u.KTH_EXPERIMENT
    reference = u.KTH_REFERENCE
    groups = list('abcd')
    channels = 3

    def make_fixture(self, root):
        fixture(root)


# unittest should discover the specialization here, not run the imported base twice.
del BaseComponentsTests
