from test_uiuc_components import UIUCComponentsTests as BaseComponentsTests
from lpspecnet import uiuc_components as u


class DTDComponentsTests(BaseComponentsTests):
    dataset = 'dtd'
    experiment = u.DTD_EXPERIMENT
    reference = u.DTD_REFERENCE
    groups = [str(s) for s in range(1, 11)]
    channels = 3


# Discover the specialization without running the imported base twice.
del BaseComponentsTests
