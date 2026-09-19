"""Check scientific invariants and the published archive interface."""
import sys
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.decomposition import prepare_data
from src.causal_filters import ewma_components, vintage
from src.utilities import initialize_run


class PublicWorkflowTests(unittest.TestCase):
    def test_primary_defaults_match_archived_origin_mask(self):
        d = prepare_data()
        self.assertEqual(len(d['targets']),1422)
        with np.load(ROOT/'predictions/centered/seed_00.npz') as z:
            np.testing.assert_array_equal(d['origins'],z['origins'])
            np.testing.assert_array_equal(d['truth'],z['y_true'])

    def test_ewma_components_cannot_access_future_test_values(self):
        d = prepare_data(); y = d['y']; origin = 1750
        altered = y.copy(); altered[origin+1:] += np.arange(len(y)-origin-1)*100
        np.testing.assert_allclose(ewma_components(y)[:origin+1],
                                   ewma_components(altered)[:origin+1],atol=0,rtol=0,equal_nan=True)

    def test_expanding_parameters_are_prefix_only(self):
        y = prepare_data()['y']; t = 1700
        altered = y.copy(); altered[t+1:] -= 10000
        for original, changed in zip(vintage(y[:t+1]),vintage(altered[:t+1])):
            np.testing.assert_allclose(original,changed,atol=0,rtol=0,equal_nan=True)

    def test_prevent_archived_results_overwrite_and_mixed_configuration(self):
        with self.assertRaises(ValueError):
            initialize_run(ROOT/'results/new_run',{})
        with tempfile.TemporaryDirectory() as t:
            initialize_run(t,dict(epochs=1))
            with self.assertRaises(ValueError):
                initialize_run(t,dict(epochs=100))


if __name__=='__main__':
    unittest.main()
