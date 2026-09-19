"""Meaningful invariance checks, filter impulse responses and recursion."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.decomposition_centered import decompose as centered
from src.decomposition_causal import decompose as causal
from src.decomposition_rolling import vintage
from src.leakage_diagnostic import impulse_weights,recover_future_from_centered_history
from src.model_sgru import recursive_forecast

class CausalityTests(unittest.TestCase):
    def test_centered_history_exactly_encodes_future_targets(self):
        from src.decomposition_centered import centered_trend
        y=np.random.default_rng(112).normal(size=300)
        for window in [6,13]:
            trend=centered_trend(y,window=window)
            for origin in [100,150,200]:
                pred=recover_future_from_centered_history(trend[origin-59:origin+1],y[origin-59:origin+1],window)
                np.testing.assert_allclose(pred,y[origin+1:origin+1+len(pred)],atol=1e-12)

    def test_literal_si_13_point_weights(self):
        for name,offsets in [('centered',range(-6,7)),('causal',range(-12,1))]:
            weights=impulse_weights(name,window=13)
            self.assertEqual([w['offset'] for w in weights],list(offsets))
            np.testing.assert_allclose([w['weight'] for w in weights],np.ones(13)/13)

    def test_literal_si_matches_explicit_statsmodels_filter(self):
        from statsmodels.tsa.seasonal import seasonal_decompose
        y=np.random.default_rng(37).normal(size=360)
        c,_=centered(y,split=240,window=13,seasonal_period=12)
        expected=seasonal_decompose(y[:240],period=12,filt=np.ones(13)/13,two_sided=True)
        np.testing.assert_allclose(c[:240,0],expected.trend,equal_nan=True)
        np.testing.assert_allclose(c[:240,1],expected.seasonal,equal_nan=True)
        np.testing.assert_allclose(c[:240,2],expected.resid,equal_nan=True)

    def test_actual_centered_weights(self):
        weights = impulse_weights('centered')
        self.assertEqual([w['offset'] for w in weights], list(range(-3, 4)))
        np.testing.assert_allclose([w['weight'] for w in weights], np.array([1,2,2,2,2,2,1])/12)

    def test_actual_trailing_weights(self):
        weights = impulse_weights('causal')
        self.assertEqual([w['offset'] for w in weights], list(range(-5, 1)))
        np.testing.assert_allclose([w['weight'] for w in weights], np.ones(6)/6)

    def test_future_perturbation_and_split(self):
        y = np.random.default_rng(3).normal(size=260)
        changed = y.copy(); changed[201:] += 10
        a, _ = centered(y, split=120)
        a2, _ = centered(changed, split=120)
        b, _ = causal(y, split=120)
        b2, _ = causal(changed, split=120)
        self.assertNotEqual(a[200, 0], a2[200, 0])
        np.testing.assert_allclose(b[:201], b2[:201], equal_nan=True)
        np.testing.assert_allclose(a[:120], a2[:120], equal_nan=True)
        np.testing.assert_allclose(a.sum(axis=1)[3:117], y[3:117])
        np.testing.assert_allclose(b.sum(axis=1)[125:], y[125:])
        for x, z in zip(vintage(y[:201]), vintage(changed[:201])):
            np.testing.assert_allclose(x, z, equal_nan=True)

    def test_seasonal_is_training_only(self):
        y = np.random.default_rng(4).normal(size=260)
        changed = y.copy(); changed[120:] *= 100
        for function in [centered, causal]:
            a, pattern = function(y, split=120)
            b, pattern2 = function(changed, split=120)
            np.testing.assert_allclose(pattern, pattern2)
            np.testing.assert_allclose(a[:, 1], b[:, 1])

    def test_recursive_predictions_feed_back(self):
        class Increment(torch.nn.Module):
            def forward(self, x):
                return x[:, -1, :] + 1
        pred = recursive_forecast(Increment(), np.zeros((2, 60)))
        np.testing.assert_allclose(pred, np.tile(np.arange(1, 7), (2, 1)))

if __name__ == '__main__':
    unittest.main()
