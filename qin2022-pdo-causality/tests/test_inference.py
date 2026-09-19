import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.evaluate import score,seed_inference,block_inference,holm
from src.train import fit_path
from src.model_sgru import recursive_forecast

class InferenceTests(unittest.TestCase):
    def test_metrics_against_scalar_definitions(self):
        rng=np.random.default_rng(17)
        truth=rng.normal(size=(30,6))
        pred=truth+rng.normal(size=(3,30,6))
        result=score(truth,pred)
        for s in range(3):
            for lead in range(6):
                x=truth[:,lead];p=pred[s,:,lead]
                expected=[np.corrcoef(x,p)[0,1],np.sqrt(np.mean((x-p)**2)),np.mean(abs(x-p))]
                np.testing.assert_allclose(result[s,lead],expected)

    def test_paired_null_keeps_identical_models_equal(self):
        rng=np.random.default_rng(18)
        y=rng.normal(size=(50,6));p=y+rng.normal(size=(3,50,6))
        a=score(y,p)
        for result in [seed_inference(a,a,rng,repetitions=100),block_inference(y,p,p,rng,repetitions=80)]:
            np.testing.assert_array_equal(result.delta_mean,0)
            for name in result.columns:
                if 'ci_' in name:
                    np.testing.assert_array_equal(result[name],0)
                if name.endswith('_p'):
                    np.testing.assert_array_equal(result[name],1)

    def test_holm_known_example(self):
        np.testing.assert_allclose(holm([.03,.001,.04]),[.06,.003,.06])

    def test_seed_reproduces_small_training_run(self):
        y=np.random.default_rng(11).normal(size=90)
        targets=np.arange(60,90)
        first=fit_path(y,targets,seed=12,epochs=1)
        second=fit_path(y,targets,seed=12,epochs=1)
        np.testing.assert_array_equal(first[3],second[3])
        x=y[None,-60:]
        np.testing.assert_array_equal(recursive_forecast(first[0],x),recursive_forecast(second[0],x))

if __name__=='__main__':
    unittest.main()
