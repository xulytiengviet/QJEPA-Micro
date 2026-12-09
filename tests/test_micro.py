import unittest,torch
from qjepa.model import Micro
class TestMicro(unittest.TestCase):
    def test_budget_and_gradient(self):
        m=Micro()
        self.assertLess(m.parameter_count(),500000)
        x=["toi","can","ban"];p=[["tôi","cần","bạn"],["tôi","cần","bàn"]]
        loss=m.objective(x,p,[1.,2.],0)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertIsNotNone(m.predictor[0].weight.grad)
        m.eval();r=m.suggest(x,p,[1.,2.])
        self.assertFalse(r["autoApply"])
        self.assertAlmostEqual(sum(a["conditional_topk_probability"] for a in r["alternatives"]),1.,places=5)
    def test_missing_gold(self):
        m=Micro()
        with self.assertRaises(ValueError):m.objective(["toi"],[["tôi"]],[1.],-1)
if __name__=="__main__":unittest.main()
