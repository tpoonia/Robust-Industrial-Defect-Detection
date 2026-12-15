import unittest
try:
    import numpy as np
    from src.evaluation.localization_metrics import image_auroc,pixel_auroc,pro_score,binary_metrics
    AVAILABLE=True
except Exception:
    AVAILABLE=False

@unittest.skipUnless(AVAILABLE,'Install requirements.txt to run evaluation metric tests')
class LocalizationMetricTests(unittest.TestCase):
    def test_image_auc_ranking(self): self.assertEqual(image_auroc([0,1],[.1,.9]),1.0)
    def test_pixel_auc_and_pro_perfect_map(self):
        mask=np.zeros((12,12),bool);mask[4:8,4:8]=1
        score=np.where(mask,1.0,0.0)
        self.assertEqual(pixel_auroc([mask],[score]),1.0)
        self.assertGreater(pro_score([mask],[score]),.99)
    def test_threshold_metrics_uses_fixed_threshold(self):
        m=binary_metrics([0,1,1],[.1,.7,.9],.5)
        self.assertEqual(m['threshold'],.5);self.assertEqual(m['precision'],1.0);self.assertEqual(m['recall'],1.0)

if __name__=='__main__': unittest.main()
