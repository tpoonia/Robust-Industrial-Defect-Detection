import unittest
from PIL import Image
from src.augmentation.lighting_augmentation import CONDITIONS,apply_lighting

class LightingAugmentationTests(unittest.TestCase):
    def setUp(self): self.image=Image.new('RGB',(71,53),(120,140,160))
    def test_all_augmentations_preserve_shape_type_and_range(self):
        for name in CONDITIONS:
            out=apply_lighting(self.image,name,.4,17)
            self.assertEqual(out.size,self.image.size,name);self.assertEqual(out.mode,'RGB',name)
            extrema=out.getextrema();self.assertTrue(all(0<=lo<=hi<=255 for lo,hi in extrema),name)
    def test_randomized_augmentations_are_seeded(self):
        a=apply_lighting(self.image,'random_combo',.4,123);b=apply_lighting(self.image,'random_combo',.4,123)
        self.assertEqual(list(a.getdata()),list(b.getdata()))
    def test_bad_severity_is_rejected(self):
        with self.assertRaises(ValueError):apply_lighting(self.image,'shadow_soft',1.1,1)

if __name__=='__main__':unittest.main()
