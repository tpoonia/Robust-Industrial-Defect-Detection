import unittest
from PIL import Image
from src.augmentation.lighting import apply

class LightingTests(unittest.TestCase):
    def test_conditions_preserve_dimensions_and_rgb(self):
        image=Image.new('RGB',(64,48),(120,130,140))
        for condition in ['clean','brightness_10','brightness_25','brightness_50','high_exposure','gamma','contrast','shadow','combined']:
            out=apply(image,condition,seed=7)
            self.assertEqual(out.size,image.size)
            self.assertEqual(out.mode,'RGB')
    def test_seeded_shadow_repeats(self):
        image=Image.new('RGB',(80,60),(120,130,140))
        self.assertEqual(list(apply(image,'shadow',seed=1).getdata()),list(apply(image,'shadow',seed=1).getdata()))

if __name__=='__main__': unittest.main()
