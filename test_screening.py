import unittest
from io import BytesIO
from PIL import Image, ImageFilter
from screening import quality, rank, ACTIVE, build
from fashionclip import image_vector
from predict import recommend, PROJECTS
import numpy as np

class TestScreen(unittest.TestCase):
    def check_photo(self,im):
        stream=BytesIO()
        im.save(stream,format='PNG')
        stream.seek(0)
        return quality(stream)

    def test_quality(self):
        for brightness in [0,128,255]:
            self.assertTrue(self.check_photo(Image.new('L',(300,300),brightness)))
        self.assertTrue(self.check_photo(Image.new('L',(32,32),125)))
        with Image.open('visual_pilot/Denim_01.jpg') as image:
            self.assertTrue(self.check_photo(image.filter(ImageFilter.GaussianBlur(30))))
        self.assertRaises(OSError, quality, BytesIO(b'bad data'))

    def test_rejection(self):
        matrix=np.eye(5)
        for values in [[.4,.2,.1,.05,.5],[.3,.299,.2,.1,.05],[.15,.05,.03,.01,0]]:
            self.assertTrue(rank(np.array(values),list('abcd'),matrix)[1])

    def test_photo(self):
        labels,warning=rank(image_vector('visual_pilot/Denim_01.jpg'),ACTIVE,build(ACTIVE))
        self.assertEqual(len(set(labels)),3)
        self.assertIn('Denim',labels)

    def test_sizes(self):
        for label,(project,w,h,_) in PROJECTS.items():
            self.assertTrue(recommend(label,h,w).startswith(project))
            self.assertTrue(recommend(label,1,1).startswith('Insufficient'))
        self.assertRaises(ValueError,recommend,'Mesh',float('nan'),3)
if __name__=='__main__':
    unittest.main()
