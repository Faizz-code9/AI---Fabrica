import unittest
from phases.phase6.tiles import merge, project, windows


class TileTests(unittest.TestCase):
    def test_portrait_and_landscape(self):
        for size in ((1920,1080),(511,801)):
            w,h = size
            crops = windows(w,h)
            self.assertEqual(len(set(crops)),4)
            self.assertEqual(crops[0][:2],(0,0))
            self.assertEqual(crops[-1][2:],size)
            self.assertTrue(all(x<w/2<r and y<h/2<b for x,y,r,b in crops))
            _,_,x,y,bw,bh = project([1,.8,0,0,1,1], crops[-1], size)
            self.assertAlmostEqual(x+bw,1)
            self.assertAlmostEqual(y+bh,1)

    def test_duplicates_keep_best_per_class(self):
        full = [1,.7,.4,.4,.12,.12]
        crop = project([1,.9,0,0,.2,.2], windows(100,100)[-1], (100,100))
        stain = [3,.6,*full[2:]]
        self.assertEqual(merge([full,crop,stain]),[crop,stain])

    def test_limit_and_minimum(self):
        boxes = [[1,.5,i/20,0,.02,.02] for i in range(16)]
        self.assertEqual(merge([[3,.9,0,0,.005,.2],*boxes]),boxes[:12])
