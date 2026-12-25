import unittest

from phases.phase6.evaluate_detector import BASE, eligible, iou, score, select


class DetectorScoring(unittest.TestCase):
    def test_overlap(self):
        self.assertEqual(iou((0, 0, 1, 1), (0, 0, .5, 1)), .5)
        self.assertEqual(iou((0, 0, .2, .2), (.2, .2, .2, .2)), 0)

    def test_one_to_one_and_class(self):
        row = dict(truth=[[1, .5, .5, 1, 1], [3, .5, .5, 1, 1]],
                   boxes=[[1, .6, 0, 0, 1, 1], [1, .8, 0, 0, 1, 1]])
        s = score([row], BASE)
        self.assertEqual(s["hole"]["tp"], 1)
        self.assertEqual(s["hole"]["fp"], 1)
        self.assertEqual(s["stain"]["fn"], 1)

    def test_cap_and_threshold(self):
        boxes = [[3, .7, 0, 0, 1, 1]] * 12 + [[1, .6, 0, 0, 1, 1]]
        s = score([dict(truth=[], boxes=boxes), dict(truth=[], boxes=[[1,.35,0,0,1,1]])], BASE)
        self.assertEqual(s["flagged_negatives"], 1)
        self.assertEqual(s["hole"]["fp"], 0)
        self.assertEqual(s["stain"]["fp"], 12)

    def test_negative_guard_and_tie(self):
        rows = [dict(truth=[], boxes=[[1, .3, 0, 0, 1, 1]])]
        self.assertFalse(eligible(score(rows, (.25,.35)), score(rows, BASE)))
        self.assertEqual(select(rows)[0], BASE)


if __name__ == "__main__":
    unittest.main()
