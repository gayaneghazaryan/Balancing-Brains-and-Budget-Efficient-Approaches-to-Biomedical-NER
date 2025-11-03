'''
Unittests for evaluate.py
'''
import unittest

from NER.evaluate import SpanEvaluator
from NER.token import IOB, Classification, Token


class TestSpanEvaluate(unittest.TestCase):
    '''
    Tests the span evaluation with a SpanEvaluator.
    '''

    def test(self):
        # Mock labels
        i = Classification("test", IOB.Inside)
        o = Classification("test", IOB.Outside)
        b = Classification("test", IOB.Begin)
        h = Classification.BOUNDARY()

        # Mock predictions and gold labels covering all cases
        pred = [o, b, o, b, i, i, i, o, i, b, o, i,
                h, b, i, h, b, h, b, i, o, o, o, b, i, i, i, i, b, b]
        gold = [o, b, o, b, i, i, i, o, b, i, o, o,
                h, b, i, h, b, h, b, o, o, b, i, b, i, i, b, i, b, b]

        # Test the SpanEvaluator with the mock data
        eval = SpanEvaluator(lambda x: x, pred, gold)
        self.assertEqual(eval.tp, 6)
        self.assertEqual(eval.fp, 3)
        self.assertEqual(eval.fn, 5)
        self.assertEqual(eval.tn, 5)


if __name__ == '__main__':
    unittest.main()
