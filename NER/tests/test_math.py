import unittest
import torch

from NER.math import SparseVector


class TestMath(unittest.TestCase):

    def test_to_torch(self):
        vec = SparseVector({0: 1.0, 2: 2.0})
        tensor = vec.to_torch(4)
        expected = torch.tensor([1.0, 0.0, 2.0, 0.0])
        self.assertTrue(torch.equal(tensor, expected))

    def test_addition(self):
        a = SparseVector({0: 1.0, 2: 2.0})
        b = SparseVector({1: 3.0, 2: 4.0})
        c = a + b
        expected = {0: 1.0, 1: 3.0, 2: 6.0}
        self.assertEqual(c.vector, expected)

    def test_subtraction(self):
        a = SparseVector({0: 1.0, 2: 2.0})
        b = SparseVector({1: 3.0, 2: 4.0})
        c = a - b
        expected = {0: 1.0, 1: -3.0, 2: -2.0}
        self.assertEqual(c.vector, expected)

    def test_scalar_multiplication(self):
        a = SparseVector({0: 2.0, 1: -3.0})
        c = a * 2.5
        expected = {0: 5.0, 1: -7.5}
        self.assertEqual(c.vector, expected)

    def test_dot_product(self):
        a = SparseVector({0: 1.0, 1: 2.0, 3: 4.0})
        b = SparseVector({1: 3.0, 2: 5.0, 3: -1.0})
        result = a.dot(b)
        expected = 2.0
        self.assertEqual(result, expected)


if __name__ == '__main__':
    unittest.main()
