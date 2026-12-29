import unittest
import numpy as np

from r22_lab import extract, kernel, whiten
from r22_audit import metrics, verify


class TestReadouts(unittest.TestCase):
    def test_history_flip(self):
        scores = np.zeros((1, 3, 8))
        scores[0, 0, 4] = scores[0, 1, 3] = 1
        m = metrics(scores, np.array([[4, 3]]))
        self.assertEqual([m[k][0] for k in ('correct','wrong','empty','both')], [1,0,.125,1])

    def test_ties_not_flips(self):
        m = metrics(np.ones((1,3,8)), np.array([[1,7]]))
        self.assertEqual((m['correct'][0], m['both'][0]), (.125, 0))

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            verify([dict(g='01234567', h=['01234567']*2, keys=['01234567']*8)], set())

    def test_zero_padding(self):
        x = np.eye(6)
        a = whiten(x)[2]
        b = whiten(np.pad(x, ((0,0),(0,21))))[2]
        np.testing.assert_allclose(kernel(a,a), kernel(b,b), atol=1e-10)

    def test_frozen_tap(self):
        r = extract(['12345670']*3, ['01234567', None, '01234567'])
        for k, width in zip('ABCD', [128,256,64,128]):
            self.assertEqual(r[k].shape, (3,width))
            np.testing.assert_array_equal(r[k][0], r[k][2])
        self.assertFalse(r['B'][1,128:].any())
        self.assertFalse(np.array_equal(r['C'][0], r['C'][1]))
