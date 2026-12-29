import unittest
import numpy as np

from r20_audit import correct, rank
from r20_lab import BIN, Native, boards, describe, maps, onehot, project, ridge, training


class TestPerception(unittest.TestCase):
    def test_counterfactuals_and_isolation(self):
        excluded = set(training())
        for board in boards('dev', excluded):
            self.assertTrue(excluded.isdisjoint(maps(board)))
            pairs = correct(board)
            for direction in zip(*pairs):
                self.assertEqual(sorted(direction), list(range(8)))
            self.assertTrue(all(a != b for a, b in pairs))

    def test_corrupt_board_rejected(self):
        board = boards('dev', set(training()))[0]
        board['keys'][1] = board['keys'][0]
        with self.assertRaises(ValueError):
            correct(board)

    def test_tie_invariance(self):
        self.assertEqual(rank([1.] * 8, 4)[0], .125)
        self.assertEqual(rank([.5, .5000001, .1], 0), (.5, .75))
        self.assertEqual(rank([.1, .4], 0), (0., .5))

    def test_projection(self):
        values = training()[:30]
        x = onehot(values)
        self.assertTrue(np.all(x.sum(axis=1) == 8))
        z = project(x, ridge(x, np.tile(x, 2)))
        self.assertEqual(z.shape, (30, 128))
        self.assertTrue(np.allclose(np.linalg.norm(z, axis=1), 1.))
        self.assertEqual(describe('01234567').split('，')[-1], '7变为7')

    @unittest.skipUnless(BIN.exists(), 'build r20_probe for native checks')
    def test_slot_exchange_and_no_candidate_leak(self):
        with Native() as n:
            v = n.encode([(False, x) for x in training()[:11]]).tolist()
            args = dict(history=v[0], steps=[v[1:3], v[2:0:-1]], keys=v[3:], goals=v[:8])
            before = n.call(probe=args)
            args['keys'] = args['keys'][::-1]
            after = n.call(probe=args)
            for (x, dx), (y, dy) in zip(before, after, strict=True):
                self.assertEqual(dx, dy)
                self.assertEqual(x[0], y[0][::-1])
                self.assertEqual(x[1], y[1][::-1])
