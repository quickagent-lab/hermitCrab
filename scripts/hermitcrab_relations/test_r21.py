import unittest

from r21_audit import both, certify, gate
from r21_lab import BIN, Scorer, boards, prior_maps, values


class TestLadder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.used = prior_maps()
        cls.dev = boards('dev', cls.used)

    def test_balance_and_exclusion(self):
        for board in self.dev:
            self.assertTrue(self.used.isdisjoint(values(board)))
            for answers in certify(board).values():
                self.assertEqual(sorted(answers), list(range(8)))

    def test_reject_wrong_inverse(self):
        board = self.dev[0]
        wrong = dict(board['goals'], L5=board['goals']['L3'])
        with self.assertRaises(ValueError):
            certify(dict(board, goals=wrong))

    def test_must_flip_both_ways(self):
        answers = {'a': [0], 'b': [1]}
        row = dict(scores=[[0,0,1], [0,0,0]])
        swapped = dict(scores=row['scores'][::-1])
        self.assertEqual(both({'a':[row], 'b':[row]}, answers, 'a', 'b'), 0)
        self.assertEqual(both({'a':[row], 'b':[swapped]}, answers, 'a', 'b'), 1)

    def test_context_gain_required(self):
        good = dict(top1_ci=[.3,.2,.4], gain_ci=[.2,.1,.3])
        levels = {f'L{i}': good for i in range(6)}
        self.assertIsNone(gate(levels))
        levels['L1'] = dict(good, gain_ci=[.05,-.1,.2])
        self.assertEqual(gate(levels), 'L1')

    @unittest.skipUnless(BIN.exists(), 'build r21_ladder for native checks')
    def test_gap_independent_of_insertion_and_candidate_order(self):
        keys = [[float(i == j) for j in range(128)] for i in range(8)]
        with Scorer() as scorer:
            a = scorer.read(keys[0], keys[1:3], 2, keys, keys)
            b = scorer.read(keys[0], keys[1:3], 0, keys[::-1], keys)
            for x, y in zip(a, b, strict=True):
                self.assertEqual([v[:3] for v in x['scores']], [v[:3] for v in y['scores'][::-1]])
