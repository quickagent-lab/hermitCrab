import unittest

from r17_lab import FAMILIES, MODES, events
from r19_policy import BIN, SEEDS, Frozen, board_at, readout, simulate, vector
from r19_run import examples, parent


class TestR19(unittest.TestCase):
    def test_no_blind_fitting(self):
        with self.assertRaises(ValueError):
            examples('blind', None)
        train = set(FAMILIES['r18_train'] + FAMILIES['r18_dev'])
        self.assertTrue(train.isdisjoint(FAMILIES['r18_blind']))

    def test_original_rank_and_budget_parity(self):
        for i, seed in enumerate(SEEDS):
            board, _, book, keys = board_at('train', i)
            model = parent(seed)
            model['refit'] = model['bonus'] + [0.] * 9
            for mode in MODES:
                args = board, book, events(keys, book, mode), model
                self.assertEqual(simulate(*args, 'refit', [], None), simulate(*args, 'joint', [], None))

    def test_masked_components(self):
        for arm, n in [('refit', 0), ('ear', 2), ('no_gap', 8), ('full', 9)]:
            x = vector([1.] * 14, [2.] * 9, [(0., 1.)] * 9, arm)
            self.assertEqual(x, [1.] * 14 + [.5] * n + [0.] * (9 - n))

    def test_only_first_eligible_visible_path(self):
        class Tap:
            def read(self, *args):
                return args
        task = dict(state='s', goal='g', failed=[0], candidates=[['x'], ['future'], ['a'], ['a','b','c']])
        result = readout(Tap(), task, dict(a='A', b='B', c='C', x='X'), {'a': 'A'})
        self.assertEqual(result, ('g', 's', ('A','B','C'), 1))

    @unittest.skipUnless(BIN.exists(), 'build r19_frozen for native test')
    def test_gap_excludes_held_out_rule(self):
        with Frozen() as stack:
            args = '12345670', '01234567', ('12345670', '76543210', '45670123')
            x = stack.read(*args, 1)
            self.assertEqual(x, stack.read(*args, 1))
            y = stack.read(*args, 2)
            self.assertEqual(x[2:7], y[2:7])
            self.assertNotEqual(x[-1], y[-1])
            self.assertNotEqual(x[2:7], stack.read('23456701', *args[1:], 1)[2:7])
            self.assertEqual(len(stack.cache), 3)
