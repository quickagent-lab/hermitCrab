import unittest
from copy import deepcopy

from r17_audit import judge
from r17_lab import FAMILIES, MODES, events
from r17_policy import play
from r18_policy import ARMS, BASES, HOLD, board_at, choose, features, opportunity, rollout
from r18_run import priors, utility


class TestReserve(unittest.TestCase):
    def setUp(self):
        self.board, self.private, self.book, self.keys = board_at('train', 5)
        self.model = dict(prior=priors()['18001'], bonus=[.1] * 14, gate=[.1] * 8)

    def run_arm(self, mode, arm):
        return rollout(self.board, self.book, events(self.keys, self.book, mode), arm, self.model)

    def test_isolation(self):
        types = [fam for entries in FAMILIES.values() for fam in entries]
        self.assertEqual(len(types), len(set(types)))
        self.assertNotEqual(board_at('train', 0)[0], board_at('train', 0, gate=True)[0])
        with self.assertRaises(IndexError):
            board_at('blind', 0, gate=True)

    def test_no_future_or_answer_features(self):
        before = opportunity(self.board)
        edited = deepcopy(self.board)
        for t in edited['tasks']:
            t['goal'] = '01234567'
        self.assertEqual(before, opportunity(edited))
        for arm in ARMS + BASES:
            self.assertEqual(self.run_arm('one', arm)[:2], self.run_arm('both', arm)[:2])
            self.assertEqual(self.run_arm('none', arm)[:2], self.run_arm('delayed', arm)[:2])

    def test_all_budgets_and_utility(self):
        for mode in MODES:
            stream = events(self.keys, self.book, mode)
            for arm in ARMS + BASES:
                trace = self.run_arm(mode, arm)
                stats, _ = judge(self.board, self.private, self.book, stream, trace, arm, mode)
                self.assertEqual(utility(self.board, trace), stats['solved'] + stats['recovered'])
                if arm in ('reserve', 'joint', 'structure_hold'):
                    for tick, row in enumerate(trace):
                        self.assertGreaterEqual(row[-1], HOLD[tick] + 2 * (3 - tick))

    def test_unchanged_prior(self):
        for mode in MODES:
            stream = events(self.keys, self.book, mode)
            baseline = play(self.board, self.book, stream, 'frozen', self.model['prior'])
            self.assertEqual(baseline, self.run_arm(mode, 'greedy'))

    def test_gate_choice(self):
        for sign, arm in ((1, 'joint'), (-1, 'priority')):
            self.model['gate'] = [sign] + [0.] * 7
            self.assertEqual(choose(self.board, self.model), arm)
            self.assertEqual(self.run_arm('delayed', 'adaptive'), self.run_arm('delayed', arm))

    def test_persistent_unlock(self):
        known = {'old': '01234567'}
        task = dict(candidates=[['new'], ['old']], prefix=['old'], failed=[], local=[0, 1.])
        self.assertFalse(features(task, known, None, None, known)[1])
        expanded = known | {'new': '76543210'}
        self.assertTrue(features(task, expanded, None, None, known)[1])
        task['failed'].append(0)
        self.assertFalse(features(task, expanded, None, None, known)[1])

    def test_audit_rejects_counterfeit_cost(self):
        bad = self.run_arm('one', 'reserve')
        bad[0][-1] += 1
        with self.assertRaises(ValueError):
            judge(self.board, self.private, self.book, events(self.keys, self.book, 'one'), bad, 'reserve', 'one')
