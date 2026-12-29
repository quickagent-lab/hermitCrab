import json
import unittest
from copy import deepcopy

from r17_lab import (BUDGET, FAMILIES, MODES, TICKS, apply, available, events, pause,
                     update, validate, view)
from r17_policy import BASE, LEARNT, play, rank


class TestTrial(unittest.TestCase):
    def setUp(self):
        self.board, self.gold, self.table, self.keys = pause('train', 8)
        self.tasks = self.board['tasks']
        self.known = self.board['known']

    def test_families(self):
        all_types = [f for values in FAMILIES.values() for f in values]
        self.assertEqual(len(all_types), len(set(all_types)))
        for f in all_types:
            self.assertEqual(sum(f), 8)

    def test_pause(self):
        self.assertEqual(self.board, json.loads(json.dumps(self.board)))
        for t, (_, pos) in zip(self.tasks, self.gold):
            self.assertEqual(t['state'], apply(self.known, t['prefix']))
            self.assertTrue(set(t['failed']) <= set(available(t, self.known, True)))
            good = [i for i, p in enumerate(t['candidates'])
                    if apply(self.table, t['prefix'] + p) == t['goal']]
            self.assertEqual(good, [pos])
            self.assertNotIn(pos, t['failed'])
            self.assertNotIn('reason', t)

    def test_one_vs_two(self):
        for t, (why, pos) in zip(self.tasks, self.gold):
            if why in ('one', 'two'):
                gaps = set(t['candidates'][pos]) - self.known.keys()
                self.assertEqual(len(gaps), 1 if why == 'one' else 2)
                partial = self.known | {next(iter(gaps)): ''}
                self.assertEqual(pos in available(t, partial), why == 'one')
                self.assertIn(pos, available(t, self.table))

    def test_same_prefix(self):
        streams = [events(self.keys, self.table, m) for m in ('one', 'both', 'delayed')]
        for arm in BASE + LEARNT:
            logs = [play(self.board, self.table, s, arm, [.1] * 11) for s in streams]
            self.assertEqual(logs[0][:2], logs[1][:2])
            self.assertEqual(logs[0][0], logs[2][0])

    def test_reject_and_alias(self):
        self.assertIsNone(validate(events(self.keys, self.table, 'forged')[1], self.table))
        alias = events(self.keys, self.table, 'reverse')[1]
        self.assertEqual(validate(alias, self.table), self.keys[1])
        other = events(self.keys, self.table, 'lookalike')[1]
        self.assertEqual(validate(other, self.table), self.keys[2])
        self.assertNotEqual(other[0], other[1])

    def test_cost_and_no_regression(self):
        for arm in BASE + LEARNT:
            for mode in MODES:
                stream = events(self.keys, self.table, mode)
                records = play(self.board, self.table, stream, arm, [.1] * 11)
                completed = {i for i, t in enumerate(self.tasks) if t['solved'] is not None}
                cost = TICKS + sum(map(bool, stream))
                for _, _, actions, left in records:
                    self.assertGreaterEqual(left, 0)
                    for i, probes, won, _ in actions:
                        self.assertNotIn(i, completed)
                        if won:
                            completed.add(i)
                        cost += 1 + len(self.tasks[i]['prefix']) + len(probes)
                if arm != 'ceiling':
                    self.assertEqual(cost + records[-1][-1], BUDGET)

    def test_local_freeze(self):
        saved = deepcopy(self.tasks)
        rank('frozen', self.tasks, self.known, 1, None, None, [.1] * 11, [1] * 8)
        self.assertEqual(saved, self.tasks)
        t = next(t for t, g in zip(self.tasks, self.gold) if g[0] == 'over_limit')
        old = t['local'][0]
        self.assertFalse(update(t, available(t, self.known)[:1], self.known))
        self.assertEqual(t['local'][0], old + 1)

    def test_features_not_answers(self):
        t = self.tasks[0]
        before = view(t, self.known, None, None, t['local'])
        t['goal'] = '76543210'
        self.assertEqual(before, view(t, self.known, None, None, t['local']))
