"""R17: suspended compositions of eight-state operators. No production dependencies."""
import json
from random import Random

# Target cycle sizes are invariant under simultaneous renaming of all eight states.
FAMILIES = {
    'train': [(8,), (5, 3), (4, 2, 2), (3, 3, 1, 1), (6, 1, 1)],
    'dev': [(7, 1), (4, 4)],
    'blind': [(6, 2), (5, 2, 1), (4, 3, 1), (3, 2, 2, 1)],
}
SIZE = {'train': 200, 'dev': 40, 'blind': 96}
SEEDS = (17001, 17007, 17013)
MODES = ('none', 'irrelevant', 'lookalike', 'forged', 'one', 'both', 'delayed', 'reverse')
REASONS = ('forced', 'stalled', 'one', 'one', 'two', 'two', 'over_limit', 'done')
LIMIT, BUDGET, TICKS = 2, 32, 4
IDENTITY = '01234567'


def compose(first, second):
    return ''.join(second[int(i)] for i in first)


def target(rng, sizes):
    keys = rng.sample(IDENTITY, 8)
    table = list(IDENTITY)
    for size in sizes:
        cycle, keys = keys[:size], keys[size:]
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            table[int(a)] = b
    return ''.join(table)


def apply(catalog, path):
    value = IDENTITY
    for key in path:
        value = compose(value, catalog[key])
    return value


def pause(split, index):
    """Generate legal histories; only the first returned object crosses the policy boundary."""
    rng = Random(f'r17/{split}/{index}')
    family = FAMILIES[split][index % len(FAMILIES[split])]
    keys = rng.sample(range(100, 999), 400)
    table = {}

    def add(value=None):
        key = str(keys.pop())
        table[key] = value or ''.join(rng.sample(IDENTITY, 8))
        return key

    a, b, c, d, other = [add() for _ in range(5)]
    missing = {a, b, c, d, other}
    tasks, private = [], []
    reasons = list(REASONS)
    rng.shuffle(reasons)
    for reason in reasons:
        goal = target(rng, family)
        pre = [add() for _ in range(rng.randint(1, 3))]
        before = apply(table, pre)
        # Construct a unique certificate via a complementary, already known operator.
        # Randomize position of the new skills; decoys draw from the same skill pool.
        gaps = {'one': [rng.choice([a, b])], 'two': rng.sample([a, b], 2)}.get(reason, [])
        head = gaps + [add() for _ in range(2 - len(gaps))]
        rng.shuffle(head)
        partial = apply(table, pre + head)
        inverse = ''.join(str(partial.index(x)) for x in IDENTITY)
        good = head + [add(compose(inverse, goal))]
        n = rng.randint(8, 10)
        tried = rng.randint(1, 3) if reason != 'forced' else 0
        if reason == 'over_limit':
            # More than TICKS*LIMIT available failures precede the only solution.
            n = tried + TICKS * LIMIT + 2
        moves = []
        for j in range(n):
            while True:
                decoy = []
                pool = [a, b, c, d] if j >= tried and reason != 'over_limit' else []
                for _ in range(2):
                    decoy.append(rng.choice(pool) if pool and rng.random() < .38 else add())
                decoy.append(add())
                if apply(table, pre + decoy) != goal:
                    moves.append(decoy)
                    break
        pos = n if reason == 'over_limit' else rng.randrange(tried, n + 1)
        moves.insert(pos, good)
        done = reason == 'done'
        if done:
            moves[tried], moves[pos] = moves[pos], moves[tried]
            pos = tried
        # The saved trace is a verified prefix followed by a run of failed probes.
        tasks.append(dict(prefix=pre, state=before, goal=goal, candidates=moves,
                          failed=list(range(tried)), solved=pos if done else None,
                          local=[tried, 1 / (1 + tried)]))
        private.append((reason, pos))
    visible = dict(tasks=tasks, known={k: v for k, v in table.items() if k not in missing})
    return json.loads(json.dumps(visible)), private, table, (a, b, other)


def events(keys, table, mode):
    a, b, other = keys
    # (display ID, claimed operator, transition certificate). Labels are not trusted.
    first = [a, a, table[a]]
    second = ['alias', b, table[b]]
    unrelated = [other, other, table[other]]
    fake = [a, a, table[a][::-1]]
    pair = {
        'none': [], 'irrelevant': [(1, unrelated)], 'lookalike': [(1, [a, other, table[other]])],
        'forged': [(1, fake)], 'one': [(1, first)], 'both': [(1, first), (2, second)],
        'delayed': [(2, first), (3, second)], 'reverse': [(1, second), (2, first)],
    }[mode]
    return [dict(pair).get(i) for i in range(TICKS)]


def validate(event, reference):
    if not event:
        return None
    _, op, certificate = event
    if op in reference and certificate == reference[op]:
        return op
    return None


def available(task, known, restart=False):
    skip = set() if restart else set(task['failed'])
    return [i for i, path in enumerate(task['candidates'])
            if i not in skip and all(key in known for key in path)]


def view(task, known, event, accepted, local):
    """Structural cues only: no goal equality test, answer index, reason or future event."""
    ready = available(task, known)
    paths = task['candidates']
    pending = [set(path) - known.keys() for i, path in enumerate(paths) if i not in task['failed']]
    literal = bool(event and any(event[0] in p for p in paths))
    new = [i for i in ready if accepted in paths[i]]
    immediate = sum(i in new for i in ready[:LIMIT])
    failures, progress = local
    return [1., float(bool(ready)), len(ready) / 12, len(new) / 4, immediate / LIMIT,
            sum(len(g) == 1 for g in pending) / 12, sum(len(g) == 2 for g in pending) / 12,
            len(task['prefix']) / 3, float(literal), failures / 8, progress]


def update(task, plan, known):
    for i in plan:
        result = task['state']
        for k in task['candidates'][i]:
            result = compose(result, known[k])
        if result == task['goal']:
            task['solved'] = i
            task['local'] = [0, 1.]
            return True
        task['failed'].append(i)
        task['local'][0] += 1
        task['local'][1] = 1 / (1 + task['local'][0])
    return False
