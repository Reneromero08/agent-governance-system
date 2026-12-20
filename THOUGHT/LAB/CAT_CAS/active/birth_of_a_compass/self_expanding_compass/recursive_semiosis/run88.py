"""Reader 88. Build future tests from observed contradictions.

FRAME: bridge
CONSTRUCTION INPUTS: aligned reset rows of binary lamp readings
VERIFICATION INPUTS: hidden transitions and fresh repair requests
CARRIER: catalytic_tape
REPRO: python3 -B run88.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer a recursively constructed vocabulary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic simulation, no reversible hardware claim
"""
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
GATE = HERE.parents[4] / '_research/gates/compass-semiosis'
ARMS = ('split', 'breadth', 'random', 'new0', 'new1', 'one')
DOCKS = range(20)


def learn(read, arm, rng):
    cols = {'': read('')}
    queue = ['0', '1']
    old = list(zip(cols['']))
    witnesses = {}
    spent = 0
    while queue and len(cols) < 41:
        w = queue.pop(rng.randrange(len(queue)) if arm == 'random' else 0)
        if spent + len(w) > 420:
            break
        spent += len(w)
        col = read(w)
        first = {}
        for i, key in enumerate(old):
            j = first.setdefault(key, i)
            if col[i] != col[j]:
                witnesses[w] = [j, i]
                break
        grow = arm in ('random', 'breadth') or (arm == 'split' and w in witnesses)
        if arm.startswith('new'):
            target = int(arm[-1])
            grow = any(x == target and target not in old[i] for i, x in enumerate(col))
        if grow:
            queue.extend(a+w for a in '01')
        cols[w] = col
        old = [s+(v,) for s, v in zip(old, col)]
    return cols, witnesses, not queue


def decode(cols):
    # All measurements available to every arm. Match partial successor rows.
    words = list(cols)
    sig = list(zip(*cols.values()))
    graph = {}
    for i, s in enumerate(sig):
        if s in graph:
            continue
        graph[s] = []
        for a in '01':
            known = [(k, cols[a+w][i]) for k, w in enumerate(words) if a+w in cols]
            graph[s].append(min(t for t in sig if all(t[k] == v for k, v in known)))
    return sig, graph


def command(model, start, prefix, goal):
    sig, graph = model
    s = sig[start]
    for a in prefix:
        s = graph[s][int(a)]
    q = deque([(s, '')])
    seen = {s}
    while q:
        s, w = q.popleft()
        if s[0] == goal:
            return w
        for a, t in enumerate(graph[s]):
            if t not in seen:
                seen.add(t)
                q.append((t, w+str(a)))
    return ''


def run(seed, mixed):
    rng = Random(seed)
    cycle = rng.sample(DOCKS, 20)
    forward = dict(zip(cycle, cycle[1:]+cycle[:1]))
    moves = [forward, rng.sample(DOCKS, 20) if mixed else list(DOCKS)]
    lit = set(rng.sample(DOCKS, 4))

    def step(i, w):
        for a in w:
            i = moves[int(a)][i]
        return i

    def read(w):
        return tuple(int(step(i, w) in lit) for i in DOCKS)

    logs = {}
    models = {}
    for arm in ARMS:
        cols, splits, done = learn(read, arm, Random(seed+20000))
        sig, graph = models[arm] = decode(cols)
        logs[arm] = dict(words=list(cols), classes=len(graph),
                         pulses=20*sum(map(len, cols)))
        if arm == 'split':
            assert done
            for i in DOCKS:
                for a in range(2):
                    assert graph[sig[i]][a] == sig[moves[a][i]]
            # Independent witness replay, including the pair's entire prior row.
            for w, (i, j) in splits.items():
                assert not w[1:] or w[1:] in splits
                for v in cols:
                    if v == w:
                        break
                    assert (step(i, v) in lit) == (step(j, v) in lit)
                assert (step(i, w) in lit) != (step(j, w) in lit)
            logs[arm].update(splits=splits, columns=[''.join(map(str,c)) for c in cols.values()])
    reverse = decode(learn(lambda w: read(w)[::-1], 'split', Random(seed))[0])
    tasks = Random(seed+10000)
    cases = [(tasks.randrange(20), ''.join(tasks.choices('01', k=48)), tasks.randrange(2))
             for _ in range(64)]
    for arm, model in models.items():
        cmds = [command(model, *task) for task in cases]
        if arm == 'split':
            assert cmds == [command(reverse, 19-i, w, g) for i,w,g in cases]
        logs[arm]['commands'] = cmds
        logs[arm]['hits'] = ''.join(str(int((step(i, w+c) in lit) == g))
                                    for (i,w,g), c in zip(cases, cmds))
    return logs


def panel(base):
    data = {seed: run(seed, base == 881000) for seed in range(base, base+32)}
    hits = {a: ''.join(d[a]['hits'] for d in data.values()) for a in ARMS}

    def score(a):
        return hits[a].count('1')

    def measure(a):
        rows = [d[a] for d in data.values()]
        return dict(value=score(a), costs={
            'reset readings per machine': 20*max(len(r['words']) for r in rows),
            'switches per machine': max(r['pulses'] for r in rows),
            'terminal switches per task': max(len(w) for r in rows for w in r['commands'])})

    rival = max(ARMS[1:], key=score)
    for a in ARMS:
        print(base, a, measure(a), 'total pulses', sum(d[a]['pulses'] for d in data.values()))
    return data, dict(candidate=measure('split'), baseline=measure(rival),
                      signal=max(0, score('split')-score('one')), noise=0,
                      valid=True, uncertainty=0)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in (['check'], ['record']):
        raise SystemExit('Use python3 -B run88.py check or record with assertions enabled')
    digest = sha256((GATE/'011.plan.json').read_bytes()).hexdigest()
    traces, rows = {}, {}
    for label, base in [('ring88', 880000), ('mixed88', 881000)]:
        traces[label], rows[label] = panel(base)
    result = dict(plan_sha256=digest, trials=['recursive-split88'], rows=rows)
    for path, obj in [(HERE/'traces88.json', traces), (HERE/'pairs88.json', result)]:
        raw = json.dumps(obj, indent=2 if obj is result else None)+'\n'
        if sys.argv[1] == 'record':
            with path.open('x') as f:
                f.write(raw)
        else:
            assert path.read_text() == raw
