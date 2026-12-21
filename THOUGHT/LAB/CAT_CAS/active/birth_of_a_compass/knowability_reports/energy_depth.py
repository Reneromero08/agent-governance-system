"""Post-score proof check for the twelve escapes. No additional learner runs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_energy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving primitive actions and a closure test from measured operator identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from audit_energy import CASES, HERE, devices, LETTERS
from audit_echo import inner
from echo import ZERO


def distances(graph, blocked=None):
    queue, depth = [0], {0: 0}
    for j in queue:
        for v in graph[j]:
            if v != blocked and v not in depth:
                queue.append(v)
                depth[v] = depth[j]+1
    return depth


def check(row, w):
    graph = [set() for _ in range(w.n)]
    for op in w.ops.values():
        for end, terms in enumerate(op):
            for start, _, _ in terms:
                graph[start].add(end)
    depths = distances(graph)
    r = row['arms']['live']
    coords, verified = [0], {0: 0}
    states = [w.vector('')]
    for i, step in enumerate(r['events'], 1):
        assert step['kind'] == 'escape'
        j, a = step['j'], LETTERS[step['index']]
        parent = coords[j]
        recipe = r['recipes'][i][0]
        prefix, = r['recipes'][j][0]
        assert recipe == {prefix+a: '1'}
        v = w.vector(prefix+a)
        new = [k for k, z in enumerate(v) if z and k not in coords]
        child, = new
        residual = tuple(z if k == child else ZERO for k, z in enumerate(v))
        assert str(inner(residual, residual)) == step['residual']
        assert all(not inner(x, residual) for x in states)
        assert child in graph[parent] and parent != child
        necessary = j == 0 or child not in distances(graph, parent)
        if necessary and j in verified and depths[child] == verified[j]+1:
            verified[i] = depths[child]
        print('  site', child, 'via', parent, 'shortest', depths[child],
              'parent necessary', necessary, 'chain', verified.get(i))
        coords.append(child)
        states.append(v)
    assert set(coords) == set(depths) and len(coords) == r['rank']
    print('dimension', w.n, 'verified depth', max(verified.values()),
          'accepted', len(verified)-1, 'of', len(coords)-1)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    key, name, seed, dims = CASES[-1]
    rows = [row for row in map(json.loads, (HERE/'energy_stream.jsonl').read_text().splitlines())
            if row.get('key') == key and 'arms' in row]
    for row, (w, _) in zip(rows, devices(key, name, seed, dims), strict=True):
        assert row['n'] == w.n
        check(row, w)
