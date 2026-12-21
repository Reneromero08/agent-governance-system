"""Post-run certificate of the depth bound using only sealed tables and cuts.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_questions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choosing informative experiments to recover a measurement partition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    assert __debug__
    fit = json.loads((HERE/'questions_fit.json').read_bytes())
    report = json.loads((HERE/'questions_capability.result.json').read_bytes())
    assert fit['programs']['live'] == fit['programs']['greedy']
    root = fit['programs']['live']['q']
    assert root == [0, [3, 12], [5, 10]]
    masks = fit['cuts']
    for s in report['strata'].values():
        assert all(o['cuts'] == masks and o['maximum'] == 13 for o in s['oracles'])
    roots = [m if m.bit_count() == 8 else m ^ 32767 for m in masks if m.bit_count() in (7, 8)]
    assert len(roots) == 3
    for eight in roots:
        assert all((m & eight).bit_count() != 4 for m in masks)
    fixed, depths = set(), Counter()
    for device in fit['source']:
        t = device[0]
        one = (1, 2, 4, 8)
        fixed.add(tuple(t[x] == t[y] for x, y in combinations(one, 2)))
        match = sorted([t[3], t[12]]) == sorted([t[5], t[10]])
        assert match == (t[1] == t[8] or t[2] == t[4])
    assert len(fixed) == 15
    with (HERE/'questions_stream.jsonl').open() as f:
        for line in f:
            _, j, truth, rows = json.loads(line)
            assert truth == fit['source'][j % 15]
            path = rows['live']['path']
            assert path[0][:3] == root and all(q[0] == 0 for q in path)
            assert rows['live']['result'] == truth[0]
            depths[len(path)] += 1
    assert depths == {3: 48, 4: 264, 5: 48}
    print('No four-deep tree. Five adaptive and six fixed suffice. Live depths:', depths)


if __name__ == '__main__':
    check()
