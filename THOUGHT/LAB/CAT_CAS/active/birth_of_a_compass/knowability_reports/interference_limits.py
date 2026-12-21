"""Two post-census counterexamples. No fitting or changes to the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_interference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-calibrated interference and transfer across invisible transitions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from audit_interference import (HERE, cases, Instrument, SETTINGS, echo, plant,
                                learn, mix, receipt, QQ_I, I, actual)


def single_survivor(read, measure):
    # Deliberately restricted to a sole surviving continuation.
    c = measure(None, None)
    a, b = measure('', None)-c, measure(None, '')-c
    r = measure('', '')-c-a-b
    p = ''
    for _ in range(128):
        positive = [p+k for k in '0123' if measure(p+k, None) != c]
        if len(positive) != 1:
            return None
        p, = positive
        h = read(p)
        if h.y:
            # Unit survivor on these paths.
            return p, (measure('', p)-c-a-b-r*QQ_I(h.x))/QQ_I(h.y)
    return None


def mirror(w, setting):
    # Conjugate the new world and the rig together. The unknown input
    # is admissible in the task, outside the original +i instance recipe.
    matrices = []
    for op in w.ops.values():
        a = [[plant.Z]*w.n for _ in range(w.n)]
        for i, row in enumerate(op):
            for j, x, y in row:
                a[i][j] = (x, -y)
        matrices.append(a)
    c, l, r = setting
    m = Instrument(plant.Plant(matrices, None), (c, echo.flip(l), echo.flip(r)))
    m.unknown[0] -= I+I
    return m


def main():
    rows = map(json.loads, (HERE/'interference_stream.jsonl').read_text().splitlines())
    memory = {}
    lost = 0
    for row, (index, kind, w) in zip(rows, cases(), strict=True):
        setting, name = SETTINGS[index], row['rig']
        old = row['arms']['live']
        if kind == 'signal':
            m = Instrument(w, setting)
            p, t = single_survivor(m.read, m.measure)
            assert p == old['witness']['word'] and t == actual(setting, False)[4]
            assert m.pairs+m.lamp == 5*w.n+5 and m.cost == 5*w.n*(w.n+1)+2*w.n
            print('norm path', name, p, 'odd', t, 'reads', m.pairs+m.lamp, 'ops', m.cost)
        # Use identical learned state up to the point of each intervention.
        if kind == 'silent':
            m = mirror(w, setting)
            before = {key: value.copy() for key, value in memory.items()}
            r = learn(m.read, m.measure, name, before)
            assert r['status'] == 'certified' and r['prep'] == old['prep']
            assert receipt(m, r)['digest'] == old['digest']
            assert list(map(str, r['mixture'])) == old['mixture']
            physical = [m.w.vector(p) for p in r['prep']]
            assert mix(physical, r['mixture']) != tuple(m.unknown)
            assert mix(physical, [echo.flip(x) for x in r['mixture']]) == tuple(m.unknown)
            lost += 1
            continue
        m = Instrument(w, setting)
        r = learn(m.read, m.measure, name, memory)
        assert receipt(m, r)['digest'] == old['digest']
    assert lost == 12
    print('unannounced reversal, identical transcripts and wrong mixtures', lost)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
