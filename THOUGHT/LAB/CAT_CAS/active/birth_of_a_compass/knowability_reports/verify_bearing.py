"""Independent direct byte models, set projections and witness checks.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
from collections import Counter
from itertools import product
import numpy as np
from audit_vantage import ROOT, open_record, digest


def reference():
    a, b = np.indices((256, 256)).reshape(2, -1)
    f = np.stack([np.maximum(a-b, 0), np.minimum(a+b, 255), np.maximum(a, b),
                  abs(a-b), np.minimum(a, b), 255-abs(a+b-255)])
    raw = [abs(x-y).tobytes() for x in f for y in f]
    keys = list(dict.fromkeys(raw))
    return f, np.array([keys.index(v) for v in raw]).reshape(6, 6)


def decode(hextext, dtype, width):
    return np.frombuffer(bytes.fromhex(hextext), dtype=dtype).reshape(-1, width)


def inspect(row, codes):
    g = row['graph']
    m = len(g)
    full = (1 << m)-1
    w = np.array(list(product(range(6), repeat=5)))
    n = len(w)
    idx = np.arange(n)
    obs = np.stack([codes[w[:, a], w[:, b]] for a, b in g], axis=1)
    # Independent subset census using tuple keys and union of bit masks.
    bits = 1 << w
    sets = np.empty((full+1, n, 5), dtype=int)
    groups = []
    for s in range(full+1):
        columns = [e for e in range(m) if s >> e & 1]
        entries = {}
        keys = np.array([entries.setdefault(x.tobytes(), len(entries))
                         for x in obs[:, columns].copy()])
        unions = np.zeros((len(entries), 5), dtype=int)
        np.bitwise_or.at(unions, keys, bits)
        sets[s] = unions[keys]
        groups.append(keys)
    assert (sets & bits).all()
    fixed = sets == bits
    credits = fixed.sum(axis=2)
    def replay(path):
        assert path.shape == (n, m)
        s = np.zeros(n, dtype=int)
        history = [s.copy()]
        value = 0
        for t, edge in enumerate(path.T):
            assert ((edge < m) | (edge == 255)).all()
            if t:
                assert ((path[:, t-1] != 255) | (edge == 255)).all()
            for mask in np.unique(s):
                # Every branch must agree across its ENTIRE compatible set.
                ids = groups[mask]
                lows = np.full(n, 256)
                highs = np.full(n, -1)
                used = s == mask
                np.minimum.at(lows, ids, edge)
                np.maximum.at(highs, ids, edge)
                assert (lows[ids[used]] == highs[ids[used]]).all()
                assert np.array_equal(used, np.isin(ids, ids[used]))
            buy = edge != 255
            change = 1 << edge[buy].astype(int)
            assert not (s[buy] & change).any()
            s[buy] |= change
            history.append(s.copy())
            value += int(credits[s, idx].sum())
        assert np.array_equal(sets[s, idx], sets[full])
        return dict(value=value, paid=int((path != 255).sum()),
                    peak=int((path != 255).sum(axis=1).max())), np.array(history)

    arms = {}
    for name, data in row['paths'].items():
        path = decode(data, 'u1', m)
        arms[name], history = replay(path)
        if name == 'live':
            live, masks = path, history
    assert arms['optimal']['value'] == row['ceiling'] == max(v['value'] for v in arms.values())
    assert row['paths']['live'] == row['paths']['rename']
    attempts = decode(row['receiver'], '<u2', 7).tolist()
    # Classify dependency only AFTER export and path commitment.
    expected, witnesses = [], []
    lengths = Counter()
    for i, world in enumerate(w):
        acquired = {}
        depth = [0]*5
        for t, e in enumerate(live[i]):
            if e == 255:
                break
            before, after = masks[t:t+2, i]
            u, v = g[e]
            for a, b in ((u, v), (v, u)):
                if a not in acquired or any(b in g[h] for h in live[i, :t]):
                    continue
                ref = world[a]
                reply = obs[i, e]
                answer = sum(1 << j for j in range(6) if codes[ref, j] == reply)
                expected.append([i, t, a, b, ref, reply, answer])
                # A is constant, B is independent of all earlier readings.
                assert sets[before, i, b] == 63 and sets[after, i, b] == answer
                if ref == world[b] or not fixed[after, i, b]:
                    continue
                erased = {j for j in range(6) if reply in codes[:, j]}
                swapped = {j for j in range(6) if codes[world[b], j] == reply}
                assert {ref, world[b]} <= erased and ref in swapped and world[b] not in swapped
                assert fixed[before, i, a] and not fixed[before, i, b]
                if np.any(fixed[:, i, b] & ~fixed[:, i, a]):
                    continue
                start, cut = acquired[a]
                if fixed[full ^ (1 << e), i, b]:
                    continue
                cutset = full ^ (1 << cut)
                if fixed[cutset, i, b]:
                    continue
                same = groups[cutset] == groups[cutset][i]
                rival = np.flatnonzero(same & (w[:, b] != world[b]) & (w[:, a] != ref))[0]
                assert np.flatnonzero(obs[rival] != obs[i]).tolist() == [cut]
                # Exchange the enabling and receiving readings. The final
                # transcript identifies both simultaneously at the last step.
                assert not fixed[after ^ (1 << cut), i, [a, b]].any()
                depth[b] = depth[a]+1
                witnesses.append([i, start, cut, a, t, e, b, rival])
            for j in np.flatnonzero(fixed[after, i] & ~fixed[before, i]):
                acquired[j] = (t, e)
        lengths[max(depth)] += 1
    # Export batches all worlds at each step. Inspection walks one world
    # at a time. Match the original wire order without dropping duplicates.
    assert attempts == sorted(expected, key=lambda packet: (packet[1], packet[0]))
    strict = np.asarray(witnesses, dtype='<u2').reshape(-1, 8)
    return dict(graph=g, arms=arms, attempts=len(attempts), links=len(strict),
                signal=n-lengths[0], depths=dict(sorted(lengths.items())),
                first=strict[:1].tolist(), witnesses=strict.tobytes().hex(),
                final=int(credits[full].sum()), complete=int((credits[full] == 5).sum()),
                branches=row['branches'])


def load():
    data = (ROOT/'bearing.holo').read_bytes()
    return open_record(data, digest(data), 'compass.bearing.v1')


if __name__ == '__main__':
    assert __debug__
    ledger = json.loads((ROOT/'bearing_ledger.json').read_bytes())
    codes = reference()[1]
    for key, panel in load().items():
        checked = [inspect(row, codes) for row in panel]
        assert json.loads(json.dumps(checked)) == ledger[key]['layouts']
        print(key, 'direct projections, actions, transfers and twins verified')
