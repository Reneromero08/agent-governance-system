"""Check saved depth certificates by suffix pricing and direct rival replay.

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error stencil_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments
"""
from collections import Counter
import json
from math import ceil, log2

from stencil import ROOT, digest, open_record, pack
from stencil_programs import program

PIN = '8125e2e4874b00b03cb80f2c92b68798e6ba91e6a1f24495342a48e20a923e38'


def check_floor(labels, counts, cap, saved):
    n = len(labels)
    prices = []
    for i in range(n):
        k = len(set(labels[:i]))
        line = [0]
        for j in range(i, n):
            d = j-i
            rows = max(d+bool(k), ceil(log2(1+k+d)))
            if cap:
                rows = max(rows, ceil((k+d)/2))
            line.append(line[-1]+rows)
        prices.append(line)
    # Suffix minimum with exactly r batches remaining.
    tail = [float('inf')]*n+[0]
    answers = []
    for r in range(1, 17):
        tail = [min((cost+tail[i+b] for b, cost in enumerate(line) if b),
                    default=float('inf')) for i, line in enumerate(prices)]+[float('inf')]
        answers.append(tail[0])
    assert answers == saved['floors']
    assert 1+sum(v > sum(counts) for v in answers) == saved['minimum']
    assert saved['strict'] == [i+16 for i in range(0, n-16, 16)
                               if prices[i][32] > sum(counts[i:i+32])]


def read(labels, batch, start):
    return [int(labels[t] in {labels[x] for x in row})
            for t, design in enumerate(batch, start) for row in design]


def check_bank(record, facts):
    labels = record['classes']
    assert len(labels) == 256 and len(record['log']) == 16
    masks = []
    for b, (pin, volume, reply) in enumerate(record['log']):
        s = b*16
        reps = sorted(set(labels[:s]))
        assert reps == [i for i in range(s) if labels[i] == i]
        batch = []
        for d in range(16):
            refs = reps+list(range(s, s+d))
            rows = program('learned', len(reps), d)
            batch.append([[refs[j] for j in q] for q in rows])
        assert digest(pack(batch)) == pin and len(pack(batch)) == volume
        bits = read(labels, batch, s)
        x = sum(v << i for i, v in enumerate(bits))
        assert x.to_bytes(ceil(len(bits)/8), 'little').hex() == reply
        masks.extend(batch)
    counts = list(map(len, masks))
    assert counts == facts['counts'] and sum(counts) == facts['bits']
    for name in ('any', 'three'):
        check_floor(labels, counts, name == 'three', facts['bounds'][name])
    assert len(facts['witnesses']) == 16
    for b, cert in enumerate(facts['witnesses']):
        s = b*16
        fail = next((t for t in range(s, 256) if counts[t] < t-s), None)
        if cert is None:
            assert fail is None
            continue
        t = cert['index']
        assert s == cert['start'] and fail == t and cert['bits'] == counts[t]
        coeff = dict(cert['relation'])
        assert coeff and all(s <= i < t and v for i, v in coeff.items())
        assert all(sum(coeff.get(i, 0) for i in q) == 0 for q in masks[t])
        a = labels[:s]+list(range(s, 256))
        for i, v in coeff.items():
            a[i] = -1 if v < 0 else -2
        other = a.copy()
        a[t], other[t] = -1, -2
        assert any((a[t] == a[i]) != (other[t] == other[i]) for i in range(t))
        assert read(a, masks[s:], s) == read(other, masks[s:], s)


def main():
    assert __debug__
    records = open_record((ROOT/'stencil.holo').read_bytes(), PIN, 'compass.stencil.deploy.v1')
    ledger = json.loads((ROOT/'stencil_ledger.json').read_bytes())
    for family, banks in ledger.items():
        assert len(banks) == 16
        for saved, bank in zip(records[family], banks, strict=True):
            check_bank(saved['learned'], bank['learned'])
        print(family, 'rivals', sum(bool(c) for b in banks for c in b['learned']['witnesses']))
        for name in ('any', 'three'):
            rows = [b['learned']['bounds'][name] for b in banks]
            print(name, Counter(x['minimum'] for x in rows), 'cuts', sum(len(x['strict']) for x in rows))


if __name__ == '__main__':
    main()
