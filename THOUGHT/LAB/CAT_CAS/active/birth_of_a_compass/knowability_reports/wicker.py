"""Learn error instruments on recovered counts. Only scalar requests touch the new block.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from base64 import b64encode
from collections import Counter
from itertools import combinations
from struct import pack

WIDTH, N = 16, 512
ARMS = ('live', 'direct', 'pool', 'raw', 'lookup', 'fallback')


def schedule(history):
    mask, order = 0, []
    while len(order) < WIDTH:
        def size(j):
            return len({x & (mask | (1 << j)) for x in history}), j
        bit = min((i for i in range(WIDTH) if i not in order), key=size)
        order.append(bit)
        mask |= 1 << bit
    return order


def raw_wires(history):
    # Multiplicities matter. Represent a repeated pattern by adjacent bits.
    wires = [0]*WIDTH
    offset = 0
    for x, count in sorted(history.items()):
        bits = ((1 << count)-1) << offset
        for j in range(WIDTH):
            if x >> j & 1:
                wires[j] |= bits
        offset += count
    return wires, (1 << offset)-1


def fit(wires, full, available, target):
    """Fit each fan-in by cell majorities. The first minimizer wins."""
    best = None
    work = 0
    for n in range(3):
        for ids in combinations(sorted(available), n):
            groups = [full]
            for i in ids:
                groups = [g & ~wires[i] for g in groups]+[g & wires[i] for g in groups]
            work += 1
            answer, lut = 0, 0
            for j, g in enumerate(groups):
                if 2*(g & wires[target]).bit_count() > g.bit_count():
                    answer |= g
                    lut |= 1 << j
            error = answer ^ wires[target]
            loss = error.bit_count()
            if best is None or loss < best[0]:
                best = loss, list(ids), lut, error
    return list(best[:3]), best[3], work


def design(history, arm, order):
    wires, full = raw_wires(history)
    gates, work, mask = [], 0, 0
    for j, bit in enumerate(order):
        available = order[:j]+(list(range(WIDTH, WIDTH+j)) if arm == 'live' else [])
        if arm in ('raw', 'fallback', 'live'):
            gate, err, effort = fit(wires, full, available, bit)
            work += effort
            if arm == 'live':
                wires.append(err)
        else:
            gate = [wires[bit].bit_count(), [], 0]
        lookup = []
        if arm in ('lookup', 'fallback'):
            totals = Counter()
            for x, count in history.items():
                totals[x & mask] += count if x >> bit & 1 else -count
            lookup = [[x, int(v > 0)] for x, v in sorted(totals.items())]
        gates.append(dict(bit=bit, gate=gate, lookup=lookup))
        mask |= 1 << bit
    return dict(gates=gates, fits=work)


def predict(program, word):
    # All but the final predicate reference only previous raw inputs.
    values = word
    mask = 0
    for j, node in enumerate(program):
        _, ids, lut = node['gate']
        cell = sum(((values >> wire) & 1) << k for k, wire in enumerate(ids))
        guess = (lut >> cell) & 1
        bit = node['bit']
        if j == len(program)-1:
            if node['lookup']:
                guess = dict(node['lookup']).get(word & mask, guess)
            return guess
        values |= (((word >> bit) & 1) ^ guess) << (WIDTH+j)
        mask |= 1 << bit


def count_step(prefix, program, sensor, direct=False):
    keys = sorted(prefix)
    masses = [0]
    for k in keys:
        masses.append(masses[-1]+prefix[k])
    prefix_guess = [predict(program, k) for k in keys]
    ask = sensor(keys, program)
    transcript = bytearray()
    ones = [0]*len(keys)

    def buy(lo, hi):
        count = int(ask(lo, hi))
        transcript.extend(pack('<HHH', lo, hi, count))
        return count

    def localize(lo, hi, errors):
        total = masses[hi]-masses[lo]
        assert 0 <= errors <= total
        if hi-lo == 1:
            ones[lo] = total-errors if prefix_guess[lo] else errors
        elif errors == 0 or errors == total:
            for i in range(lo, hi):
                ones[i] = prefix[keys[i]] if prefix_guess[i] ^ int(errors == total) else 0
        else:
            mid = (lo+hi)//2
            left = buy(lo, mid)
            localize(lo, mid, left)
            localize(mid, hi, errors-left)

    if direct:
        for j in range(len(keys)):
            localize(j, j+1, buy(j, j+1))
    else:
        localize(0, len(keys), buy(0, len(keys)))
    grown = {}
    bit = 1 << program[-1]['bit']
    for key, count in zip(keys, ones):
        if count:
            grown[key | bit] = count
        if count < prefix[key]:
            grown[key] = prefix[key]-count
    return grown, b64encode(transcript).decode('ascii')


def recover(history, arm, sensor):
    order = schedule(history)
    program = design(history, arm, order)
    steps, prefix = [], {0:N}
    for i in range(WIDTH):
        prefix, trace = count_step(prefix, program['gates'][:i+1], sensor, arm == 'direct')
        steps.append(trace)
    return dict(program=program, steps=steps, output=sorted(map(list, prefix.items())))
