"""One matched local test of the QCH broadcast against GLOBAL_VOTES.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_qch_vote
CORE_TARGET: immutable coupled S5 with a matched A5 group control
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: exact sign calculation, no quantum speed benchmark
Research-Gate: diagnostic matched vote and sign controls
CONSTRUCTION INPUTS: previous certified writes, source transitions and four shifts
VERIFICATION INPUTS: public group tables and separate direct tape executions
REPRO: python3 -B -W error global_qch_vote.py --check
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PLAN = "88189ebef6e362dac920565b24eb8ecf42edbefb5347499e9a64718643ab2483"
sys.path.insert(0, str(ROOT.parent / "moonshot_core"))
import core_wall2_harness as core

SHIFTS = (0, 4, 2, 6)


def ch(mask, word):
    return (-1)**((mask & word).bit_count())


def gain(pattern, pair, z):
    return sum(4**(2-(v ^ pair).bit_count()) * ch(z, v ^ pair) *
               (-1)**((pattern >> v ^ pattern >> pair) & 1) for v in range(4))


def theory():
    counts = []
    for pattern in range(16):
        worst = [min(gain(pattern, pair, z) for pair in range(4)) for z in range(4)]
        counts.append(worst)
        for pair in range(4):
            assert sum(gain(pattern, pair, z) for z in range(4)) == 64
    assert list(map(min, zip(*counts))) == [7]*4
    inversions = bad_undo = 0
    for seed, delta, z in product(range(8), SHIFTS, range(4)):
        m = z | ((z.bit_count() & 1) << 2)
        bank = seed ^ delta
        amplitude = ch(m, bank)
        bank ^= delta
        amplitude *= ch(m, bank)
        assert bank == seed and amplitude == ch(m, delta)
        inversions += int(amplitude == -1)
        bad_undo += int((seed ^ delta) != seed)
    return dict(worst_by_table=counts, changed_origin_signs=inversions,
                missing_inverse=bad_undo, averaged_and_screened=16, denominator=64)


def closure(group):
    generators = (group.gL0, group.gL1, group.gR0, group.gR1)
    current = {0}
    while True:
        larger = current | {group.mul[x][g] for x in current for g in generators}
        if larger == current:
            return current
        current = larger


def direct(g, rows):
    # Independent control using explicit permutation composition, no bundle access.
    if g is core.S5:
        return core.oracle_coupled_2tape_nonoblivious(*rows, len(rows[0])**2)
    w = len(rows[0])
    p = tuple(range(5))
    data = list(map(list, rows))
    a, b, d, e, r = 0, w-1, 1, -1, 0
    for t in range(w*w):
        x, y = data[0][a], data[1][b]
        left = (1, 0, 3, 2, 4) if x ^ y else (1, 2, 3, 4, 0)
        p = tuple(p[i] for i in left)
        u = x ^ y ^ int((p[0] > p[1] and p[2] != 2) or p[3] == 0)
        right = (0, 3, 4, 1, 2) if y ^ u else (1, 2, 0, 3, 4)
        p = tuple(p[i] for i in right)
        v = y ^ u ^ int((p[4] > p[3] and p[1] != 1) or p[2] == 4)
        q = g.index[p]
        data[0][a], data[1][b] = u, v
        if t % max(2, w//2) == 0 and q & 7 == 3:
            d, r = -d, r+1
        if t % max(2, w//2) == 1 and (q >> 2) & 7 == 5:
            e, r = -e, r+1
        if u == q & 1:
            if not 0 <= a+d < w:
                d, r = -d, r+1
            a += d
        if v == (q >> 1) & 1:
            if not 0 <= b+e < w:
                e, r = -e, r+1
            b += e
    return q, *map(tuple, data), r


def tag(bank, tick):
    low = 3 * (bank >> 2)
    return (bank & 3) ^ low ^ (tick & 3)


def bundle(g, state, pair, tick, w):
    """Encode the same event layout as GLOBAL_VOTES, with the group explicit."""
    q, h, j, a, b, turns = state
    y = pair >> 1
    q, u = g.step_lr(q, (pair & 1) ^ y)
    q, v = g.step_rl(q, y ^ u)
    pos, d = [h, j], [a, b]
    for i, written in enumerate((u, v)):
        requested = ((q & 7) == 3, (q >> 2 & 7) == 5)[i]
        if requested and tick % max(2, w//2) == i:
            turns += 1
            d[i] *= -1
        if written != (q >> i & 1):
            continue
        if pos[i]+d[i] not in range(w):
            turns += 1
            d[i] *= -1
        pos[i] += d[i]
    bits = w.bit_length()
    directions = int(d[0] > 0)+2*int(d[1] > 0)
    compact = pos[0] + (pos[1] << bits) + ((directions+4*turns) << (2*bits))
    return pair + 4*u + 8*v + 16*q + (compact << 11)


def decode(code, width):
    size = width.bit_length()
    mask = (1 << size)-1
    head, word = (code >> 4) & 127, code >> 11
    p = word >> (2*size)
    return (head, word & mask, (word >> size) & mask, 2*(p & 1)-1,
            2*((p >> 1) & 1)-1, p >> 2)


def evaluate(g, rows, seed, stats, minima, observed):
    w = len(rows[0])
    ctrl = [(0, 0, w-1, 1, -1, 0)]
    bank = seed
    data = list(map(list, rows))
    bits = 13+2*w.bit_length()+(4*w*w).bit_length()

    def request(t, h, x):
        if w == 2:
            for k in range(t-1, -1, -1):
                if ctrl[k][1+h] == x:
                    stats["recursive_requests_per_arm"] += 1
                    return ask(k) >> (2+h) & 1
            stats["initial_symbol_reads_per_arm"] += 1
            return rows[h][x]
        stats["direct_row_reads_per_arm"] += 1
        return data[h][x]

    def ask(t):
        nonlocal bank
        start = bank
        f = [bundle(g, ctrl[t], v, t, w) for v in range(4)]
        ballots = []
        for delta in SHIFTS:
            bank ^= delta
            v = tag(bank, t)
            x = sum(request(t, h, ctrl[t][1+h]) << h for h in range(2))
            assert bank == start ^ delta
            before = bank
            bank ^= delta
            assert bank == start
            signed = []
            for z in range(4):
                m = z | ((z.bit_count() & 1) << 2)
                comm = ch(m, before)*ch(m, bank)
                calibrated = comm*ch(z, tag(bank, t) ^ x)
                assert calibrated == ch(z, v ^ x)
                signed.append(calibrated)
            assert sum(signed) == 4*int(v == x)
            ballots.append((v, x, signed))
            stats["ballots_per_arm"] += 1
        assert {v for v, _, _ in ballots} == set(range(4))
        assert len({x for _, x, _ in ballots}) == 1
        truth = f[x]
        # Repeated calls with different incoming loans permute the ballots.
        # The reference parity just proved equality on each occurrence.
        key = (tuple(ctrl[t]), t, x, w)
        if key not in observed:
            decoded = [0]*6
            for j in range(bits):
                pattern = sum(((y >> j) & 1) << v for v, y in enumerate(f))
                raw = [sum(4**(2-(v ^ x).bit_count()) * phase[z] *
                           (-1)**(f[v] >> j & 1)
                           for v, _, phase in ballots) for z in range(4)]
                direct_screen = sum(16*int(v == x)*(-1)**(f[v] >> j & 1)
                                    for v, _, _ in ballots)
                assert sum(raw) == 4*direct_screen
                for arm, value in enumerate(raw+[sum(raw), direct_screen]):
                    assert value
                    decoded[arm] |= int(value < 0) << j
                scores = [a*(-1)**(truth >> j & 1) for a in raw]
                assert scores == [gain(pattern, x, z) for z in range(4)]
                assert min(scores) > 0 and sum(scores) == 64
                for z in range(4):
                    minima[z] = min(minima[z], scores[z])
                stats["unique_event_bit_tests"] += 1
            assert all(answer == truth for answer in decoded)
            observed[key] = decoded[0]
        return observed[key]

    for t in range(w*w):
        i, j = ctrl[-1][1:3]
        answer = ask(t)
        ctrl.append(decode(answer, w))
        data[0][i] = answer >> 2 & 1
        data[1][j] = answer >> 3 & 1
    assert bank == seed
    stats["restored"] += 1
    return ctrl[-1][0], *map(tuple, data), ctrl[-1][-1]


def paired(g):
    stats, minima, observed = Counter(), [65]*4, {}
    rng = Random(260243)
    cases = [(x[:2], x[2:]) for x in product((0, 1), repeat=4)]
    for w in (3, 5):
        for _ in range(8):
            cases.append(tuple(tuple(rng.randrange(2) for _ in range(w)) for _ in range(2)))
    stages = []
    for index, rows in enumerate(cases):
        actual = direct(g, rows)
        for seed in range(8):
            assert evaluate(g, rows, seed, stats, minima, observed) == actual
        if index in (15, 31):
            stages.append(dict(stats, observed=len(observed), worst=minima.copy()))
            stats, minima, observed = Counter(), [65]*4, {}
    return stages


def main():
    if not __debug__:
        raise SystemExit("assertions required")
    raw = (ROOT/"GLOBAL_QCH_VOTE.md").read_bytes()
    assert sha256(raw.split(b"\n## Result\n")[0].rstrip()+b"\n").hexdigest() == PLAN
    a5 = core.S5Group()
    a5.gL1 = a5.index[(1, 0, 3, 2, 4)]
    a5.gR1 = a5.index[(0, 3, 4, 1, 2)]
    assert len(closure(core.S5)) == 120 and len(closure(a5)) == 60
    h = lambda path: sha256(Path(path).read_bytes()).hexdigest()
    result = dict(plan=PLAN, source=h(__file__), previous=h(ROOT/"global_votes.py"),
                  oracle=h(core.__file__), general=theory(), S5=paired(core.S5), A5=paired(a5))
    text = json.dumps(result, sort_keys=True, indent=2)+"\n"
    file = ROOT/"global_qch_vote.json"
    if sys.argv[1:] == ["--check"]:
        assert file.read_text("ascii") == text
    elif sys.argv[1:] == ["--write"]:
        with file.open("x", encoding="ascii") as out:
            out.write(text)
    else:
        raise SystemExit("choose --check or --write")
    print("Worst numerators, denominator 64", {k: [s["worst"] for s in result[k]]
                                                    for k in ("S5", "A5")})


if __name__ == "__main__":
    main()
