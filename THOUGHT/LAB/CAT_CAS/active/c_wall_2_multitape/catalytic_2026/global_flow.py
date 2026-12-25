"""Counting implications lost by a family of proposed row predicates.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_flow
CORE_TARGET: balanced_s5_pingpong and a reversible comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic finite proof reference, no full-core solver
Research-Gate: diagnostic cut costs, restoration controls and board replay
CONSTRUCTION INPUTS: public flags, swap schedule, equality gate and scanner masks
VERIFICATION INPUTS: true endpoint traces, exact counts and S5 core
REPRO: python3 -B global_flow.py --check
"""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from random import Random
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
CATOS = HERE.parents[1]/'birth_of_a_compass/neon_compass_aids/catos/v4/frontier'
BOARD = CATOS/'catos_v442_four_walls_cross_lab_results.json'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong


def need(ok):
    if not ok:
        raise AssertionError('flow check failed')


def up(x, precision):
    # Dense integer reference for upward rounding to a bounded mantissa.
    drop = max(0, x.bit_length()-precision)
    return ((x+(1 << drop)-1) >> drop) << drop


def schedule(n):
    moves = []
    for i in range(n):
        moves.extend(range(n+i-1, 2*i, -1))
    return moves


def source(n, seed, a, b):
    row = [(seed >> i) & 1 for i in range(2*n)]
    flag = 0
    mid = None
    for c in (a, b):
        swaps = schedule(n)
        for j in swaps:
            row[j], row[j+1] = row[j+1], row[j]
        flag ^= c ^ int(row[::2] == row[1::2])
        for j in reversed(swaps):
            row[j], row[j+1] = row[j+1], row[j]
        end = sum(v << i for i, v in enumerate(row))
        need(end == seed)
        if mid is None:
            mid = flag
    return mid, flag


def losses(n, flip, left, right, prec):
    # DP over pairs of a hypothetical word, counting unequal vs equal.
    # Each two-bit block has two equal and two unequal possibilities.
    accept = lambda mask, f: mask >> f & 1
    rnd = lambda x: up(x, prec)
    diff, eq = 0, 1
    for _ in range(n):
        diff, eq = rnd(rnd(4*diff)+rnd(2*eq)), rnd(2*eq)
    total = 0
    for f in (0, 1):
        for same, weight in enumerate((diff, eq)):
            if accept(left, f) and not accept(right, f ^ flip ^ same):
                total = rnd(total+weight)
    return total


def min_cut(n, a, b, goal, prec):
    # Every predicate on the flag at all positions, including both endpoints.
    rnd = lambda x: up(x, prec)
    d = 1 << (2*n)
    stages = [None]*len(schedule(n))+[a]+[None]*(2*len(schedule(n)))+[b]+[None]*len(schedule(n))
    def best(i, j, x, y):
        if j == i+1:
            c = stages[i]
            if c is None:
                return (x & ~y).bit_count()*d
            return losses(n, c, x, y, prec)
        h = (i+j)//2
        return min(rnd(best(i, h, x, z)+best(h, j, z, y)) for z in range(4))
    # Source predicate is exactly flag=0. Terminal predicate is flag=goal.
    # Cache for dense replay only. The space proof recomputes each call.
    from functools import lru_cache
    best = lru_cache(None)(best)
    return best(0, len(stages), 1, 1 << goal)


def fixture(n):
    d = 1 << (2*n)
    count = 0
    for a, b in product(range(2), repeat=2):
        rare = 0
        for seed in range(d):
            mid, answer = source(n, seed, a, b)
            need(answer == a ^ b)
            rare += mid != a
            count += 1
        need(rare == 1 << n)
    cuts = []
    for goal in (0, 1):
        exact = min_cut(n, 1, 0, goal, 2*n+12)
        rounded = min_cut(n, 1, 0, goal, 4)
        need(exact == (d if goal == 0 else 2*rare))
        need(exact <= rounded and (rounded < d) == (goal == 1 and n > 1))
        cuts.append([exact, rounded])
    return dict(n=n, seeds=d, runs=count, rare=rare, cuts=cuts,
                steps=4*len(schedule(n))+2)


def cycle(p):
    seen, sizes = set(), []
    for i in range(5):
        if i not in seen:
            j, k = i, 0
            while j not in seen:
                seen.add(j)
                k += 1
                j = p[j]
            sizes.append(k)
    return tuple(sorted(sizes, reverse=True))


def characters(p):
    v = p.count(1)-1
    parity = (-1)**(5-len(p))
    square = p.count(1)+2*p.count(2)-1
    a = (v*v+square)//2-1-v
    return [1, parity, v, v*parity, a, a*parity, (v*v-square)//2]


def s5_rows():
    for seed in range(65536):
        x = tuple(seed >> i & 1 for i in range(16))
        q, row = oracle_balanced_s5_pingpong(x, 8)
        end, output = oracle_balanced_s5_pingpong(x, 16)
        sgn = characters(cycle(S5.perms[end]))[1]
        yield q, sum(row) % 2, int(sgn < 0), output[0], sum(output) % 2


def census(rows):
    tables = [[0]*7 for _ in range(240)]
    for q, z, a, b, c in rows:
        dst = tables[2*q+z]
        for i, val in enumerate((1, a, b, c, a*b, b*c, c*a)):
            dst[i] += val
    return tables


def analyze(bins):
    ct = [cycle(p) for p in S5.perms]
    names = ['1_triv', '1_sgn', '4_std', '4_stds', '5_irrep', '5_irreps', '6_irrep']
    targets = ['end_sgn', 'end_b0', 'end_par']
    total = sum(row[0] for row in bins)
    stats = []
    for target, label in enumerate(targets, 1):
        positives = sum(row[target] for row in bins)
        best = (0.0, '')
        for col, name in enumerate(names):
            for mix in range(2):
                sx = sxx = sxy = 0
                for i, row in enumerate(bins):
                    v = characters(ct[i//2])[col]*(-1 if i%2 and mix else 1)
                    sx += v*row[0]
                    sxx += v*v*row[0]
                    sxy += v*row[target]
                den = (sxx*total-sx*sx)*positives*(total-positives)
                if den:
                    corr = abs(sxy*total-sx*positives)/sqrt(den)
                    best = max(best, (corr, f'{name}*par^{mix}->{label}'))
        costs = []
        for mode in range(3):
            counts = defaultdict(lambda: [0, 0])
            for i, row in enumerate(bins):
                key = (0, (ct[i//2], i%2), i)[mode]
                counts[key][0] += row[0]-row[target]
                counts[key][1] += row[target]
            costs.append(sum(min(pair) for pair in counts.values()))
        stats.append(dict(target=label, errors=costs, max_corr=best[0], mode=best[1]))
    return stats


def control():
    # Four admissible starts. All four can share a bad edge after erasure.
    merged = [(i, 0, 1) for i in range(4)]
    bad = {(p[1], p[2]) for p in merged}
    need(len(bad) == 1 < len(merged))
    # Injection with exceptional verdict, defeating an every-seed claim.
    answers = [0, 0, 0, 1]
    need(sum(answers) == 1 and len(set(answers)) == 2)
    return dict(merged_edges=len(bad), distinct_seeds=len(merged), minority=sum(answers),
                dummy_cost=[1 << d for d in range(6)])


if __name__ == '__main__':
    need(sys.argv[1:] in (['--preview'], ['--record'], ['--check']))
    for h, b, fn in product(range(120), range(2), (S5.step_lr, S5.step_rl)):
        p, _ = fn(h, b)
        sign = lambda i: characters(cycle(S5.perms[i]))[1]
        need(sign(p) == sign(h)*(-1)**b)
    runs = [fixture(i) for i in range(1, 9)]
    rng = Random(42)
    for w in (4, 6, 8, 12):
        for _ in range(3000*w):
            rng.randint(0, 1)
    rows = list(s5_rows())
    sample = [rows[sum(rng.randint(0, 1) << j for j in range(16))] for _ in range(3000)]
    sampled = analyze(census(sample))
    best = max(sampled, key=lambda d: d['max_corr'])
    board = json.loads(BOARD.read_text())['wall_a_cwall2_cwall3']
    reported = board['c_wall_2_s5_spectral_audit']['mid_to_final_irrep_decay'][4]
    need(reported['w'] == 16 and reported['best_mode'] == best['mode'] and
         reported['max_irrep_joint_corr'] == round(best['max_corr'], 4))
    bins = census(rows)
    data = dict(source={p.name: sha256(p.read_bytes()).hexdigest() for p in
                        (Path(__file__), CORE/'core_wall2_harness.py', BOARD)},
                controls=control(), flow=runs, sample=sampled, full=analyze(bins),
                bins_sha256=sha256(json.dumps(bins).encode()).hexdigest())
    result = json.dumps(data, indent=2, sort_keys=True)+'\n'
    path = HERE/'global_flow.json'
    if '--record' in sys.argv:
        with path.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(path.read_text() == result)
    print(data['sample'], data['full'], runs[-1])
