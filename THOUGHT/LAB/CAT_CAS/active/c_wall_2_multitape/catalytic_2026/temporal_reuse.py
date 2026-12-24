"""Enumerate exact all-seed temporal protocols and test the S5 transfer.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B temporal_reuse.py --check
MOONSHOT_BRANCH: temporal_reuse
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: two proof witnesses plus the full immutable S5 harness
Research-Gate: diagnostic finite falsification and control replay
CONSTRUCTION INPUTS: two read-only words, public dimensions, initial bank
VERIFICATION INPUTS: parity, equality, original bank, full core oracle
"""
import json
import sys
import runpy
from types import SimpleNamespace
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / 'moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as core
CANDIDATE = CORE/'candidates'/'cand_s5_temporal.py'
if core.check_candidate_ast(CANDIDATE):
    raise ValueError('candidate AST')
trial = SimpleNamespace(**runpy.run_path(str(CANDIDATE)))

OUT = HERE/'temporal_reuse.json'


def need(ok, label):
    if not ok:
        raise ValueError(label)


def dot(a, b, d, k, z, broken=False):
    # A owns pairs (x,u), B owns (y,v). Offset 0 is x or y.
    mask = (1 << d)-1
    p = 0
    for r in range(k+1):
        # A clears x_prev, charges u_prev, displaces by x_next.
        if r:
            z ^= (a >> ((2*r-2)*d)) & mask
            p ^= (z & (a >> ((2*r-1)*d))).bit_count() & 1
        else:
            for j in range(k):
                p ^= (z & (a >> ((2*j+1)*d))).bit_count() & 1
        if r < k:
            z ^= (a >> (2*r*d)) & mask
        # B clears y_prev, charges v_next, displaces by y_next.
        if r and not (broken and r == k):
            z ^= (b >> ((2*r-2)*d)) & mask
        if r < k:
            p ^= (z & (b >> ((2*r+1)*d))).bit_count() & 1
            z ^= (b >> (2*r*d)) & mask
        else:
            for j in range(k):
                p ^= (z & (b >> ((2*j+1)*d))).bit_count() & 1
    return p, z


def ref(a, b, d, k):
    return sum(((a >> i) & 1) * ((b >> (i+d if (i//d)%2 == 0 else i-d)) & 1)
               for i in range(2*d*k)) % 2


def shear(a, b, n, z, fault=False, commute=False):
    # Decode one leaf from the base-4 instruction number. No word table.
    h = (n-1).bit_length()
    p = z & 1
    for rep in range(2):
        for _ in range(2):
            z ^= 2
            for t in range(1 << (2*h)):
                i, j, pos = 0, 1, 0
                for level in range(h-1, -1, -1):
                    side = (t >> (2*level)) & 1
                    mid = 3-i-j
                    if side:
                        i = mid
                    else:
                        j = mid
                    pos = 2*pos + side
                # Little-endian zero extension of inputs above n.
                control = 1 if commute else ((z >> j) & 1)
                z ^= (control & (1 ^ ((a >> pos) & 1))) << i
                z ^= (control & (b >> pos)) << i
        if rep == 0:
            p ^= z & 1
            if fault:
                break
    return p, z


def cases(n, fresh, equality=False):
    if not fresh:
        yield from product(range(1 << n), repeat=2)
        return
    rng = Random(81231+n)
    for _ in range(32):
        x = rng.getrandbits(n)
        yield x, rng.getrandbits(n)
        if equality:
            yield x, x
            yield x, x ^ (1 << rng.randrange(n))


def witnesses():
    pairs, tests = [], []
    for d, k in [(1,1),(1,2),(1,3),(2,1),(2,2),(3,3)]:
        runs = bad = 0
        for a, b in cases(2*d*k, d == 3):
            want = ref(a,b,d,k)
            for z in range(1 << d):
                need(dot(a,b,d,k,z) == (want,z), 'paired transfer')
                bad += dot(a,b,d,k,z,True)[1] != z
                runs += 1
        need(bad > 0, 'unclosed dot')
        pairs.append(dict(d=d, k=k, bits=2*d*k, crossings=2*k+1,
                          runs=runs, broken_returns=bad, fresh=d == 3))
    for n in [1,2,4,8,13]:
        runs = bad = lost = 0
        for a, b in cases(n, n > 4, True):
            for z in range(8):
                need(shear(a,b,n,z) == (int(a == b),z), 'shear')
                bad += shear(a,b,n,z,True)[1] != z
                lost += shear(a,b,n,z,commute=True)[0] != int(a == b)
                runs += 1
        need(bad and lost, 'shear controls')
        tests.append(dict(n=n,runs=runs,broken_returns=bad,commuting_errors=lost,
                          leaf_pairs=4 << (2*(n-1).bit_length()),fresh=n > 4))
    return pairs, tests


def run(x, bank, fault=False):
    meter = core.SpaceMeter()
    answer = trial.evaluate(x,len(x),core.S5,meter,bank,fault)
    meter.assert_balanced()
    return answer


def census():
    checks = []
    for w in [*range(1,9),11,17,33]:
        miss = count = invalid = 0
        for a,b in cases(w, w > 8) if w > 8 else ((i,0) for i in range(1 << w)):
            x = tuple((a >> i) & 1 for i in range(w))
            expected = core.oracle_balanced_s5_pingpong(x,w)
            need(run(x,None) == expected, 'direct')
            for seed in (0,1):
                bank = [seed]
                need(run(x,bank) == expected and bank == [seed], 'S5 return')
                sham = run(x,[seed],True)
                invalid += sham is None
                miss += sham != expected
                count += 1
        need(miss > 0 or w == 1, 'S5 sham')
        checks.append(dict(w=w, exact=count, invalid_head=invalid,omit_second_errors=miss, fresh=w>8))
    return checks


def host(fn):
    result = core.evaluate_balanced_s5_solver(fn)
    heap = [rec.pop('tracemalloc_peak_bytes') for rec in result['records']]
    print('CPython traced bytes, diagnostic only:',heap)
    return result


def main():
    need(sys.argv[1:] in (['--check'],['--record']), 'choose --check or --record')
    sources = [Path(__file__),Path(trial.__file__),Path(core.__file__)]
    need(not core.check_candidate_ast(sources[1]), 'candidate AST')
    data = dict(sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sources})
    data['dot'],data['shear'] = witnesses()
    data['s5'] = census()
    data['trial'] = host(trial.solve_balanced_s5_pingpong)
    data['matched_clean'] = host(trial.evaluate)
    data['core_direct'] = host(core._baseline_direct_s5)
    for key in ('trial','matched_clean','core_direct'):
        need(data[key]['verdict'] == 'PRUNED_NO_SUB_SQRT_SCALING', key)
    for key in ('dot','shear','s5'):
        print(key, sum(t.get('runs',t.get('exact')) for t in data[key]))
    binding = json.loads((HERE/'temporal_replay.json').read_text(encoding='ascii'))
    need(sha256(OUT.read_bytes()).hexdigest() == binding['receipt'], 'stored receipt')
    expected = json.loads(OUT.read_bytes())
    need(expected['sha256'][Path(__file__).name] == binding['original_runner'], 'source')
    expected['sha256'][Path(__file__).name] = binding['replay_runner']
    need(data == expected, 'replay drift')


if __name__ == '__main__':
    main()
