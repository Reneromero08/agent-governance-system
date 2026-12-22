"""Reconstruct all saved convex obstructions, then check alternate paths.

FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error shelf_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim
"""
from fractions import Fraction as F
from math import isqrt
from pathlib import Path
import re
import json
from hashlib import sha256
from subprocess import check_output

from climb_proof import certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock

HERE = Path(__file__).resolve().parent
UNIT = 1000000
LIMIT = 8*UNIT
N = 192


def restore(row):
    raw = check_output(['git', 'cat-file', 'blob', row['blob']], cwd=HERE)[:8192].lower()
    tokens = re.findall(b'[a-z][a-z0-9_]+', raw)
    vector = {sha256(b' '.join(pair)).digest()[:2] for pair in zip(tokens, tokens[1:])}
    assert len(vector) == row['bins']
    return vector, isqrt(9999**2//len(vector)) if vector else 0


def matrix(files):
    points = [restore(x) for x in files]
    return [[100000000 if i == j else len(v & w)*a*b
             for j, (w, b) in enumerate(points[:N])] for i, (v, a) in enumerate(points)]


def winner(dots, seed, history, weights):
    basis = [seed]+list(dict.fromkeys(history))
    assert all(abs(w) <= LIMIT for w in weights)
    terms = list(zip(basis, [UNIT]+weights, strict=True))
    return max(range(N), key=lambda j: sum(w*dots[i][j] for i, w in terms))


def interval(rows):
    # Each pair (a,b) represents a*x >= b over integer millionths.
    lo, hi = -LIMIT, LIMIT
    for a, b in rows:
        if a > 0:
            lo = max(lo, -((-b)//a))
        elif a < 0:
            hi = min(hi, b//a)
        elif b > 0:
            return None
        if lo > hi:
            return None
    return lo, hi


def constraints(dots, seed, first, target, second=None):
    def diff(i, j):
        return dots[i][target]-dots[i][j]
    for j in range(N):
        yield (diff(first, j), 0 if second is None else diff(second, j),
               int(j < target)-UNIT*diff(seed, j))


def pair(rows):
    # Fourier-Motzkin over y, then exact integrality. Include both box faces.
    rows += [(0, 1, -LIMIT), (0, -1, -LIMIT)]
    lows = [(a, b, c) for a, b, c in rows if b > 0]
    highs = [(a, b, c) for a, b, c in rows if b < 0]
    flat = [(a, c) for a, b, c in rows if not b]
    bounds = interval(flat+[(b*u-v*a, b*w-v*c)
                           for a, b, c in lows for u, v, w in highs])
    if bounds is None:
        return None
    lo, hi = bounds
    for x in [(lo+hi)//2, lo, hi]:
        y = interval((b, c-a*x) for a, b, c in rows)
        if y is not None:
            return x, y[0]
    if hi-lo > 50000:
        return 'unresolved'
    for x in range(lo+1, hi):
        y = interval((b, c-a*x) for a, b, c in rows)
        if y is not None:
            return x, y[0]
    return None


def shortcuts(dots, seed, h):
    a, _, _, target = h[:4]
    options = {}
    for b in range(N):
        avail = interval((x, z) for x, _, z in constraints(dots, seed, a, b))
        if avail is None:
            continue
        assert winner(dots, seed, [a], [avail[0]]) == b
        assert b != target
        if b == a:
            continue
        hit = pair(list(constraints(dots, seed, a, target, b)))
        if isinstance(hit, tuple):
            assert winner(dots, seed, [a, b], list(hit)) == target
        options[b] = [avail, hit]
    assert h[1] in options
    return options


def recompile_ridge(dots, study):
    # Verify an already registered competitor. Thimble supplies elimination.
    # Choosing the ridge equations is human work.
    import thimble
    from audit_graft import digest, open_record, pack
    assert digest(Path(thimble.__file__).read_bytes()) == (
        '8ad9e63fe8bd8ea5ade34ef08c8b23ef7168dad02a7c11a7e39cebc2ce75d92c')
    parent = open_record((HERE/'thimble.holo').read_bytes(),
                         '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563',
                         'compass.thimble.v1')['full']
    cold = next(rule for rule in thimble.programs(True)
                if all(thimble.hit(rule, item['inputs']) for item in parent['corrections']))
    assert pack(cold) == pack(parent['winner'])
    histories, actions, hits = [], [], []
    for seed in range(N, len(dots)):
        h, issued = [], []
        for _ in range(8):
            ids = list(dict.fromkeys(h))
            weights = []
            if ids:
                rows = [[dots[i][j]+5000000*int(i == j) for j in ids]+[dots[seed][i]]
                        for i in ids]
                reduced = thimble.execute(cold, rows)
                sol = [r[-1] for r in reduced]
                assert all(sum(a*b for a, b in zip(row[:-1], sol, strict=True)) == row[-1]
                           for row in rows)
                weights = [max(-LIMIT, min(LIMIT, round(-UNIT*v))) for v in sol]
            issued.append(weights)
            h.append(winner(dots, seed, h, weights))
        histories.append(h)
        actions.append(issued)
        hits.append(len(set(h).intersection(study['truth'][seed-N])))
    result = dict(histories=histories, actions=actions, hits=hits, total=sum(hits),
                  repeats=sum(8-len(set(h)) for h in histories))
    ref = study['rivals']['ridge_0.05']
    assert hits == ref['hits'] and digest(pack(result)) == ref['trace']
    print('Thimble ridge', sum(hits), 'exact command and reply digest', digest(pack(result)),
          'match', digest(pack(result)) == ref['trace'])


def verify():
    raw = (HERE/'shelf_ledger.json').read_bytes()
    assert sha256(raw).hexdigest() == '522964e8c6d8292f8acb85bf32e0f97b55c925b7da8fb60bc66329e3f4b65dcc'
    for name, d in json.loads(raw)['families'].items():
        dots = matrix(d['files'])
        count = 0
        for i, h in enumerate(d['live']['histories']):
            seed = i+N
            truth = sorted(range(N), key=lambda j: -dots[seed][j])[:8]
            assert truth == d['truth'][i]
            streak = longest = 0
            for j, t in enumerate(h):
                assert winner(dots, seed, h[:j], d['live']['actions'][i][j]) == t
                if j == 0:
                    continue
                cert = d['proofs'][i][j-1]
                if not cert:
                    streak = 0
                    continue
                assert t in truth and h[j-1] in truth and t not in h[:j] and h[j-1] not in h[:j-1]
                assert min(k for k, _, _ in cert) < t
                weights = [(k, F(a, b)) for k, a, b in cert]
                assert all(0 <= k < N and t != k and w > 0 for k, w in weights)
                assert sum(w for k, w in weights) == 1
                for r in [seed]+h[:j-1]:
                    assert sum(w*(dots[r][t]-dots[r][k]) for k, w in weights) == 0
                count += 1
                streak += 1
                longest = max(longest, streak)
            assert longest == d['lengths'][i]
            if longest >= 3:
                assert all(d['proofs'][i][:3])
                options = shortcuts(dots, seed, h)
                print(name, i, h[:4], 'alternatives', options)
        print(name, count, 'exact certificates')
        recompile_ridge(dots, d)


def proof():
    src = (HERE/'Shelf.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'c68cb35cc595359ad0e43d85cb64ccd8293afbc328c16c55879f5cc66c97cbac'
    assert lock.count('<PROOF_SLOT:') == 3
    bad = src.replace('0 < weight', '0 = weight')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Shelf.") == 3 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    verify()
    proof()
