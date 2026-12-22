"""Check learned search and verify old-span impossibility by exact mixtures.

FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_shelf.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim
"""
from fractions import Fraction as F
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import process_time, monotonic

import numpy as np
from scipy.optimize import linprog
import torch

from audit_graft import ROOT, digest, pack, seal, transition, envelope, open_record
from shelf import LAB, KIND, N, C, SCALE, REV, take, gram, nearest, network, rollout, competitors, train

PLAN = LAB/'_research/gates/compass-counterfactual/069.plan.json'
PIN = 'aff401d1e6b7d16b8a6850d3201bd3388dc37f3e2923f7f4f05e24acbe7cd021'


def exclusions():
    draft = open_record((ROOT/'draft.holo').read_bytes(),
                        '6f50c34e7a3280692c3923de63a3b626302ea6c93e97a7bca90177b709b55458',
                        'compass.draft.v1')
    raw = (ROOT/'draft_ledger.json').read_bytes()
    assert digest(raw) == 'cfcc88339e2c2e8b9c1a7c3f627a94b3ff54c366d99a2a23daca5ca7b68d9bde'
    files = draft['practice']+draft['development']
    for v in json.loads(raw)['families'].values():
        files.extend(v['data'])
    used = {x['blob'] for x in files}
    assert len(used) == 48
    return used


def exact(rows, ids, target):
    matrix = [[F(int(col[i])) for i in ids+[target]] for col in rows]
    for j in range(len(ids)):
        pivot = next((i for i in range(j, len(matrix)) if matrix[i][j]), None)
        if pivot is None:
            return None
        matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
        p = [v/matrix[j][j] for v in matrix[j]]
        for i, row in enumerate(matrix):
            if i != j:
                matrix[i] = [a-row[j]*b for a, b in zip(row, p, strict=True)]
        matrix[j] = p
    return [matrix[i][-1] for i in range(len(ids))]


def verify(rows, target, cert):
    mix = {j: F(num, den) for j, num, den in cert}
    assert target not in mix and all(0 <= i < N for i in mix)
    assert min(mix.values()) > 0 and min(mix) < target and sum(mix.values()) == 1
    for row in rows:
        assert sum(weight*int(row[i]) for i, weight in mix.items()) == int(row[target])


def certificate(dots, basis, target):
    if target == 0:
        return []
    rows = np.vstack((np.ones(N, dtype=np.int64), dots[basis, :N]))
    others = [i for i in range(N) if i != target]
    lhs = rows.astype(np.float64)
    lhs[1:] /= C
    # Maximize the weight on higher-priority competitors. Only the exact
    # feasibility check, never this numerical objective, grants credit.
    answer = linprog([-int(i < target) for i in others], A_eq=lhs[:, others],
                     b_eq=lhs[:, target], method='highs-ds')
    if not answer.success:
        return []
    ids = [j for j, x in zip(others, answer.x, strict=True) if x > 1e-9]
    if not ids or min(ids) >= target:
        return []
    weights = exact(rows, ids, target)
    if weights is None or min(weights) <= 0:
        return []
    if any(sum(w*int(row[i]) for i, w in zip(ids, weights, strict=True))
           != int(row[target]) for row in rows):
        return []
    cert = [[i, v.numerator, v.denominator] for i, v in zip(ids, weights, strict=True)]
    verify(rows, target, cert)
    return cert


def links(dots, seeds, live, truth):
    proofs, lengths = [], []
    for seed, h, good in zip(seeds, live['histories'], truth, strict=True):
        row = []
        longest = streak = 0
        for i in range(1, len(h)):
            a, b = h[i-1:i+1]
            cert = []
            if a in good and b in good and a not in h[:i-1] and b not in h[:i]:
                basis = [seed]+list(dict.fromkeys(h[:i-1]))
                cert = certificate(dots, basis, b)
                if cert:
                    assert live['actions'][seed-N][i][-1] != 0
            streak = streak+1 if cert else 0
            longest = max(streak, longest)
            row.append(cert)
        proofs.append(row)
        lengths.append(longest)
    return proofs, lengths


def independent(features, seeds, policy, live):
    matrix = []
    for i, (a, x) in enumerate(features):
        matrix.append([C if i == j else len(a.intersection(b))*x*y
                       for j, (b, y) in enumerate(features)])
    checked = np.array(matrix, dtype=np.int64)
    assert rollout(checked, seeds, policy) == live
    for seed, h, commands in zip(seeds, live['histories'], live['actions'], strict=True):
        handles = []
        for result, u in zip(h, commands, strict=True):
            assert len(u) == len(handles)
            scores = [SCALE*matrix[seed][j]+sum(w*matrix[k][j] for k, w in zip(handles, u))
                      for j in range(N)]
            assert scores.index(max(scores)) == result
            if result not in handles:
                handles.append(result)
    return checked


def grade(root, programs, used):
    files, data = take(root, N+48, used)
    dots = gram(data)
    seeds = list(range(N, N+48))
    truth = nearest(dots, seeds)
    policy = network(programs['visited']['selected']['weights'])
    live = rollout(dots, seeds, policy)
    assert np.array_equal(independent(data, seeds, policy, live), dots)
    proofs, lengths = links(dots, seeds, live, truth)
    rivals = {}
    for name, controller in [('initial', network()),
                             ('teacher', network(programs['ideal']['selected']['weights'])),
                             ('one', network(programs['visited']['first']['weights'])),
                             *competitors()]:
        result = rollout(dots, seeds, controller)
        rivals[name] = dict(total=result['total'], hits=result['hits'],
                            repeats=result['repeats'], trace=digest(pack(result)))
    assert rivals['initial']['hits'] == [1]*48
    best = max(rivals, key=lambda name: rivals[name]['total'])
    print(root, 'live', live['total'], 'rivals', {k:x['total'] for k, x in rivals.items()},
          'depths', lengths, flush=True)
    costs = {'queries':len(seeds), 'bank entries':N, 'calls per query':8}
    return (dict(files=files, truth=truth, live=live, proofs=proofs, lengths=lengths,
                 rivals=rivals, best=best),
            dict(candidate=dict(value=live['total'], costs=costs),
                 baseline=dict(value=rivals[best]['total'], costs=costs),
                 signal=sum(v >= 3 for v in lengths), noise=0, valid=True, uncertainty=0))


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    cpu, wall = process_time(), monotonic()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)  # Small, reproducible CPU reductions on 7 by 7 matrices.
    torch.use_deterministic_algorithms(True)

    def clock():
        if mode == 'record' and process_time()-cpu >= 900:
            raise TimeoutError('preregistered CPU limit')

    used = exclusions()
    files, data = take('CAT_CAS/active', N+176, used)
    dots = gram(data)
    visited = train(dots, False, clock)
    ideal = train(dots, True, clock)
    assert visited == train(gram(data), False, clock)
    payload = dict(plan=PIN, revision=REV, files=files, visited=visited, ideal=ideal)
    raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'lock before transfer')
    seal('shelf.holo', raw, mode == 'record')
    locked = open_record(raw, digest(raw), KIND)
    assert locked == payload
    print('before transfer CPU', process_time()-cpu, flush=True)
    ledger, pairs = {}, {}
    for label, root in zip(json.loads(PLAN.read_bytes())['holdouts'],
                           ['EIGEN_HOLO', 'FORMULA'], strict=True):
        ledger[label], pairs[label] = grade(root, locked, used)
        clock()
    print(pairs)
    seal('shelf_ledger.json', pack(dict(seal=digest(raw), families=ledger))+b'\n', mode == 'record')
    seal('shelf_pairs.json', pack(dict(plan_sha256=PIN, trials=['shelf'], rows=pairs))+b'\n',
         mode == 'record')
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'peak KiB',
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
