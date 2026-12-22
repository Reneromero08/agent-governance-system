"""Single acquisition, frozen responses, late choices and independent model readback.

FRAME: readout
OFF-FRAME: offline choice among guarded four-bit edits on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_fresco.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discovered interventions to learn enough for decisions after disconnection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Gaussian contexts and simulated rounding, no trained performance claim
"""
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, pack, digest, seal, envelope, open_record, transition
from audit_mica import LAB, Port, compile_probe, infer, mag
from fresco import SIZE, LIMIT, METHODS, center, compile_map, recover

PLAN = LAB/'_research/gates/compass-counterfactual/072.plan.json'
PIN = '07259f4fdcb00f7afaa3dda932304fa057da12a5bf7c2319c21868aaea5db499'
MICA = '092557a6f50470abe6deb39378afb0cd14b4f3dfcdc59b0dbe971ee2609977ab'
KIND = 'compass.fresco.v1'


def source():
    for name, pin in [('mica.py', 'cbcba45a01753cc6db789723eb3fc3a6e776ff98e47f0b1332312677f962c08b'),
                      ('audit_mica.py', 'b05106969727a6151f82f8ba27319cb70dfc9160a4bbb3cac03e97a211f63e74')]:
        assert digest((ROOT/name).read_bytes()) == pin
    actual, rule, cold = compile_probe(False)
    assert actual == MICA
    return rule, cold


def installation(label, seed, pair):
    _, mode, subscriber, _ = label.split('-')
    p = Port(f'mica-{mode}-complex-{seed}', seed)
    basis, evidence = infer(p, *pair)
    assert len(basis) == 8 and evidence['valid'] and min(evidence['singletons']) > 1e-9
    assert all(g['deletion'] > 1e-9 for g in evidence['generators'])
    assert np.all(np.count_nonzero(basis, axis=0) == 1)
    rng = np.random.default_rng(seed+30000)

    def bank(axes):
        choices = [(0,)*4]
        while len(choices) < SIZE:
            x = tuple(rng.integers(0, 4, size=4).tolist())
            if x not in choices:
                choices.append(x)
        return np.array(choices)*np.pi/8@axes

    left, right = bank(basis[:4]), bank(basis[4:])
    p.batches[1] = p.batches[1][:1]
    base = p.raw(1)
    norm = np.linalg.norm(base)
    def scalar(y):
        energy = float(np.mean(abs(y[0, :1+seed%2])**2))
        return energy if subscriber == 'power' else energy**.5

    original = scalar(base)
    cache, guards = {}, []
    def measure(i, j):
        if (i, j) not in cache:
            angles = left[i]+right[j]
            check = p.read(angles, False, 'guard', 1)
            error = mag(check-base)/norm
            assert error <= 1e-9
            guards.append(float(error))
            cache[i, j] = scalar(p.read(angles, True, 'rounded', 1))-original
        return cache[i, j]
    return measure, cache, guards, p.cost, evidence, original


def receipt(data):
    return {(i, j):v for i, j, v in data['history']}


def bypass(values, model):
    # Reconstruct the coordinate from measured rows alone. For a tall block,
    # a true dependency solves BOTH the projected and orthogonal equations.
    n, m = model['shape']
    z = np.array([[values[i, j] for j in range(m)] for i in range(n)])
    scale = mag(z)
    x = z/scale
    a, b = center(x), center(x*x)
    if np.linalg.matrix_rank(a, tol=1e-9*np.linalg.norm(a, 2)) < m-1:
        return None
    roots = np.linalg.eigvals(-np.linalg.lstsq(a, b, rcond=1e-11)[0])
    candidates = []
    for v in roots:
        if abs(v.imag) > 1e-6 or v.real+2*x.min() <= 0:
            continue
        s = np.linalg.svd(b+v.real*a, compute_uv=False)
        candidates.append((s[-1]/s[0], float(v.real)*scale))
    return min(candidates)[1] if candidates else None


def forecasts(entry):
    values = receipt(entry)
    i, j, a = entry['left'], entry['right'], entry['coefficient']
    def interpolate(ix, jx, coef):
        return recover(values, ix, jx, coef)
    return dict(drop=interpolate(i[:-1], j[:-1], a),
                identity=interpolate(i, j, None),
                bypass=interpolate(i, j, bypass(values, entry)))


def prepare(label, seed, pair):
    read, cache, guards, costs, evidence, _ = installation(label, seed, pair)
    programs = {}
    for name in METHODS:
        model, prediction = compile_map(read, name)
        assert len(model['history']) <= LIMIT
        model['forecast'] = digest(prediction.tobytes())
        if name == 'live':
            values = receipt(model)
            cold, again = compile_map(lambda i, j:values[i, j], name)
            assert pack({**cold, 'forecast':digest(again.tobytes())}) == pack(model)
            model['controls'] = {k:digest(v.tobytes()) for k,v in forecasts(model).items()}
        programs[name] = model
    return dict(seed=seed, programs=programs, evidence=evidence, costs=costs,
                probes=len(cache), guard_max=max(guards))


def evaluate(estimate, actual, pairs):
    truth, pred = abs(actual.ravel()), abs(estimate.ravel())
    def select(x):
        a, b = pairs.T
        return np.where(x[a] <= x[b], a, b)
    wrong = np.flatnonzero(select(pred) != select(truth)).tolist()
    error = mag(estimate-actual)/mag(actual)
    win = int(np.argmin(pred))
    return dict(wrong=wrong, winner=win, error=error,
                passed=not wrong and win == int(np.argmin(truth)) and error <= 1e-6)


def grade(label, case, pair):
    seed = case['seed']
    read, _, guards, costs, evidence, original = installation(label, seed, pair)
    assert pack(case['evidence']) == pack(evidence)
    actual = np.array([[read(i, j) for j in range(SIZE)] for i in range(SIZE)])
    rng = np.random.default_rng(seed+40000)
    pairs = np.sort([rng.choice(SIZE*SIZE, size=2, replace=False) for _ in range(512)], axis=1)
    truth = abs(actual.ravel())
    gap = abs(truth[pairs[:, 0]]-truth[pairs[:, 1]])
    results = {}
    for name, program in case['programs'].items():
        values = receipt(program)
        assert all(actual[key] == v for key, v in values.items())
        estimate = recover(values, program['left'], program['right'],
                           program['coefficient'], name != 'uncentered')
        assert digest(estimate.tobytes()) == program['forecast']
        out = evaluate(estimate, actual, pairs)
        observed = {SIZE*i+j for i, j in values}
        unknown = [k for k,(a,b) in enumerate(pairs) if a not in observed and b not in observed]
        out.update(readings=len(values), unseen=len(unknown),
                   unseen_wrong=len(set(out['wrong']).intersection(unknown)),
                   saving=SIZE**2-len(values) if out['passed'] else 0)
        results[name] = out
        if name == 'live':
            for key, forecast in forecasts(program).items():
                assert digest(forecast.tobytes()) == program['controls'][key]
                results[key] = evaluate(forecast, actual, pairs)
    live, drop = results['live'], results['drop']
    target = int(np.argmin(truth))
    hit = bool(set(drop['wrong'])-set(live['wrong'])) or (live['winner'] == target != drop['winner'])
    fitted = case['programs']['live']['coefficient']
    return dict(seed=seed, truth=actual.tolist(), target=target, original=original,
                learned_offset=None if fitted is None else fitted/2,
                min_gap=float(min(gap)), winner_gap=float(np.diff(np.sort(truth)[:2])[0]),
                test_guard=max(guards), costs=costs, results=results, signal=hit)


def summarize(cases):
    def arm(name):
        rows = [c['results'][name] for c in cases]
        return dict(value=sum(r['saving'] for r in rows),
                    costs={'installations':len(cases),
                           'readings per installation':max(r['readings'] for r in rows),
                           'diagnostic quarter turns per installation':max(c['costs']['diagnostic'] for c in cases)})
    best = max(METHODS[1:], key=lambda a:arm(a)['value'])
    print({name:arm(name)['value'] for name in METHODS}, 'best', best, flush=True)
    return dict(candidate=arm('live'), baseline=arm(best), signal=sum(c['signal'] for c in cases),
                noise=0, valid=True, uncertainty=0)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu, wall = process_time(), monotonic()
    record = mode == 'record'
    def clock():
        if record and process_time()-cpu >= 900:
            raise TimeoutError('CPU cap')
    pair = source()
    families = {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        base = int(label.split('-')[-1])
        cases = families[label] = []
        for seed in range(base, base+4):
            clock()
            row = prepare(label, seed, pair)
            cases.append(row)
            law = row['programs']['live']
            print(seed, law['estimated_rank'], law['coefficient'], len(law['history']), flush=True)
    archive = pack(dict(plan=PIN, parent=MICA, families=families))+b'\n'
    seal('fresco_decisions.json', archive, record)
    payload = dict(plan=PIN, parent=MICA, decisions=digest(archive),
                   instruments=[dict(seed=c['seed'], program=c['programs']['live'])
                                for cases in families.values() for c in cases])
    obj = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'before late decisions')
    seal('fresco.holo', obj, record)
    assert open_record(obj, digest(obj), KIND) == payload
    audit, rows = {}, {}
    for label, cases in json.loads(archive)['families'].items():
        results = audit[label] = []
        for case in cases:
            clock()
            result = grade(label, case, pair)
            results.append(result)
            live = result['results']['live']
            print(result['seed'], 'error', live['error'], 'wrong', len(live['wrong']),
                  'signal', result['signal'], flush=True)
        rows[label] = summarize(results)
    seal('fresco_test.json', pack(dict(seal=digest(obj), families=audit))+b'\n', record)
    seal('fresco_pairs.json', pack(dict(plan_sha256=PIN, trials=['fresco'], rows=rows))+b'\n', record)
    clock()
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
