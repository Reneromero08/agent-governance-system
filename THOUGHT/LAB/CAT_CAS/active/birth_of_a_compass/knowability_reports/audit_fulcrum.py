"""One preregistered synthesis and two transfers at native R3 output heads.

FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_fulcrum.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim
"""
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time, monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
import torch

from audit_graft import ROOT, digest, envelope, open_record, pack, seal, transition
from fulcrum import Archive, comparators

LAB = ROOT.parents[3]
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5 import r3_forward_credit as base
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5 import r3_multitoken_and_r6_midbody as multi
from EIGEN_HOLO.eigen_buddy.core import forward_adapter_v2 as adapter

PLAN = LAB/'_research/gates/compass-counterfactual/077.plan.json'
PIN = 'a6bff81abda952709ec3cc71ea1de4b191c1e21f1b6ea04654258e3dae4f7af8'
KIND = 'compass.fulcrum.v1'
SOURCES = {
    base: 'cdab2ed2738df6e12ffc21a6f30938c78e14c8558973a5c3c413585432ae6c3b',
    multi: 'c495b0da9d4b2a53ba2fb1f40a7971702dfbf7eb53e37337033fcb92979dfd35',
    adapter: 'c82a0ba6ce01d0eacefd72dbf3b531b0e7ebfba4d70e083a426142dd3ba5e5d5'
}


def observe(seed, v2=False, dev=False, original=False):
    if v2:
        model = adapter.CatalyticForwardAdapterV2(seed=seed)
        _, test, _ = multi.build_multitoken_dataset(seed)
        ids = sorted({y for seq in test for y in seq[1:]})
    else:
        model = base.ComplexVocabLM(seed=seed)
        train, test, mapping = base.build_code_token_dataset(17 if original else seed)
        ids = sorted({y for _, y in (train+test if original else test)})
        if dev:
            ids = sorted(mapping.values())[:8]
    w = model.w_out
    before = base.sha256_tensors([w])
    basis = torch.eye(32, dtype=torch.double) @ w.double()
    assert tuple(basis.shape) == (32, 248000)
    a = Archive(basis.numpy(), ids)
    assert a.floor.min() > 4 and a.gain > 1
    info = dict(seed=seed, ids=ids, head=before, basis=digest(basis.numpy().tobytes()),
                gain=float(a.gain), floor=a.floor.tolist())
    return a, w, info


def solver(a, i):
    y, g = a.y[i], a.gain

    def value(h):
        z = (h @ a.w)*g
        den = logsumexp(z)
        return den-z[y], g*(a.w @ np.exp(z-den)-a.w[:, y])

    fit = minimize(value, np.zeros(32), method='L-BFGS-B', jac=True,
                   bounds=[(-1., 1.)]*32, options=dict(maxiter=80))
    # Minimize the supporting plane over the entire patch box.
    low = fit.fun-fit.jac@fit.x-np.abs(fit.jac).sum()
    return dict(token=int(y), nfev=int(fit.nfev), steps=int(fit.nit),
                value=float(fit.fun), lower=float(low), converged=bool(fit.success))


def freeze(record, clock):
    a, w, info = observe(81200, dev=True)
    trace = a.induce(clock)
    payload = dict(plan=PIN, development=info, trace=trace)
    raw = envelope(KIND, payload, [transition({}, payload, 'induce', 0)], 'before transfer')
    seal('fulcrum.holo', raw, record)
    frozen = open_record(raw, digest(raw), KIND)
    cold = Archive(a.w.copy(), info['ids']).induce(clock)
    assert pack(cold) == pack(frozen['trace'])
    assert base.sha256_tensors([w]) == info['head']
    print('program', cold['program'], flush=True)
    return digest(raw), frozen['trace']['program']


def transfer(seed, v2, program, clock):
    a, w, info = observe(seed, v2)
    matrix = w.double()
    labels = torch.tensor(a.y)

    def patch(h, gain):
        assert np.abs(h).max() <= 1.
        logits = (torch.from_numpy(h) @ matrix)*gain
        return torch.nn.functional.cross_entropy(logits, labels, reduction='none').numpy()

    trials = {}
    commands = {}
    for name, rival in [('live', None), ('cut', None), *comparators()]:
        clock()
        h, trace = a.execute(program, name == 'cut', rival)
        measured = patch(h, a.gain)
        assert np.max(abs(measured-trace.min(axis=0))) < 1e-8
        trials[name] = dict(attempted=trace.tolist(), ce=measured.tolist(),
                            command=digest(h.tobytes()))
        if rival is None:
            commands[name] = h
    h = commands['live']
    cold, history = Archive(a.w.copy(), info['ids']).execute(program)
    assert np.array_equal(cold, h) and history.tolist() == trials['live']['attempted']
    removed = patch(h, 1.)
    assert np.all(removed >= a.floor-1e-8)
    shifted = patch(np.roll(h, -1, axis=0), a.gain)
    reference = [solver(a, i) for i in (0, len(a.y)-1)]
    assert base.sha256_tensors([w]) == info['head']
    return dict(info=info, trials=trials, solver=reference,
                selected={key:v.tolist() for key,v in commands.items()},
                removed=removed.tolist(), shifted=shifted.tolist())


def grade(items):
    costs = {'models':len(items), 'basis queries per model':32, 'attempts per target':4}
    means = {key:float(np.mean([np.mean(i['trials'][key]['ce']) for i in items]))
             for key in items[0]['trials']}
    counts = {key:int(sum(sum(x < 4 for x in i['trials'][key]['ce']) for i in items))
              for key in means}
    rival = min((k for k, _ in comparators()), key=means.get)
    print('rival', rival, [(k, means[k], counts[k]) for k in ('live', 'cut', rival)], flush=True)
    noise = float(np.mean([x < 4 for item in items for x in item['shifted']]))
    row = dict(candidate=dict(value=means['live'], costs=costs),
               baseline=dict(value=means[rival], costs=costs),
               signal=means['cut']-means['live'], noise=noise, uncertainty=0,
               valid=means['live'] < 4)
    return dict(items=items, means=means, hits=counts, rival=rival), row


@torch.no_grad()
def main(mode):
    start, wall = process_time(), monotonic()
    assert __debug__ and mode in ('record', 'resume', 'check') and digest(PLAN.read_bytes()) == PIN
    for module, pin in SOURCES.items():
        assert digest(Path(module.__file__).read_bytes()) == pin
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def clock():
        assert process_time()-start < 900

    record = mode != 'check'
    if mode == 'resume':
        # The first transfer halted at the direct RMS control's box assertion.
        pin = 'ffc95479232dc16ee2f44a9bebeebf271283592ab72192ffffea3802bfe60c7f'
        frozen = open_record((ROOT/'fulcrum.holo').read_bytes(), pin, KIND)
        assert frozen['plan'] == PIN
        program = frozen['trace']['program']
    else:
        pin, program = freeze(record, clock)
    original = observe(0, original=True)[2]
    print('original floor', min(original['floor']), flush=True)
    data, rows = {}, {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        first = int(label.split('-')[-1])
        items = [transfer(first+i, '-v2-' in label, program, clock) for i in range(4)]
        data[label], rows[label] = grade(items)
    clock()
    seal('fulcrum_test.json', pack(dict(holo=pin, original=original, families=data))+b'\n', record)
    seal('fulcrum_pairs.json', pack(dict(plan_sha256=PIN, rows=rows, trials=['fulcrum']))+b'\n', record)
    print('cpu', process_time()-start, 'elapsed', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
