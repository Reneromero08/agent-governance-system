"""One-pass power commitments with independent replay of every learned proposal.

FRAME: readout
OFF-FRAME: power-only commitments on isolated NativeEigenCore output weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_opal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, infer a forward model from experiments and use it to accept new commitments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software edits on Gaussian contexts, no semantic or pretrained performance claim
"""
from resource import RUSAGE_SELF, getrusage
import json
import sys
from time import process_time, monotonic

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, open_record, envelope, transition
from audit_etch import LAB, Endpoint, encode, gaussian, inherited, MIXES
from opal import synthesize, decode, flatten, unpack, Surface, propose

PLAN = LAB/'_research/gates/compass-counterfactual/070.plan.json'
PIN = 'aba86ea774ef4f6eaa2370aa4e3672d3016b0d77dcb010a3d45281d56206fe29'
PARENT = '39fa65db9ac4840ae8f2cb0a12cce89c58054f1599321ef160298db67ff57839'
KIND = 'compass.opal.v1'
RIVALS = ('fixed', 'gauss', 'restart', 'warm')
ARMS = ('live', *RIVALS, 'bypass', 'reduced')


def seal_law(record):
    for path, pin in [('etch.py', '4034563db568ad97f7832114d73a68f612cbfc19b5e2d9e80cb547c4f88e8386'),
                      ('audit_etch.py', '6fba39cede876c76787e3d81faeb5d8f44f2c1e6089064a068b7ee4749c403fd')]:
        assert digest((ROOT/path).read_bytes()) == pin
    old = open_record((ROOT/'etch.holo').read_bytes(), PARENT, 'compass.etch.v1')
    update, cold = inherited()
    law = synthesize(old['records'], update)
    rebuilt = synthesize(old['records'], cold)
    assert pack(law) == pack(rebuilt)
    assert law['old']['probes'] == [0, 1, 2, 3] and MIXES[:2] == [(-1, 0), (0, -1)]
    payload = dict(plan=PIN, parent=PARENT, law=law)
    raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before transfer')
    seal('opal.holo', raw, record)
    locked = open_record(raw, digest(raw), KIND)['law']
    print('samples', law['samples'], 'full', law['full'], 'reduced residuals',
          [x['error'] for x in law['reduced']['trials']], flush=True)
    assert locked['full']['best']['error'] < 1e-7
    return digest(raw), locked, rebuilt


def readings(device, x, original, factor):
    def observe(w):
        device.install(w)
        try:
            return float(abs(device.output(x)[0])**2)
        finally:
            device.install(original)
    basis = np.eye(device.width, dtype=np.complex128)
    base = observe(original)
    pure = [observe(a) for a in basis]
    pivot = int(np.argmax(pure))
    mixed = [[] if i == pivot else [observe(u-basis[pivot]), observe(u-1j*basis[pivot])]
             for i, u in enumerate(basis)]
    assert np.array_equal(device.weights(), original)
    return dict(pivot=pivot, pure=pure, mixed=mixed, original=base, factor=factor)


def fresh(mode, width, seed):
    return Endpoint(mode, width, 2 if mode == 'concat' else 1, seed)


def replay(mode, seed, width, records, inputs, law, expected):
    # Reconstruct after forgetting all controller state. The checker uses
    # singleton inputs instead of the grader's batched old-context read.
    device = fresh(mode, width, seed)
    w = device.weights()
    scale = float(np.linalg.norm(w))
    start = last = flatten(w)/scale
    restored = json.loads(pack(records))
    coords = []
    for i, e in enumerate(expected):
        r = restored[i]
        if r['original'] < 1e-24:
            assert e['reason'] == 'dark'
            break
        coords.append(decode(law, r)[0])
        f = Surface(law, restored[:i+1], coords, scale, 'full')
        cmd = propose('live', f, start, last)
        assert cmd.tolist() == e['command']
        device.install(unpack(cmd)*scale)
        ratios = [abs(device.output(inputs[j:j+1])[0])**2/t['original']
                  for j, t in enumerate(restored[:i+1])]
        diff = max(abs(y-t['factor']) for y, t in zip(ratios, restored[:i+1], strict=True))
        valid = np.linalg.norm(cmd-start) <= .25 and diff <= 1e-6
        assert bool(valid) == (e['reason'] == 'ok')
        if valid:
            last = cmd
        else:
            device.install(unpack(last)*scale)
    return device.passes


def experiment(mode, width, seed, law, cold, clock):
    sensor = fresh(mode, width, seed)
    devices = {a:fresh(mode, width, seed) for a in ARMS}
    original = sensor.weights()
    assert all(np.array_equal(v.weights(), original) for v in devices.values())
    scale = float(np.linalg.norm(original))
    start = flatten(original)/scale
    state = {a:start for a in ARMS}
    traces = {a:[] for a in ARMS}
    rng = np.random.default_rng(seed+1000)
    bits = np.random.default_rng(seed+2000)
    contexts, records, learned, direct = [], [], [], []
    first_phase, maximum_phase, witness = None, 0., None
    disagreement = 0.
    for k in range(2*width+1):
        if not state:
            break
        clock()
        x = torch.from_numpy(gaussian(rng, (1, 11, sensor.d)))
        contexts.append(x)
        inputs = torch.cat(contexts, dim=0)
        receipt = readings(sensor, x, original, 1.1 if bits.integers(2) else 0.9)
        records.append(receipt)
        if receipt['original'] < 1e-24:
            for arm in state:
                traces[arm].append(dict(reason='dark'))
            state.clear()
            break
        z, a = decode(law, receipt)
        learned.append(z)
        direct.append(a)
        disagreement = max(disagreement, float(max(abs(z-a))))
        targets = np.array([r['factor'] for r in records])
        base = np.array([r['original'] for r in records])
        for arm, last in list(state.items()):
            device = devices[arm]
            model = 'full' if arm == 'live' else 'reduced' if arm == 'reduced' else 'analytic'
            f = Surface(law, records, learned if model != 'analytic' else direct, scale, model)
            cmd = propose(arm, f, start, last)
            if not np.isfinite(cmd).all():
                traces[arm].append(dict(reason='nonfinite'))
                del state[arm]
                continue
            distance = float(np.linalg.norm(cmd-start))
            before = device.output(inputs)
            saved = device.weights()
            device.install(unpack(cmd)*scale)
            after = device.output(inputs)
            residual = abs(after)**2/base-targets
            error = float(max(abs(residual)))
            reason = 'radius' if distance > .25 else 'readback' if not error <= 1e-6 else 'ok'
            item = dict(command=cmd.tolist(), distance=distance, error=error,
                        evaluations=f.calls, reason=reason)
            if arm == 'live':
                analytic = Surface(law, records, direct, scale, 'analytic')
                prediction, derivative = f(cmd)
                item.update(rank=int(np.linalg.matrix_rank(derivative, tol=1e-9)),
                            model_error=float(max(abs(prediction-analytic(cmd)[0]))),
                            physical_gap=float(max(abs(prediction-residual))),
                            current_miss=float(abs(abs(before[-1])**2/base[-1]-targets[-1])))
                if reason == 'ok':
                    if k:
                        # Phase drift compared with each value at first acceptance.
                        initial = [complex(*prev['first']) for prev in traces[arm]]
                        drift = float(max(abs(np.angle(after[:-1]/np.array(initial)))))
                        if first_phase is None and drift > 1e-6:
                            first_phase = k+1
                        maximum_phase = max(maximum_phase, drift)
                        item['phase'] = drift
                    item['first'] = [after[-1].real.item(), after[-1].imag.item()]
                    if k == width+1:
                        # No audit responses can enter the control loop.
                        rows = sensor.inspect(inputs[:-1], np.eye(width, dtype=np.complex128))
                        singular = np.linalg.svd(rows, compute_uv=False)
                        witness = dict(rank=int(np.linalg.matrix_rank(rows)), miss=item['current_miss'],
                                       smallest=float(singular[-1]), largest=float(singular[0]))
            traces[arm].append(item)
            if reason == 'ok':
                state[arm] = cmd
            else:
                device.install(saved)
                assert np.array_equal(device.weights(), saved)
                del state[arm]
    audit = replay(mode, seed, width, records, inputs, cold, traces['live'])
    counts = {arm:sum(x['reason']=='ok' for x in trace) for arm, trace in traces.items()}
    print(mode, width, seed, list(counts.values()), 'full-rank witness', witness is not None, flush=True)
    return dict(width=width, seed=seed, receipts=records, counts=counts, traces=traces,
                passes={arm:d.passes for arm, d in devices.items()}, sensor_passes=sensor.passes,
                replay=audit, mismatch=disagreement, witness=witness, first_phase=first_phase,
                maximum_phase=maximum_phase)


def grade(cases):
    totals = {a:sum(c['counts'][a] for c in cases) for a in ARMS}
    winner = max(RIVALS, key=totals.get)
    signal = sum(1 for c in cases if c['witness'] and c['witness']['rank'] == c['width']
                 and c['witness']['miss'] > 1e-6)
    print(totals, 'best independent', winner, 'witnesses', signal, flush=True)

    def arm(a):
        return dict(value=totals[a], costs={'installations':len(cases),
                    'requests per installation':max(len(c['traces'][a]) for c in cases),
                    'calibration powers per request':max(3*c['width']-2 for c in cases)})
    return dict(candidate=arm('live'), baseline=arm(winner), valid=True, signal=signal,
                noise=0, uncertainty=0)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cpu, wall = process_time(), monotonic()

    def clock():
        if mode == 'record' and process_time()-cpu >= 900:
            raise TimeoutError('CPU cap')

    record = mode == 'record'
    pin, law, rebuilt = seal_law(record)
    ledger, pairs = {}, {}
    for index, label in enumerate(json.loads(PLAN.read_bytes())['holdouts']):
        cases = []
        for width in (6, 10, 14):
            for rep in range(4):
                seed = 71000+1000*index+4*((width-6)//4)+rep
                cases.append(experiment(['concat', 'born'][index], width, seed, law, rebuilt, clock))
        ledger[label] = cases
        pairs[label] = grade(cases)
    clock()
    seal('opal_ledger.json', pack(dict(seal=pin, families=ledger))+b'\n', record)
    seal('opal_pairs.json', pack(dict(plan_sha256=PIN, trials=['opal'], rows=pairs))+b'\n', record)
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
