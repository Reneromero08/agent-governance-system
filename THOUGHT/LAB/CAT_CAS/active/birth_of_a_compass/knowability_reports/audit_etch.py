"""Execute, restore and independently audit one frozen terminal weight experiment.

FRAME: readout
OFF-FRAME: terminal complex projection on isolated CPU instances of NativeEigenCore
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_etch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce the equations for a reusable edit from observed consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software interventions on fresh initializations, no pretrained model or semantic claim
"""
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
import sys
from time import process_time, monotonic

import numpy as np
import torch

from audit_graft import ROOT, pack, digest, open_record, transition, envelope, seal
from etch import gaussian, trial, discover, solve, request, MIXES, thimble

LAB = ROOT.parents[3]
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore

KIND = 'compass.etch.v1'
PIN = '222302f831d52e83dde39f4257109f57a013ba177eec2e384433ebe78288e418'
LIMIT = 1e-6


def inherited():
    assert digest((ROOT/'ETCH_TEST.md').read_bytes()) == PIN
    pins = {
        'engine': '5651535fdbb22e299a4e38db98ecee49669b3da40c4e9e63e7c5cfc3a4e56b85',
        'attention': 'a606fbba789394ed8de24ca9a40cdbb58ae8b0575b2e2a07eb04ca1dfbd98c5f',
        'phase': '50a92460f317a8c4b60e0ac69a8c7fffc18be3a5119af5fc14e39ea3e0e8947c',
        'curvature': 'c481017faf9e22fa30f81c644eb8381876668f69658d0b60edb1f402fccbc9d5'}
    for name, pin in pins.items():
        assert digest((LAB/'EIGEN_HOLO/eigen_buddy/core'/(name+'.py')).read_bytes()) == pin
    assert digest(Path(thimble.__file__).read_bytes()) == (
        '8ad9e63fe8bd8ea5ade34ef08c8b23ef7168dad02a7c11a7e39cebc2ce75d92c')
    state = open_record((ROOT/'thimble.holo').read_bytes(),
                        '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563',
                        'compass.thimble.v1')['full']
    cold = next(p for p in thimble.programs(True)
                if all(thimble.hit(p, e['inputs']) for e in state['corrections']))
    assert pack(cold) == pack(state['winner'])
    return state['winner'], cold


class Endpoint:
    def __init__(self, mode, width, layers, seed):
        torch.manual_seed(seed)
        self.width = width
        self.d = width if mode == 'concat' else 2*width
        self.core = NativeEigenCore(d=self.d, heads=2, layers=layers, merge=mode).double().eval()
        att = self.core.layers[-1]['attn']
        if mode == 'born':
            self.real, self.imag = att.align_r[:, 0], att.align_i[:, 0]
        else:
            self.real, self.imag = att.or_.weight[0], att.oi.weight[0]
        self.calls = self.audit = self.passes = 0

    def weights(self):
        return self.real.numpy().copy()+1j*self.imag.numpy().copy()

    def install(self, w):
        self.real.copy_(torch.from_numpy(w.real))
        self.imag.copy_(torch.from_numpy(w.imag))

    def output(self, inputs):
        self.passes += 1
        return self.core(inputs)[0][:, -1, 0].numpy().copy()

    def change(self, inputs, vector, before):
        w = self.weights()
        self.install(w+vector)
        try:
            result = self.output(inputs)-before
        finally:
            self.install(w)
        assert np.array_equal(self.weights(), w)
        return result

    def observer(self, x):
        initial = self.output(x)
        assert len(initial) == 1

        def read(vector):
            self.calls += 1
            return float(abs(self.change(x, vector, initial)[0])**2)
        return read

    def inspect(self, x, vectors):
        initial = self.output(x)
        self.audit += len(x)*len(vectors)
        return np.stack([self.change(x, v, initial) for v in vectors], axis=1)


def practice(update, cold):
    machine = Endpoint('concat', 8, 1, 70000)
    rng = np.random.default_rng(70001)
    records = []
    for _ in range(24):
        x = torch.from_numpy(gaussian(rng, (1, 7, 8)))
        records.append(trial(machine.observer(x), rng, 8))
    assert machine.calls == sum(t['calls'] for t in records) <= 24*282
    learned = discover(records, update)
    assert pack(learned) == pack(discover(records, cold))
    print('discovery', machine.calls, learned, flush=True)
    return dict(plan=PIN, records=records, update=update, learned=learned,
                calls=machine.calls, passes=machine.passes)


def from_receipts(probes, powers):
    # Independent post-hoc check. Two non-collinear offsets fix the ratio.
    numbers = dict(zip(probes, powers, strict=True))
    if 0 not in numbers or 1 not in numbers:
        return None
    rows = []
    for k in probes:
        if k >= 2:
            x, y = MIXES[k-2]
            rows.append([x, y, (numbers[0]+(x*x+y*y)*numbers[1]-numbers[k])/(2*numbers[1])])
    for a, b, s in rows:
        for c, d, t in rows:
            det = a*d-b*c
            if det:
                return complex(d*s-b*t, a*t-c*s)/det
    return None


def encode(v):
    return [[float(z.real), float(z.imag)] for z in v]


def session(mode, width, seed, arm, program, update, clock):
    machine = Endpoint(mode, width, 1 if mode == 'born' else 2, seed)
    rng = np.random.default_rng(seed+1000)
    inputs = torch.from_numpy(np.stack([gaussian(rng, (11, machine.d)) for _ in range(width+1)]))
    original = machine.weights()
    # Independent verification only. Never passed to the controller.
    basis = np.eye(width, dtype=np.complex128)
    coordinate = machine.inspect(inputs, basis)
    ranks = [int(np.linalg.matrix_rank(coordinate[:i])) for i in range(1, width+2)]
    history, protected = [], []
    reason = 'no direction'
    for j in range(width+1):
        if len(basis) == 0:
            break
        clock()
        read = machine.observer(inputs[j:j+1])
        pure = [read(v) for v in basis]
        pivot = int(np.argmax(pure))
        high = pure[pivot]
        row = dict(pure=pure, pivot=pivot, merges=[])
        history.append(row)
        if high < 1e-18:
            reason = 'weak pivot'
            break
        v = basis[pivot]
        merged = []
        for k, u in enumerate(basis):
            if k == pivot:
                continue
            if arm == 'discard':
                z = 0j
            elif arm == 'direct':
                z = -complex(read(u+v)-pure[k]-high,
                             read(u+1j*v)-pure[k]-high)/(2*high)
            else:
                probes = program['probes']
                data = [pure[k] if t == 0 else high if t == 1 else read(request(t, u, v))
                        for t in probes]
                if arm == 'swap':
                    mixed = [i for i, t in enumerate(probes) if t >= 2]
                    if len(mixed) >= 2:
                        a, b = mixed[:2]
                        data[a], data[b] = data[b], data[a]
                z = solve(program, data, update)
                if z is None:
                    reason = 'no solve'
                    break
                if arm == 'flip':
                    z = z.conjugate()
                if arm == 'live':
                    bypass = from_receipts(probes, data)
                    row['merges'].append(dict(powers=data, raw_change=pure[k]**0.5,
                                              coefficient=[z.real, z.imag],
                                              cold_error=None if bypass is None else abs(bypass-z)))
            merged.append(u+z*v)
        if reason == 'no solve':
            break
        command = v/high**0.5
        before = machine.output(inputs[:j+1])
        machine.install(machine.weights()+command)
        after = machine.output(inputs[:j+1])
        delta = after-before
        drift = max((float(abs(y-p)) for y, p in zip(after[:-1], protected, strict=True)),
                    default=0.)
        miss = float(abs(abs(delta[-1])-1))
        row.update(command=encode(command), drift=drift, miss=miss)
        if max(drift, miss) > LIMIT:
            reason = 'write violation'
            break
        protected.append(after[-1])
        basis = (np.linalg.qr(np.stack(merged, axis=1), mode='reduced')[0].T
                 if merged else np.empty((0, width), dtype=np.complex128))
        leak = float(np.max(np.abs(machine.inspect(inputs[:j+1], basis)))) if len(basis) else 0.
        row.update(leak=leak)
        if leak > LIMIT:
            reason = 'basis violation'
            break
    return dict(reason=reason, writes=len(protected), calls=machine.calls, passes=machine.passes,
                inspections=machine.audit, ranks=ranks, history=history,
                before=encode(original), after=encode(machine.weights()))


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record', 'check')
    cpu, wall = process_time(), monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def clock():
        if mode == 'record' and process_time()-cpu >= 900:
            raise TimeoutError('practice and transfer CPU cap')

    update, cold = inherited()
    payload = practice(update, cold)
    raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before transfer')
    seal('etch.holo', raw, mode == 'record')
    locked = open_record(raw, digest(raw), KIND)
    assert locked == payload
    rebuilt = discover(locked['records'], cold)
    assert pack(rebuilt) == pack(locked['learned'])
    program = rebuilt['winner']
    ledger = []
    if program is not None:
        for f, family in enumerate(['concat', 'born']):
            for i, width in enumerate([6, 10, 14]):
                for rep in range(4):
                    seed = 70100+f*100+i*4+rep
                    runs = {arm:session(family, width, seed, arm, program, locked['update'], clock)
                            for arm in ['live', 'direct', 'discard', 'flip', 'swap']}
                    ledger.append(dict(family=family, width=width, seed=seed, arms=runs))
                    print(family, seed, [(r['writes'], r['reason']) for r in runs.values()],
                          flush=True)
    seal('etch_ledger.json', pack(dict(seal=digest(raw), sessions=ledger))+b'\n', mode == 'record')
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'peak KiB',
          getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
