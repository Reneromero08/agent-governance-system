"""Guard live interventions and grade unseen NativeEigenCore contexts separately.

FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_mica.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark
"""
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, pack, digest, seal, envelope, open_record, transition
from audit_etch import LAB, NativeEigenCore, inherited, gaussian, solve
from audit_opal import PARENT, KIND, synthesize
from mica import directions, optimize, stencil

PLAN = LAB/'_research/gates/compass-counterfactual/071.plan.json'
PIN = '1a9f1d7afa0dcbe29a4f34b4391d54a8f2ae8f7f177dc938e9a988258414c405'
OLD = '339ed9ebc00f0bd384ac007c8760a711ab4c28b45f89a6b839c0963ac95f76c3'
RIVALS = ('unchanged', 'coordinate', 'random', 'independent', 'weights', 'additive', 'same_basis')
TOL = 1e-9


def compile_probe(record):
    old = open_record((ROOT/'opal.holo').read_bytes(), OLD, KIND)
    assert old['parent'] == PARENT
    archive = open_record((ROOT/'etch.holo').read_bytes(), PARENT, 'compass.etch.v1')['records']
    update, cold = inherited()
    rebuilt = synthesize(archive, cold)
    assert pack(rebuilt) == pack(old['law'])

    def learn(law):
        program = law['old']
        points = []
        for r in archive:
            z = solve(program, [r['powers'][i] for i in program['probes']], law['update'])
            points.append((z.real, z.imag))
        return stencil(law, points)

    trials = learn(old['law'])
    again = learn(rebuilt)
    assert pack(again) == pack(trials)
    payload = dict(plan=PIN, parent=OLD, trials=trials)
    kind = 'compass.mica.v1'
    raw = envelope(kind, payload, [transition({}, payload, 'project', 0)], 'before installations')
    seal('mica.holo', raw, record)
    print('learned', trials[-1], flush=True)
    return digest(raw), open_record(raw, digest(raw), kind)['trials'][-1], again[-1]


def view(y, power):
    return (abs(y)**2 if power else np.r_[y.real.ravel(), y.imag.ravel()]).ravel()


def mag(x):
    return float(np.max(abs(x)))


class Port:
    """The anonymous learner receives only turns, differences and guarded responses."""
    def __init__(self, label, seed):
        self.seed = seed
        _, mode, consumer, _ = label.split('-')
        self.power = consumer == 'power'
        self.born = mode == 'born'
        self.d = d = 16 if self.born else 8
        torch.manual_seed(seed)
        self.core = NativeEigenCore(d=d, heads=2, layers=1, merge=mode).double().eval()
        a = self.core.layers[0]['attn']
        merge = (a.align_r, a.align_i) if self.born else (a.or_.weight.T, a.oi.weight.T)
        self.buffers = [(a.vr.weight, a.vi.weight), merge]
        self.original = np.vstack([r.numpy()+1j*i.numpy() for r, i in self.buffers])
        self.n = len(self.original)
        self.step = abs(self.original).max(axis=1, keepdims=True)/7
        assert np.all(self.step > 0)
        wiring = np.random.default_rng(seed+20000)
        self.perm = wiring.permutation(self.n)
        self.sign = wiring.choice([-1, 1], size=self.n)
        rng = np.random.default_rng(seed+10000)
        self.batches = [torch.from_numpy(gaussian(rng, (b, 9, d))) for b in (64, 256)]
        self.cost = {}
        self.base = self.raw(0)
        self.scale = np.linalg.norm(view(self.base, self.power))

    def raw(self, batch):
        return self.core(self.batches[batch])[0][:, -1].numpy().copy()

    def install(self, w):
        for (r, i), block in zip(self.buffers, (w[:self.d], w[self.d:]), strict=True):
            r.copy_(torch.from_numpy(block.real))
            i.copy_(torch.from_numpy(block.imag))

    def weights(self, angles):
        signed = np.empty(self.n)
        signed[self.perm] = angles*self.sign
        return self.original*np.exp(1j*signed[:, None])

    def quantize(self, w):
        def q(x):
            return self.step*np.clip(np.rint(x/self.step), -7, 7)
        return q(w.real)+1j*q(w.imag)

    def read(self, angles, rounded, role, batch=0):
        self.cost[role] = self.cost.get(role, 0)+1
        w = self.weights(angles)
        try:
            self.install(self.quantize(w) if rounded else w)
            return self.raw(batch)
        finally:
            self.install(self.original)
            for (r, i), orig in zip(self.buffers, (self.original[:self.d], self.original[self.d:]), strict=True):
                assert np.array_equal(r.numpy(), orig.real) and np.array_equal(i.numpy(), orig.imag)

    def change(self, y):
        return (view(y, self.power)-view(self.base, self.power))/self.scale

    def guarded(self, angles, owner):
        before = self.read(angles, False, owner+'_guard')
        error = mag(self.change(before))
        if error > TOL:
            raise ValueError('invalid precision experiment')
        return self.change(self.read(angles, True, owner+'_rounded')), error

    def oracle(self):
        # Available only to competitors and auditors.
        generators = []
        for j in range(8):
            g = np.zeros(self.n)
            g[j:self.d:8] = 1
            g[self.d+j] = 1 if self.born else -1
            generators.append(g)
        if self.power:
            generators.append(np.r_[np.zeros(self.d), np.ones(8)])
        rows = []
        for g in generators:
            v = g[self.perm]*self.sign
            rows.append(v*v[np.flatnonzero(v)[0]])
        return np.array(sorted(rows[:8], key=lambda x:np.flatnonzero(x)[0])+rows[8:])


def infer(port, learned, cold):
    probes = {}
    eye = np.eye(port.n)
    for i in learned['subset']:
        angle = [0., np.pi, np.pi/2, -np.pi/2][i]
        probes[i] = np.stack([port.change(port.read(a*angle, False, 'diagnostic')) for a in eye], axis=1)

    def derive(rule):
        matrix = sum(w*probes[i] for w, i in zip(rule['weights'], rule['subset'], strict=True))
        return matrix, directions(matrix)

    matrix, (rows, s, rank) = derive(learned)
    again, (rebuilt, _, _) = derive(cold)
    direct = (probes[2]-probes[3])/2
    bypass = directions(direct)[0]
    assert np.array_equal(direct, matrix) and np.array_equal(bypass, rows)
    assert np.array_equal(again, matrix) and np.array_equal(rows, rebuilt)
    rejected = [mag(port.change(port.read(a*np.pi/4, False, 'singleton'))) for a in eye]
    evidence = []
    kept = []
    for v in rows:
        turn = v*np.pi/4
        y = port.read(turn, False, 'promotion')
        error = mag(port.change(y))
        item = dict(command=v.tolist(), error=error, complex_error=mag(y-port.base)/float(np.linalg.norm(port.base)))
        if error <= TOL:
            lost = turn.copy()
            lost[np.flatnonzero(v)[0]] = 0
            deletion = mag(port.change(port.read(lost, False, 'deletion')))
            item.update(deletion=deletion, axis=len(kept))
            kept.append(v)
        evidence.append(item)
    valid = len(kept) == len(rows)
    basis = np.array(kept).reshape(-1, port.n)
    return basis, dict(valid=valid, singletons=rejected, generators=evidence,
                       rank=rank, singular=s, diagnostic=digest(matrix.tobytes()),
                       probes=[digest(a.tobytes()) for a in probes.values()])


def play(port, basis, name):
    basis = basis[:9]
    responses, guards = {}, []

    def angles(x):
        return (np.array(x)*np.pi/8)@basis

    def read(x):
        result, err = port.guarded(angles(x), name)
        guards.append(err)
        responses[x] = result
        return result

    def weight_error(x):
        w = port.weights(angles(x))
        return float(np.sum(abs(w-port.quantize(w))**2))

    method = 'additive' if name == 'same_basis' else name
    winner, scores, meta = optimize(len(basis), read, port.seed, method, weight_error)
    if name == 'live':
        # All old measurements retained. Forget controller state and permit recompilation.
        # Both reconstructed command bases are identical by the two assertions in infer.
        for replay in ('cold', 'direct'):
            history = []
            def retained(x):
                history.append(x)
                return responses[x].copy()
            chosen, costs, stats = optimize(len(basis), retained, port.seed, method)
            assert history == list(responses) and costs == scores and meta == stats and chosen == winner
        meta['effects'] = [mag(responses[tuple(2 if i == j else 0 for i in range(len(basis)))]
                               -responses[(0,)*len(basis)]) for j in range(len(basis))]
    history = [[''.join(map(str, x)), score, digest(responses[x].tobytes())] for x, score in scores.items()]
    return dict(winner=list(winner), command=angles(winner).tolist(), calibration=scores[winner],
                history=history, max_guard=max(guards), **meta)


def prepare(label, seed, learned, cold):
    port = Port(label, seed)
    basis, evidence = infer(port, learned, cold)
    live = play(port, basis, 'live')
    for t in evidence['generators']:
        if 'axis' in t and t['axis'] < len(live['effects']):
            t['effect'] = live['effects'][t['axis']]
    evidence['signal'] = min(evidence['singletons']) > TOL and any(
        t.get('deletion', 0.) > TOL and t.get('effect', 0.) > 1e-8 for t in evidence['generators'])
    oracle = port.oracle()
    span = np.linalg.matrix_rank(np.vstack((basis, oracle)), tol=1e-7)
    evidence['same_span'] = bool(len(oracle) == span == len(basis))
    arms = dict(live=live)
    for a in RIVALS:
        arms[a] = play(port, basis if a == 'same_basis' else oracle, a)
    return dict(seed=seed, evidence=evidence, arms=arms, cost=port.cost,
                reference=digest(port.base.tobytes()))


def grade(label, case):
    port = Port(label, case['seed'])
    assert digest(port.base.tobytes()) == case['reference']
    base = port.raw(1)
    ref = view(base, port.power)
    scale = np.linalg.norm(ref)
    evidence = case['evidence']
    for t in evidence['generators']:
        if t['error'] <= TOL:
            y = port.read(np.array(t['command'])*np.pi/4, False, 'test_basis', 1)
            t['test_error'] = mag((view(y, port.power)-ref)/scale)
            t['test_complex'] = mag(y-base)/float(np.linalg.norm(base))
            evidence['valid'] &= t['test_error'] <= TOL
    for arm in case['arms'].values():
        cmd = np.array(arm['command'])
        value = view(port.read(cmd, False, 'test_guard', 1), port.power)
        arm['test_guard'] = mag((value-ref)/scale)
        if arm['test_guard'] > TOL:
            raise ValueError('held-out guard violation')
        result = view(port.read(cmd, True, 'test_rounded', 1), port.power)
        arm['test'] = float(np.sum(((result-ref)/scale)**2))
    case['test_cost'] = port.cost
    start = case['arms']['unchanged']
    for arm in case['arms'].values():
        arm['gain'] = 100*(1-arm['test']/start['test'])
        arm['dev_gain'] = 100*(1-arm['calibration']/start['calibration'])


def summary(cases):
    def measure(a):
        return dict(value=sum(c['arms'][a]['gain'] for c in cases)/len(cases),
                    costs={'models':len(cases),
                           'single probes per model':max(c['cost']['diagnostic'] for c in cases)
                           if a in ('live', 'same_basis') else 0,
                           'rounded queries per model':max(len(c['arms'][a]['history']) for c in cases)})
    strongest = max(RIVALS, key=lambda a:measure(a)['value'])
    print('best', strongest, {a:round(measure(a)['value'], 4) for a in ('live', *RIVALS)}, flush=True)
    return dict(candidate=measure('live'), baseline=measure(strongest),
                signal=sum(c['evidence']['signal'] for c in cases), noise=0, uncertainty=0,
                valid=all(c['evidence']['valid'] for c in cases))


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record = mode == 'record'
    cpu, wall = process_time(), monotonic()
    def clock():
        if record and process_time()-cpu >= 900:
            raise TimeoutError('CPU cap')
    pin, learned, cold = compile_probe(record)
    families = {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        cases = families[label] = []
        base = int(label.split('-')[-1])
        for seed in range(base, base+8):
            clock()
            case = prepare(label, seed, learned, cold)
            cases.append(case)
            ev = case['evidence']
            print(seed, 'rank', ev['rank'], 'witness', ev['signal'], 'same span', ev['same_span'], flush=True)
    decisions = pack(dict(seal=pin, families=families))
    seal('mica_decisions.json', decisions+b'\n', record)
    fixed = json.loads(decisions)['families']
    rows = {}
    for label, cases in fixed.items():
        for case in cases:
            clock()
            grade(label, case)
        rows[label] = summary(cases)
    test = {k:[dict(seed=c['seed'], evidence=c['evidence'], test_cost=c['test_cost'],
                    arms={a:{key:t[key] for key in ('test_guard','test','gain','dev_gain')}
                          for a,t in c['arms'].items()}) for c in v] for k,v in fixed.items()}
    seal('mica_test.json', pack(dict(decisions=digest(decisions), families=test))+b'\n', record)
    seal('mica_pairs.json', pack(dict(plan_sha256=PIN, rows=rows, trials=['mica']))+b'\n', record)
    clock()
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
