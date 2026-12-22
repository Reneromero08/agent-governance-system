"""Seal decisions before receiving the adapter, then check them on native layers.

FRAME: readout
OFF-FRAME: sparse phase changes in isolated Eigen Buddy R3 models with a one-bit projection monitor
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_kestrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover a measurement from an ambiguity and transport a later adapter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated maintenance interface and compensated model copies, no production edits
"""
from contextlib import contextmanager
import json
from math import pi, tau
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time, monotonic

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, open_record, transition
from audit_fulcrum import LAB, base, multi, adapter, SOURCES
from kestrel import ARMS, MONITOR, PORTS, run

PLAN = LAB/'_research/gates/compass-counterfactual/078.plan.json'
PIN = '13afcc263afb8bf22ed26d6d069c916d70d11c6e6c31d7dbc74fdfe886be8a12'
KIND = 'compass.kestrel.v1'


def real(z):
    return torch.cat([z.real, z.imag], dim=-1)


def move(rows, theta):
    w = torch.complex(*rows.chunk(2, dim=-1))
    return real(w*torch.from_numpy(np.exp(1j*theta)))


def install(seed, k):
    rng = np.random.default_rng(seed+10000)
    common = rng.uniform(0, tau)
    support = rng.choice(PORTS, k, replace=False)
    angles = np.full(32, common)
    angles[support] += rng.uniform(pi/3, 5*pi/3, k)
    other = angles.copy()
    i = support[0]
    if pi/3 <= (other[i]+pi-common)%tau <= 5*pi/3:
        other[i] += pi
    else:
        other[i] = common
        other[next(j for j in PORTS if j not in support)] = common+pi
    assert abs(np.exp(1j*angles)-np.exp(1j*other)).max() > 1.999999
    return angles, other, sorted(map(int, support))


class Station:
    def __init__(self, seed, v2):
        if v2:
            m = adapter.CatalyticForwardAdapterV2(seed=seed)
            train, test, _ = multi.build_multitoken_dataset(seed)
            prompts = [s[:-1] for s in [train[0]]+test[:8]]
            self.x = m.embed_phase(torch.tensor(prompts))
        else:
            m = base.ComplexVocabLM(seed=seed)
            train, test, _ = base.build_code_token_dataset(seed)
            prompts = [list(s) for s,_ in [train[0]]+test[:8]]
            self.x = m.embed_complex(torch.tensor(prompts))
        self.m = m
        self.ang = m.core.layers[-1]['phase'].double().ang
        self.p = m.head_proj.double().weight
        self.hash = self.stamp()
        self.source = self.features()
        assert self.source.dtype == torch.complex128 and self.source.shape == (9,32)
        assert self.source[0].abs().min() > 0
        self.previous = self.project(self.source)
        self.outputs = torch.tanh(self.previous) @ m.w_out.double()

    def stamp(self):
        return base.sha256_tensors([self.ang, self.p, self.m.w_out])

    def features(self):
        return self.m.core(self.x)[0][:,-1,:]

    def project(self, z):
        return self.m.head_proj(real(z))

    @contextmanager
    def rotated(self, angles):
        a, p = self.ang.clone(), self.p.clone()
        try:
            self.ang.add_(torch.from_numpy(angles))
            self.p.copy_(move(p, angles))
            target = self.features()
            h = self.project(target)
            outputs = torch.tanh(h) @ self.m.w_out.double()
            gap = float((self.outputs-outputs).abs().max())
            assert gap < 1e-10
            yield target, gap
        finally:
            self.ang.copy_(a)
            self.p.copy_(p)
            assert self.stamp() == self.hash

    def monitor(self, target, angles):
        # Only expose the bit. Validate a real projection write independently.
        donor = self.source[0]
        row = self.p[0].clone()
        carrier = target[:1]
        before = self.project(carrier)[0,0].item()

        def query(js, angle, subtract):
            v = np.zeros(32)
            v[list(js)] = 1.
            if subtract:
                v[0] = -len(js)
            v /= np.linalg.norm(v)
            w = torch.from_numpy(v*np.exp(1j*angle))*donor/donor.abs().square()
            try:
                self.p[0].add_(real(w))
                delta = self.project(carrier)[0,0].item()-before
            finally:
                self.p[0].copy_(row)
            check = float(v @ np.cos(angles-angle))
            assert abs(delta-check) < 1e-9 and abs(check-MONITOR) > 1e-9
            return delta > MONITOR
        return query


def acquire(k, arm, query):
    log = []

    def read(js, angle, subtract):
        assert len(log) < 400
        bit = query(js, angle, subtract)
        log.append([list(js), angle, subtract, bit])
        return bit

    item = run(k, arm, read)
    item['calls'] = log
    return item


def cold(k, arm, item):
    stream = iter(item['calls'])

    def reply(js, angle, subtract):
        q = next(stream)
        assert q[:-1] == [list(js), angle, subtract]
        return q[-1]

    assert pack(acquire(k, arm, reply)) == pack(item)
    assert next(stream, None) is None


def measure(st, seed, k):
    angles, other, _ = install(seed, k)
    with st.rotated(angles) as (target, gap):
        read = st.monitor(target, angles)
        trials = {}
        for arm in ARMS:
            trials[arm] = acquire(k, arm, read)
            cold(k, arm, trials[arm])
    live = trials['live']
    first = live['calls'][0]
    assert first[0] == [0] and not first[2]
    with st.rotated(other) as (twin, second):
        assert st.monitor(twin, other)(*first[:-1]) == first[-1]
    cut = [1.5*pi if first[-1] else .5*pi]*32
    assert st.hash == st.stamp()
    return dict(seed=seed, k=k, start=st.hash, shifts=[gap, second], trials=trials,
                cut=cut, sham=np.roll(live['angles'], 1).tolist())


def grade(st, item):
    seed, k = item['seed'], item['k']
    angles, other, truth = install(seed, k)
    assert st.hash == item['start']
    rng = np.random.default_rng(seed+20000)
    u, v = rng.normal(size=32), rng.normal(size=64)
    patch = torch.from_numpy(np.outer(u/np.linalg.norm(u), v/np.linalg.norm(v)))
    wanted = real(st.source[1:]) @ patch.T
    assert float(wanted.norm()) > 0
    commands = {key:d['angles'] for key,d in item['trials'].items()}
    commands.update(cut=item['cut'], sham=item['sham'])
    results = {}
    with st.rotated(angles) as (target, _):
        p = st.p.clone()
        before = st.project(target[1:])
        for name, command in commands.items():
            theta = np.asarray(command)
            try:
                st.p.add_(move(patch, theta))
                actual = st.project(target[1:])-before
            finally:
                st.p.copy_(p)
            error = float((actual-wanted).norm()/wanted.norm())
            chord = float(np.max(abs(np.exp(1j*theta)-np.exp(1j*angles))))
            results[name] = dict(error=error, chord=chord, success=error <= .01 and chord <= .001)
    assert st.hash == st.stamp()
    distance = float(abs(np.exp(1j*angles)-np.exp(1j*other)).max())
    return dict(truth=truth, angles=angles.tolist(), twin=other.tolist(), distance=distance,
                patch=digest(patch.numpy().tobytes()), results=results)


def evaluate(items, checks):
    def arm(name):
        bills = [len(i['trials'][name]['calls']) for i in items]
        value = sum(401-b for b,c in zip(bills, checks, strict=True) if c['results'][name]['success'])
        return dict(value=value, costs={'models':len(items), 'bit queries per model':max(bills)})

    scores = {m:arm(m)['value'] for m in ARMS}
    rival = max((m for m in ARMS if m not in ('live','freeze','algebra')), key=scores.get)
    hits = sum(c['results']['live']['success'] for c in checks)
    signal = sum(c['results']['live']['success'] and not c['results']['cut']['success']
                 and c['distance'] > .002 for c in checks)
    noise = sum(c['results']['sham']['success'] for c in checks)
    row = dict(candidate=arm('live'), baseline=arm(rival), signal=signal, noise=noise,
               uncertainty=0, valid=hits == len(items))
    print(rival, 'hits', hits, '/', len(items), scores, flush=True)
    return dict(rival=rival, scores=scores, items=checks), row


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','check') and digest(PLAN.read_bytes()) == PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start, wall = process_time(), monotonic()
    record = mode == 'record'
    for module, pin in SOURCES.items():
        assert digest(Path(module.__file__).read_bytes()) == pin
    data, grades, rows = {}, {}, {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        data[label] = []
        for j in range(4):
            seed = int(label.split('-')[-1])+j
            item = measure(Station(seed, '-v2-' in label), seed, j+1)
            data[label].append(item)
            print(seed, len(item['trials']['live']['calls']), flush=True)
            assert process_time()-start < 600
    payload = dict(plan=PIN, families=data)
    raw = envelope(KIND, payload, [transition({}, payload, 'diagnose', 0)], 'before patch disclosure')
    seal('kestrel.holo', raw, record)
    frozen = open_record(raw, digest(raw), KIND)
    for label, items in frozen['families'].items():
        checks = [grade(Station(i['seed'], '-v2-' in label), i) for i in items]
        grades[label], rows[label] = evaluate(items, checks)
    seal('kestrel_test.json', pack(dict(holo=digest(raw), families=grades))+b'\n', record)
    seal('kestrel_pairs.json', pack(dict(plan_sha256=PIN, rows=rows, trials=['kestrel']))+b'\n', record)
    assert process_time()-start < 600
    print('cpu', process_time()-start, 'elapsed', monotonic()-wall, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
