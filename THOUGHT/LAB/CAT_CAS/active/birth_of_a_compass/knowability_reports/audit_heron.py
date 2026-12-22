"""Apply blind projection tests, retain countermodels and grade late patches.

FRAME: readout
OFF-FRAME: compensated Eigen Buddy R3 frames and a one-bit scalar patch comparator
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_heron.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn a measured coordinate into a universal test of proposed transfers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated frame changes on isolated models and a supplied experiment language
"""
from math import cos, pi, tau
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import process_time, monotonic
import json
import sys

import torch
import numpy as np

from audit_graft import ROOT, digest, envelope, open_record, pack, seal, transition
from audit_kestrel import Station, LAB, base, multi, real, move, SOURCES
from heron import ARMS, T, fit, operate

PIN = 'e5ae68e1d6f13403736b580d35d05a5fd8bdd17b4a4a4ffb2e17325b900f4145'
PLAN = LAB/'_research/gates/compass-counterfactual/079.plan.json'
KIND = 'compass.heron.v1'


def setup(label,j):
    v2 = '-quotient-' in label
    seed = int(label.split('-')[-1])+j
    st = Station(seed,v2)
    if v2:
        train = [s[:-1] for s in multi.build_multitoken_dataset(seed)[0]]
        embed = st.m.embed_phase
    else:
        train = [s for s,_ in base.build_code_token_dataset(seed)[0]]
        embed = st.m.embed_complex
    ids = list(dict.fromkeys(y for s in train for y in s))[:8]
    assert len(ids) == 8
    bank = embed(torch.tensor(ids)[:,None])[:,0].to(torch.complex128).numpy()
    bank = bank/abs(bank)
    rng = np.random.default_rng(seed+10000)
    x,y = rng.choice(8,2,replace=False)
    field = bank[x]/bank[y] if v2 else bank[x]*bank[y]
    theta = np.angle(field)+rng.uniform(0,tau)
    n = [0,1,0,2,0,3][j]
    where = rng.choice(32,n,replace=False)
    theta[where] = rng.uniform(0,tau,n)
    design = dict(seed=seed, ids=ids, pair=[int(x),int(y)], replaced=where.tolist())
    return st, bank, theta, design


def encode(w):
    return np.column_stack([w.real,w.imag]).tolist()


def coeff(q):
    return np.array([complex(x,y) for x,y in q['w']])


def response(theta, js, w):
    return float(np.vdot(w,np.exp(1j*theta[js])).real)


def monitor(st, target, theta):
    donor = st.source[0]
    before = st.project(target[:1])[0,0].item()
    row = st.p[0].clone()

    def query(js, w):
        assert len(set(js)) == len(js) == len(w) and abs(np.linalg.norm(w)-1) < 1e-12
        local = np.zeros(32, dtype=complex)
        local[js] = w
        patch = torch.from_numpy(local)*donor/donor.abs().square()
        try:
            st.p[0].add_(real(patch))
            change = st.project(target[:1])[0,0].item()-before
        finally:
            st.p[0].copy_(row)
        check = response(theta,js,w)
        assert abs(change-check) < 1e-11 and abs(check-T) > 1e-11 and abs(change-T) > 1e-11
        assert (change > T) == (check > T)
        return change > T
    return query


def session(bank, mode, query):
    calls = []

    def read(kind, js, weights):
        assert len(calls) < 512
        w = np.asarray(weights,dtype=complex)
        w = w/np.linalg.norm(w)
        bit = query(js,w)
        calls.append(dict(kind=kind, js=js, w=encode(w), bit=bit))
        return bit

    item = operate(bank,mode,read)
    return dict(**item,calls=calls)


def cold(bank,mode,item):
    stream = iter(item['calls'])

    def query(js,w):
        old = next(stream)
        assert old['js'] == js and old['w'] == encode(w)
        return old['bit']
    assert pack(session(bank,mode,query)) == pack(item)
    assert next(stream,None) is None


def witness(st, theta, item):
    log = item['calls']
    for i,q in enumerate(log):
        if q['kind'] != 'test' or not q['bit'] or len(q['js']) < 3:
            continue
        previous = log[:i]
        used = {j for old in previous for j in old['js']}
        for j in sorted(q['js'][:-1], key=lambda j:(j in used,j)):
            twin = theta.copy()
            twin[j] += pi
            def simulate(old):
                return response(twin,old['js'],coeff(old))
            if any((simulate(old)>T) != old['bit'] for old in previous) or simulate(q)>T:
                continue
            if min(abs(simulate(old)-T) for old in log[:i+1]) <= 1e-11:
                continue
            with st.rotated(twin) as (target,gap):
                query = monitor(st,target,twin)
                for old in previous:
                    assert query(old['js'],coeff(old)) == old['bit']
                assert not query(q['js'],coeff(q))
            return dict(channel=j, call=i, old_gap=gap, checked=i+1, unseen=j not in used)
    return None


def acquire(label,j):
    st, bank, theta, design = setup(label,j)
    with st.rotated(theta) as (target,gap):
        query = monitor(st,target,theta)
        arms = {m:session(bank,m,query) for m in ARMS}
    for m in ARMS:
        cold(bank,m,arms[m])
    assert st.stamp() == st.hash
    return dict(hash=st.hash, bank=encode(bank.reshape(-1)), gap=gap, arms=arms)


def grade(label,j,item):
    st, bank, theta, design = setup(label,j)
    assert st.hash == item['hash'] and encode(bank.reshape(-1)) == item['bank']
    twin = witness(st,theta,item['arms']['live'])
    rng = np.random.default_rng(design['seed']+20000)
    u,v = rng.normal(size=32),rng.normal(size=64)
    patch = torch.from_numpy(np.outer(u/np.linalg.norm(u),v/np.linalg.norm(v)))
    wanted = real(st.source[1:])@patch.T
    assert float(wanted.norm()) > 0
    commands = {m:arm['angles'] for m,arm in item['arms'].items()}
    commands['sham'] = np.roll(commands['live'],1).tolist()
    results = {}
    with st.rotated(theta) as (target,gap):
        p = st.p.clone()
        before = st.project(target[1:])
        for name,values in commands.items():
            angles = np.asarray(values)
            try:
                st.p.add_(move(patch,angles))
                delta = st.project(target[1:])-before
            finally:
                st.p.copy_(p)
            error = float((delta-wanted).norm()/wanted.norm())
            chord = float(max(abs(np.exp(1j*angles)-np.exp(1j*theta))))
            assert name == 'sham' or chord <= .001, (name,chord)
            results[name] = dict(error=error,chord=chord,success=error <= .01 and chord <= .001)
    return dict(design=design, truth=theta.tolist(), witness=twin, grades=results,
                patch=digest(patch.numpy().tobytes()))


def evaluate(items,checks):
    def arm(m):
        counts = [len(i['arms'][m]['calls']) for i in items]
        score = sum((513-n)*int(c['grades'][m]['success']) for n,c in zip(counts,checks,strict=True))
        return dict(value=score, costs={'models':len(items),'comparisons per model':max(counts)})
    scores = {m:arm(m)['value'] for m in ARMS}
    rival = max((m for m in ARMS if m not in ('live','algebra')),key=scores.get)
    hits = sum(i['grades']['live']['success'] for i in checks)
    signal = sum(i['grades']['live']['success'] and i['witness'] is not None for i in checks)
    noise = sum(i['grades']['sham']['success'] for i in checks)
    print('hits',hits,'/',len(checks),'signal',signal,'rival',rival,scores,flush=True)
    row = dict(candidate=arm('live'),baseline=arm(rival),signal=signal,noise=noise,
               uncertainty=0,valid=hits == len(items))
    return dict(scores=scores, rival=rival, items=checks), row


def rules(families):
    keys = {(32,0)}
    for group in families.values():
        for item in group:
            arm = item['arms']['live']
            keys.update((31,d) for d,_ in arm['pilots'])
            keys.update((len(x['group']),arm['depth']) for x in arm['checks'])
    return [dict(n=n,depth=depth, **fit(n,depth)) for n,depth in sorted(keys)]


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('check','record') and digest(PLAN.read_bytes()) == PIN
    start,wall = process_time(),monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for module, pin in SOURCES.items():
        assert digest(Path(module.__file__).read_bytes()) == pin
    assert digest((ROOT/'audit_kestrel.py').read_bytes()) == '2fd9c555e70cc9a97fe53b3f8f942a1b199c766d4df1a86eccd506d84263e297'
    families, rows, grades = {}, {}, {}
    record = mode == 'record'
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        families[label] = []
        for j in range(6):
            item = acquire(label,j)
            families[label].append(item)
            print(label,j,item['arms']['live'].get('depth'),
                  [len(t['calls']) for t in item['arms'].values()],flush=True)
            assert process_time()-start < 900
    programs = rules(families)
    fit.cache_clear()
    assert pack(rules(families)) == pack(programs)
    payload = dict(plan=PIN, rules=programs, families=families)
    raw = envelope(KIND,payload,[transition({},payload,'fit',0)],'before patch disclosure')
    seal('heron.holo',raw,record)
    frozen = open_record(raw,digest(raw),KIND)
    for label,items in frozen['families'].items():
        checks = [grade(label,j,i) for j,i in enumerate(items)]
        grades[label],rows[label] = evaluate(items,checks)
    seal('heron_test.json',pack(dict(holo=digest(raw),families=grades))+b'\n',record)
    seal('heron_pairs.json',pack(dict(plan_sha256=PIN,rows=rows,trials=['heron']))+b'\n',record)
    assert process_time()-start < 900
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
