"""Freeze a reusable experiment and audit it on unseen model edits.

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_ochre.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark
"""
import json
from resource import RUSAGE_SELF, getrusage
import sys
from time import monotonic, process_time

import numpy as np
import torch

from audit_graft import ROOT, digest, pack, seal, envelope, open_record, transition
from audit_etch import Endpoint, LAB, gaussian
from audit_opal import seal_law
from audit_halite import Station as Parent, code
from parallax import decode, encode
from ochre import ARMS,B,T,PAD,RESERVE,infer,compile_tree,run

PLAN = LAB/'_research/gates/compass-counterfactual/076.plan.json'
PIN = 'cf242735e1d63abb4c2a2f327268189a25587661c1ae727d9b86ddba13494161'
PARENT = 'f99d236bd7156a4506295b4a523ddf3f71d54682410535541438da04b4d05411'
KIND = 'compass.ochre.v1'


class Station(Parent):
    def __init__(self,label,index):
        _,mode,start = label.split('-')
        self.seed = int(start)+index
        self.born = mode=='born'
        self.width = (8,16,32)[index//2]
        self.model = Endpoint(mode,self.width,2+index%2,self.seed)
        rng = np.random.default_rng(self.seed+10000)
        self.x = torch.from_numpy(gaussian(rng,(1,7,self.model.d)))
        self.base = self.model.output(self.x)
        self.original = self.model.weights()

    def measure(self,w):
        return float(abs(self.response(w))**2/T)


def learn(record):
    opal,law,cold = seal_law(False)
    assert pack(law)==pack(cold)
    data = (ROOT/'halite_decisions.json').read_bytes()
    assert digest(data)==PARENT
    scale = infer(json.loads(data))
    print('degree',scale.get('degree'),[t['failures'] for t in scale['tests']],flush=True)
    assert 'degree' in scale
    tree = compile_tree(law,scale)
    payload = dict(plan=PIN,parent=PARENT,opal=opal,law=scale,tree=tree)
    raw = envelope(KIND,payload,[transition({},payload,'compile',0)],'before new responses')
    seal('ochre.holo',raw,record)
    frozen = open_record(raw,digest(raw),KIND)
    fresh = infer(json.loads(data))
    assert pack(fresh)==pack(scale)
    assert pack(compile_tree(cold,fresh))==pack(frozen['tree'])
    direct = dict(law=dict(degree=2),tree=compile_tree(None,fresh))
    print('root',[(k,v) for k,v in tree.items() if k!='children'],flush=True)
    return digest(raw),frozen,direct


def replay(d,item,method,program):
    history = iter(item['log'])
    def read(w,kind):
        obs = next(history)
        assert np.array_equal(w,decode(obs['w'])) and kind==obs['kind']
        return obs['reply']
    rebuilt = run(d,program,method,read)
    assert next(history,None) is None and pack(item)==pack(rebuilt)


def collect(label,index,program,direct):
    st = Station(label,index)
    arms,powers = {},{}
    for method in (*ARMS,'knockout'):
        replies = powers[method] = []
        def read(w,kind):
            if method=='knockout' and kind=='reference':
                old = arms['live']['log'][len(replies)]
                assert old['kind']==kind and np.array_equal(w,decode(old['w']))
                value = powers['live'][len(replies)]
            else:
                value = st.measure(w)
            assert value<=8
            replies.append(value)
            return code(value)
        item = run(st.width,program,method,read)
        replay(st.width,item,method,program)
        arms[method] = item
    # The held-out observer gets only issued commands and replies during replay.
    original = arms['live']
    lookup = {tuple(decode(obs['w'])):obs['reply'] for obs in original['log']}
    def stored(w,kind):
        return lookup[tuple(w)]
    try:
        substitute = run(st.width,direct,'live',stored)
        same = (substitute['choice']==original['choice'] and
                [o['w'] for o in substitute['log']]==[o['w'] for o in original['log']])
    except KeyError:
        same = False
    # Without the archive the initial step must also be legal under degree one.
    blind = np.zeros(st.width,complex)
    blind[0] = RESERVE*8*T/B
    control = [st.measure(blind) for _ in range(2)]
    assert max(control)<=8
    print(st.seed,'calls',[len(arms[m]['log']) for m in ARMS],flush=True)
    return dict(seed=st.seed,arms=arms,powers=powers,same=same,control=control,
                passes=st.model.passes)


def verify(label,index,item):
    st = Station(label,index)
    h = st.row()
    amp = abs(h)
    total = amp.sum()
    assert st.seed==item['seed'] and min(amp)>0 and 0<np.linalg.norm(h)**2<B
    grade = {}
    for method,arm in item['arms'].items():
        errors = []
        for obs,native in zip(arm['log'],item['powers'][method],strict=True):
            w = decode(obs['w'])
            power = float(abs(h@w)**2/T)
            assert code(power)==code(native)==obs['reply'] and abs(power-native)<PAD
            assert power<=obs['bound']+PAD and power<=8 and np.linalg.norm(w)<=1
            errors.append(abs(power-native))
        value = None
        if arm['choice'] is not None:
            out = decode(arm['choice'])
            assert max(abs(abs(out)-1/np.sqrt(len(h))))<1e-12
            value = float(abs(st.response(out))**2*len(h)/total**2)
            assert value<=1+1e-9
        grade[method] = dict(power=value,success=value is not None and value>=.96,
                             max_error=max(errors))
    signs = np.ones(st.width,dtype=complex)
    balance = amp[0]
    for j in 1+np.argsort(-amp[1:],kind='stable'):
        signs[j] = -1 if balance>0 else 1
        balance += signs[j].real*amp[j]
    history = [o for o in item['arms']['live']['log'] if o['kind']=='reference']
    with st.alternate(signs) as shift:
        twin = st.row()
        error = float(max(abs(twin-signs*h))/np.linalg.norm(h))
        assert error<1e-8
        readings = [st.measure(decode(o['w'])) for o in history]
        assert max(readings)<=8 and [code(y) for y in readings]==[o['reply'] for o in history]
        overlap = float(abs(amp@(twin/abs(twin)*(h/amp).conj()))/total)
    signal = grade['live']['success'] and not grade['knockout']['success'] and overlap<.92
    return dict(row=encode(h),grades=grade,signal=signal,passes=st.model.passes,
                twin=dict(signs=signs.real.tolist(),overlap=overlap,shift=shift,
                          error=error,readings=readings))


def score(items,checks):
    def arm(m):
        counts = [len(item['arms'][m]['log']) for item in items]
        total = sum(513-n for n,c in zip(counts,checks,strict=True) if c['grades'][m]['success'])
        return dict(value=total,costs={'installations':len(items),
                    'readings per installation':max(counts),
                    'tree depth':4 if m=='live' else int(m[-1])})
    best = max(ARMS[1:],key=lambda m:arm(m)['value'])
    print('totals',{m:arm(m)['value'] for m in ARMS},best,flush=True)
    return dict(candidate=arm('live'),baseline=arm(best),
                signal=sum(c['signal'] for c in checks),noise=0,uncertainty=0,
                valid=all(c['grades']['live']['success'] for c in checks))


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('record','check') and digest(PLAN.read_bytes())==PIN
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start,wall = process_time(),monotonic()
    record = mode=='record'
    pin,program,direct = learn(record)
    data = {}
    for label in json.loads(PLAN.read_bytes())['holdouts']:
        data[label] = []
        for index in range(6):
            assert process_time()-start<900
            data[label].append(collect(label,index,program,direct))
    raw = pack(dict(seal=pin,families=data))+b'\n'
    seal('ochre_decisions.json',raw,record)
    grades,scores = {},{}
    for label,items in json.loads(raw)['families'].items():
        checks = grades[label] = []
        for index,item in enumerate(items):
            c = verify(label,index,item)
            checks.append(c)
            print(item['seed'],c['grades']['live']['power'],c['signal'],flush=True)
        scores[label] = score(items,checks)
    assert process_time()-start<900
    seal('ochre_test.json',pack(dict(decisions=digest(raw),families=grades))+b'\n',record)
    seal('ochre_pairs.json',pack(dict(plan_sha256=PIN,rows=scores,trials=['ochre']))+b'\n',record)
    print('cpu',process_time()-start,'elapsed',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
