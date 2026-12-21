"""One stream of anonymous services. All grading and knockouts are external.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B audit_spindle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing learning which experiments to compose
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from random import Random
import resource
import shlex
import sys
import textwrap
from time import process_time

from spindle import N, LIMIT, PAIRS, learn, diagnose

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_expanding_compass'))
from geometry import digest, pack, envelope, open_record, transition, schema

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/008.plan.json'
KIND = 'compass.spindle.v1'
MODES = ('live','cut','cold','reverse','random','short','early','uniform')
CONFIGS = list(product((False,True),repeat=4))
DIRTY = bytes(range(151,151+LIMIT))
PIN = digest(DIRTY)


def serve(family,config,w):
    a,b,c,d = CONFIGS[config]
    try:
        if family==0:
            output = csv.reader([w],delimiter=',;'[a],quotechar="'\""[b],
                                skipinitialspace=c,doublequote=d)
        elif family==1:
            output = shlex.shlex(w,posix=a,punctuation_chars=';' if d else '')
            output.commenters = '#' if c else ''
            output.whitespace_split = b
        else:
            output = textwrap.wrap(w,width=8 if a else 5,drop_whitespace=b,
                                   replace_whitespace=c,break_long_words=d)
        return pack(['ok',list(output)])
    except (csv.Error,ValueError) as e:
        return pack(['error',type(e).__name__])


class Device:
    def __init__(self,family):
        self.family = family
        self.tape = bytearray(DIRTY)
        self.cost = Counter()
        self.answers = {}

    def query(self,config,w):
        data = w.encode('ascii')
        n = len(data)
        assert 0<n<=LIMIT
        before = self.tape[:n]
        try:
            self.tape[:n] = data
            out = serve(self.family,config,self.tape[:n].decode('ascii'))
        finally:
            self.tape[:n] = before
        assert self.tape==DIRTY and digest(self.tape)==PIN
        self.cost.update(calls=1,inputs=n,outputs=len(out),restored=n)
        # Exact interned outputs. IDs cannot be used as an ordinal signal.
        return self.answers.setdefault(out,len(self.answers))


def inspect(log,columns,masks,forbid):
    prior = set()
    ancestry = []
    for k,row in enumerate(log):
        w = row['word']
        if row['parent']:
            assert masks[k]!=forbid
        edges = [i for i,(p,q) in enumerate(PAIRS) if columns[k][p]!=columns[k][q]]
        assert [i for i in edges if i not in prior]==row['new']
        prior.update(edges)
        chain = []
        if row['edit']:
            x,y,l,r,gap,_ = row['edit']
            assert x<k and y<k and log[x]['parent'] and log[y]['parent']
            assert w==log[x]['word'][:gap]+log[y]['word'][l:r]+log[x]['word'][gap:]
            chain = max(ancestry[x],ancestry[y],key=len)
        ancestry.append(chain+[k] if row['new'] else [])
    return sorted(set(range(len(PAIRS)))-prior),max(ancestry,key=len)


def trial(family,mode,incoming,refs,racks,forbid=None):
    dev = Device(family)
    controls = list(reversed(refs)) if mode=='reverse' else refs
    state,log,columns,masks,work = learn(mode,incoming,
        lambda i,w: dev.query(controls[i],w),117081+family,forbid)
    setup = dict(dev.cost)
    missing,line = inspect(log,columns,masks,forbid)
    words = [r['word'] for r in log]
    signatures = list(zip(*columns))
    by_config = {x:signatures[i] for i,x in enumerate(controls)}
    deployments = []
    unresolved = 0
    max_calls = 0
    for rack in racks:
        support,trace = diagnose(words,columns,lambda i,w: dev.query(rack[i],w),work)
        # Independent complete equivalence classes of the purchased suite.
        expected = {i:{j for j,s in enumerate(signatures) if s==by_config[x]}
                    for i,x in enumerate(rack)}
        assert support==expected
        assert all(signatures[controls.index(rack[i])][j]==v for i,j,v in trace)
        unresolved += any(len(group)>1 for group in expected.values())
        max_calls = max(max_calls,len(trace))
        deployments.append([(i,j) for i,j,_ in trace])
    bill = dev.cost['calls']*16+dev.cost['inputs']+4096*unresolved
    stats = dict(bill=bill,setup=setup,all=dict(dev.cost),unresolved=unresolved,
                 missing=missing,line=line,work=dict(work),max_calls=max_calls,
                 retained=len(pack(state)),n=len(words),length=max(map(len,words)))
    result = dict(stats=stats,programs=log,replies=columns,traces=deployments,
                  outputs=[out.decode('ascii') for out in dev.answers],state=digest(pack(state)))
    return result,state,masks


def cut_tests(family,incoming,refs,racks,live,masks):
    s = live['stats']
    cuts = []
    length = longest = 0
    for parent,child in zip(s['line'],s['line'][1:]):
        result,_,_ = trial(family,'live',incoming,refs,racks,masks[parent])
        c = result['stats']
        lost = sorted(set(live['programs'][child]['new']) & set(c['missing']))
        necessary = bool(lost and c['unresolved']>s['unresolved'])
        length = length+1 if necessary else 0
        longest = max(longest,length)
        cuts.append(dict(parent=parent,child=child,lost=lost,necessary=necessary,
                         stats=c,receipt=digest(pack(result))))
    return dict(cuts=cuts,links=longest)


def seal(name,raw,record):
    path = ROOT/name
    if record:
        with path.open('xb') as f:
            f.write(raw)
    assert path.read_bytes()==raw


def run(record):
    t = process_time()
    frozen = PLAN.read_bytes()
    names = json.loads(frozen)['holdouts']
    stored = {m:{} for m in MODES}
    histories = {m:[] for m in MODES}
    rows = {}
    stream = []
    for f,name in enumerate(names):
        rng = Random(951701+f)
        refs = rng.sample(range(N),N)
        racks = [rng.sample(range(N),N) for _ in range(96)]
        incoming = stored['live']
        data = {}
        for mode in MODES:
            before = {} if mode=='cold' else stored[mode]
            start = process_time()
            result,state,masks = trial(f,mode,before,refs,racks)
            history = histories[mode] if mode!='cold' else []
            history.append(transition(before,state,'learn experiment supply',len(history)))
            boundary = 'offer strings and conditional split counts only'
            packet = envelope(KIND,state,history,boundary)
            if mode=='live':
                live_masks = masks
                if f==1:
                    # Replay the failed serialization exactly. Never import a rejected packet.
                    rejected = envelope(KIND,state,[history[-1]],boundary)
                    assert digest(rejected)=='115ebe85f8c81bc32d95a29d9d3f42eb97e97dc2d6835a47993bf60416d3fb1a'
                    seal('spindle_rejected.json',rejected,False)
                    assert schema.validate_holo_object(json.loads(rejected))==[
                        'H5: non-monotonic path_history index at 0: 1']
                seal('spindle'+str(f)+'.holo',packet,record and f!=0)
                packet = (ROOT/('spindle'+str(f)+'.holo')).read_bytes()
            stored[mode] = open_record(packet,digest(packet),KIND)
            assert stored[mode]==state
            data[mode] = result
            s = result['stats']
            print(name,mode,s['bill'],len(s['missing']),s['line'],round(process_time()-start,3),flush=True)
        link = cut_tests(f,incoming,refs,racks,data['live'],live_masks)
        if f==0:
            assert [data[m]['stats']['bill'] for m in MODES]==[
                487208,490149,487208,487208,480770,463234,480770,487310]
            assert link['links']==0
        print('links',link['links'],flush=True)
        def arm(mode):
            q = data[mode]['stats']
            return dict(value=q['bill'],costs={'columns':q['n'],'bytes':q['length'],
                        'diagnostic calls per rack':q['max_calls']})
        direct = min(('short','random','early','uniform'),key=lambda m:arm(m)['value'])
        a,b = data['live'],data['reverse']
        noise = sum(x['word']!=y['word'] for x,y in zip(a['programs'],b['programs'],strict=True))
        noise += sum(x!=y for x,y in zip(a['traces'],b['traces'],strict=True))
        rows[name] = dict(candidate=arm('live'),baseline=arm(direct),uncertainty=0,
                          noise=noise,valid=a['stats']['unresolved']==0,
                          signal=max(0,arm('cut')['value']-arm('live')['value']))
        stream.append(dict(name=name,refs=refs,racks=racks,arms=data,baseline=direct,**link))
    ledger = b''.join(pack(r)+b'\n' for r in stream)
    seal('spindle_stream.jsonl',ledger,record)
    seal('spindle_pairs.json',pack(dict(plan_sha256=digest(frozen),
        trials=['one-cross-library-stream'],rows=rows))+b'\n',record)
    print(digest(ledger),len(ledger),'CPU',process_time()-t,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['check'],['record'])
    run(sys.argv[1]=='record')
