"""One sealed self-practice stream, cold scoring and verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import Counter
import json
from random import Random
import resource
import sys
from time import perf_counter,process_time

from climb import Student, Bank, calibrate
from climb_bounds import verify, headless
from climb_search import Fast, tables, solve, CAP
from outlook import ROOT, digest,pack,transition,envelope,open_record

PLAN=ROOT.parents[3]/'_research/gates/compass-counterfactual/007.plan.json'
FILE=ROOT/'climb_stream.jsonl'
PAIRS=ROOT/'climb_pairs.json'
PACKET=ROOT/'climb.holo'
KIND='compass.climb.v1'
MODES=('live','roots','cut','base','local','pair','rename')


class Device:
    def __init__(self,i):
        rng=Random(937201+i)
        width=3 if not i else 4
        cells=[(r,c) for r in range(3) for c in range(width) if i!=2 or (r,c)!=(0,0)]
        dirs=[(1,0),(-1,0),(0,1),(0,-1)]
        rng.shuffle(cells)
        rng.shuffle(dirs)
        self.p=cells.index((2,width-1))
        self.goal=tuple(range(len(cells)))
        self.adj=[]
        for b,(r,c) in enumerate(cells):
            self.adj.append([cells.index((r+x,c+y)) if (r+x,c+y) in cells else b for x,y in dirs])
        self.rng=rng
        self.tape=bytearray(self.goal)
        self.origin=digest(self.tape)
        self.calls=0

    def query(self,s,a):
        self.calls+=1
        self.tape[:]=bytes(s)
        b=self.tape.index(self.p)
        c=self.adj[b][a]
        self.tape[b],self.tape[c]=self.tape[c],self.tape[b]
        out=tuple(self.tape)
        self.tape[b],self.tape[c]=self.tape[c],self.tape[b]
        assert tuple(self.tape)==s
        self.tape[:]=bytes(self.goal)
        assert digest(self.tape)==self.origin
        return out

    def draw(self):
        s=self.goal
        last=None
        for _ in range(self.rng.randint(20,70)):
            b=s.index(self.p)
            allowed=[a for a,c in enumerate(self.adj[b]) if c!=b]
            a=self.rng.choice([a for a in allowed if self.adj[b][a]!=last] or allowed)
            last=b
            s=self.query(s,a)
        return s

    def verify(self,s,path):
        for a in path:
            s=self.query(s,a)
        assert s==self.goal


def normalize(s,goal):
    return tuple(goal.index(t) for t in s)


def write(path,raw,record):
    if record:
        with path.open('xb') as f:
            f.write(raw)
    assert path.read_bytes()==raw
    print(path.name,digest(raw))


def setup(record):
    student=Student()
    lessons,graphs,devices=[],[],[]
    state={}
    chain=[]
    for i in range(3):
        dev=Device(i)
        g=calibrate(dev.goal,dev.query)
        assert dev.calls==4*g.n
        bank,ledger=student.practice(g)
        report=verify(g,ledger)
        lesson=dict(device=i,calibration=dev.calls,practice=ledger,proof=report)
        lessons.append(lesson)
        graphs.append(g)
        devices.append(dev)
        new={**state,str(i):dict(pivot=g.p,edges=g.edges,rules=bank.rules)}
        chain.append(transition(state,new,'acquire certified predicates',i))
        state=new
    raw=envelope(KIND,state,chain,'select applicable graph and estimate remaining work')
    write(PACKET,raw,record)
    recovered=open_record(PACKET.read_bytes(),digest(raw),KIND)
    assert pack(recovered)==pack(state)
    return lessons,graphs,devices,recovered


def trial(i,name,lesson,g,dev,bank,records):
    train=lesson['practice']
    proof=lesson['proof']
    assert len(train['log'])<=2048 and len(bank.rules)<=512
    assert tuple(tuple(a) for a in g.edges)==g.edges
    roots=Bank(g,[r for r in bank.rules if all(j is None for j in r['parents'])])
    cut=headless(g,bank,proof)
    tab,pay=tables(g)
    fast=Fast(bank)
    data=dict(live=fast,roots=Fast(roots),cut=Fast(cut),base=None,local=None,pair=tab,rename=fast)
    counts={k:Counter(calibration=lesson['calibration'],
                      practice=train['moves'] if k in ('live','roots','cut','rename') else 0,
                      construction=pay if k=='pair' else 0) for k in MODES}
    noise=0
    records.append(lesson)
    for j in range(256):
        s=dev.draw()
        outputs={}
        lens=set()
        for mode in MODES:
            inp=s
            if mode=='rename':
                bij=lambda z:tuple(77-v for v in z)
                inp=normalize(bij(s),bij(dev.goal))
            r=solve(g,inp,mode,data[mode])
            assert r['generated']+r['look']<=CAP
            outputs[mode]=r
            c=counts[mode]
            for field in ('generated','look','checked'):
                c[field]+=r[field]
            c['max moves']=max(c['max moves'],r['generated']+r['look'])
            c['peak']=max(c['peak'],r['peak'])
            if r['path'] is None:
                c['fails']+=1
                c['search']+=CAP
            else:
                dev.verify(s,r['path'])
                lens.add(len(r['path']))
                c['search']+=r['generated']+r['look']
                c['execute']+=len(r['path'])
        assert len(lens)<=1
        noise+=int(outputs['live']!=outputs['rename'])
        records.append(dict(board=i,case=j,start=s,results=outputs))
    for mode,c in counts.items():
        c['value']=sum(c[k] for k in ('calibration','practice','construction','search','execute'))
    competitors=('base','local','pair')
    eligible=[k for k in competitors if counts[k]['fails']<=counts['live']['fails']]
    best=min(eligible or competitors,key=lambda k:counts[k]['value'])
    def arm(k):
        return dict(value=counts[k]['value'],costs={'search moves':counts[k]['max moves'],
            'practice inspections':train['inspected'] if k=='live' else 0,
            'rules':len(bank.rules) if k=='live' else 0})
    valid=all(counts['live']['fails']<=counts[k]['fails'] for k in competitors)
    records.append(dict(name=name,counts=counts,best=best,noise=noise,
                        table_cells=sum(len(d) for _,d in tab),calls_with_grading=dev.calls))
    print(name,'rules',len(bank.rules),'chain',proof['chain'],'best',best,
          {k:(256-c['fails'],c['value']) for k,c in counts.items()})
    return dict(candidate=arm('live'),baseline=arm(best),valid=valid,uncertainty=0,noise=noise,
                signal=max(0,counts['roots']['value']-counts['live']['value']))


def run(record):
    assert __debug__
    wall,cpu=perf_counter(),process_time()
    plan=PLAN.read_bytes()
    names=json.loads(plan)['holdouts']
    lessons,graphs,devices,state=setup(record)
    records=[]
    rows={}
    for i,name in enumerate(names):
        g=graphs[i]
        assert pack(g.edges)==pack(state[str(i)]['edges']) and g.p==state[str(i)]['pivot']
        bank=Bank(g,state[str(i)]['rules'])
        rows[name]=trial(i,name,lessons[i],g,devices[i],bank,records)
    write(FILE,b''.join(pack(r)+b'\n' for r in records),record)
    write(PAIRS,pack(dict(plan_sha256=digest(plan),trials=['one-climb-stream'],rows=rows))+b'\n',record)
    print('wall CPU',perf_counter()-wall,process_time()-cpu,
          'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
