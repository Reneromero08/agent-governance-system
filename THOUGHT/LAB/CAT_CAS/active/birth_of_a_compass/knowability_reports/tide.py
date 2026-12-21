"""Create and price reusable challenges from finished forecasts.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_tide.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import reduce
from operator import and_,or_
from briar import apply,predict,probe,regions


def step(u,log,x):
    return (reduce(or_,(y for a,y in log if a&x==a),x),
            reduce(and_,(y for a,y in log if a&x==x),u))


def signature(u,p,l,old):
    return sum(1<<i for i in range(8) if apply(u,1<<i,p,l,old))


def invent(n,history,log):
    u = (1<<n)-1
    # Which final states still needed fixed-point evidence at job entry?
    pending = []
    for j,(s,z,begin,end,_) in enumerate(history):
        if end==begin:
            continue
        gap = step(u,log[:begin],z)[1]&~z
        if gap:
            pending.append((j,z,gap))
    proposals = []
    old = 0
    observed = dict(log)
    for j,(s,z,begin,end,trace) in enumerate(history):
        for k,(p,l) in enumerate(trace):
            active = signature(u,p,l,old)
            for table in range(256):
                if table&~active:
                    continue
                q = apply(u,table,p,l,old)
                if q&~l or q in observed:
                    continue
                lower,upper = step(u,log,q)
                helps = []
                for job,target,gap in pending:
                    if job<=j or target&~q:
                        continue
                    possible = upper&~gap
                    if not lower&~possible and possible&~l:
                        helps.append([job,possible])
                if helps:
                    proposals.append([len(helps),j,k,table,active,q,helps])
        old |= s
    proposals.sort(key=lambda a:(-a[0],a[1],a[2],a[3]))
    program = proposals[0][3:5] if proposals else None
    return program,proposals


def learn(n,history,log,prior,arm):
    if not prior:
        if arm=='direct':
            # Notice a later new paid stable singleton following a difficult job.
            pilot = any(s==z and s.bit_count()==1 and b<e and
                        any(r[3]-r[2]>1 for r in history[:j])
                        for j,(s,z,b,e,_) in enumerate(history))
            program,candidates = ('split' if pilot else None),[]
        else:
            program,candidates = invent(n,history,log)
        return dict(program=program,bill=len(log),width=n),candidates
    assert prior['width']==n
    keep = prior['program'] if len(log)<prior['bill'] else None
    return dict(program=keep,bill=len(log),width=n),[]


class Agent:
    def __init__(self,n,code,program,read):
        self.u = (1<<n)-1
        self.code = code
        self.program = program
        self.read = read
        self.log = []
        self.jobs = []
        self.old = 0
        self.departure = None

    def job(self,s):
        begin = len(self.log)
        trace = []
        while True:
            l,h = predict(self.u,self.log,s,self.code)
            if l==h:
                break
            q = probe(regions(self.u,s,l,h),self.code['policy'][0])
            assert q==l and q not in dict(self.log)
            if len(self.log)>begin and self.departure is None:
                p = self.log[-1][0]
                trace.append([p,l])
                if self.program=='split':
                    choice = p|(l&self.old)
                elif self.program and signature(self.u,p,l,self.old)==self.program[1]:
                    choice = apply(self.u,self.program[0],p,l,self.old)
                else:
                    choice = l
                if choice!=l and choice not in dict(self.log):
                    self.departure = [len(self.jobs),len(self.log),choice,l]
                    q = choice
            self.log.append([q,self.read(q)])
            assert len(self.log)-begin<=self.u.bit_length()+1
        self.jobs.append([s,l,begin,len(self.log),trace])
        self.old |= s
        return l
