"""Compare all inquiry methods with the same final ambiguity guard and query allowance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from random import Random
from hashlib import sha256
from evidence import check,pack,take,ident
from sensor_program import act,cost,indices
from future_questions import ids,VOLUME,BALANCE,CONFLICT,unique
from score_reliability import audit
from meter import meter
from unlabeled_meter import bit

EXACT = '77172ce0598d14cdfb8de46e4323bed63d4f5a7720d59a098c1849ff091afaeb'
ARMS = ('fixed','continued','volume','conflict','ablate','learned')


def continue_from(n,reader,log):
    class Next(Exception):
        pass
    history = dict(log)
    def ask(q):
        if q not in history:
            raise Next(q)
        return history[q]
    try:
        act(n,reader[20],ask)
    except Next as ex:
        return ex.args[0]
    return None


class Trial:
    def __init__(self,reader,model,arm):
        self.model = model
        self.arm = arm
        self.reader = reader
        self.nodes = {}
        self.leaves = []
        self.scans = self.work = self.visits = 0
        self.fixed = Random(991651+model.n).sample(range(1,model.full),model.cap)
        self.exact = take('fault_tree.holo',EXACT)['tree'] if arm=='exact' else None
        self.log = sha256()
        self.traces = 0

    def question(self,log,state,left):
        if self.arm=='fixed':
            return self.fixed[len(log)],1
        if self.arm=='exact':
            tree = self.exact
            for q,z in log:
                check(tree[0]==q,'Changed exact prefix')
                tree = tree[z+1]
            return tree[0],1
        if self.arm=='continued':
            q = continue_from(self.model.n,self.reader,log)
            if q is not None:
                return q,1
        code = tuple(self.reader[23])
        program = {'continued':VOLUME,'volume':VOLUME,'conflict':CONFLICT,
                   'ablate':code[:3]+(1,1,code[-1]),'learned':code}[self.arm]
        return self.model.choose(program,state,left,self.model.cap-len(log)),left.bit_count()

    def play(self,ask):
        m = self.model
        state,left,log = m.root,m.allq,()
        while True:
            if log not in self.nodes:
                present = state[0]|state[1]
                if len(log)==m.cap or unique(present) or not present&m.targets:
                    _,out,branches,counts = audit(self.reader,m.n,log)
                    self.work += counts
                    check(out==unique(present),'Incorrect policy prediction')
                    # Check the full state memberships against the independent
                    # literal oracle already consulted at this leaf.
                    from model_check import expand
                    worlds = expand(m.n,log,branches)
                    check({(i%2,1+i//2) for i in ids(present)}==worlds,
                          'Incorrect terminal state')
                    self.nodes[log] = None,out,len(self.leaves),0
                    self.leaves.append((log,state,out))
                else:
                    q,scans = self.question(log,state,left)
                    check(left>>q&1,'Repeated or invalid question')
                    self.scans += scans
                    self.nodes[log] = q,None,None,scans
            q,out,index,scans = self.nodes[log]
            self.visits += scans
            if q is None:
                return out,log,index
            z = ask(q)
            state = m.move(state,q,z)
            log += ((q,z),)
            left ^= 1<<q

    def account(self,tag,claim,log,index,receipt):
        self.log.update(pack([tag,claim,index,log,receipt]))
        self.traces += 1

    def report(self):
        return dict(scans=self.scans,uncached=self.visits,nodes=len(self.nodes),
                    audit_work=self.work,digest=self.log.hexdigest(),traces=self.traces,
                    leaves=len(self.leaves),families=ident(self.leaves))


def exhaustive(reader,model,arm):
    n,cap = model.n,model.cap
    trial = Trial(reader,model,arm)
    failures = []
    stats = [0]*8
    for s in range(1,1<<n):
        for d in (0,1):
            for fault in range(-1,cap):
                seed = 343111+99000*n+100*s+33*d+fault
                qs = []
                def oracle(i,_):
                    return bit(s,qs[i],d)^int(i==fault)
                issue,bill = meter(cap,seed,cap,oracle)
                def ask(q):
                    qs.append(q)
                    return issue(len(qs)-1,0)
                claim,log,index = trial.play(ask)
                receipt = bill()
                check(receipt['issued']==len(log)<=cap and claim in (None,s),
                      'Unsound claim or overspend')
                trial.account((s,d,fault),claim,log,index,receipt)
                small = s.bit_count()<=2
                if small and claim!=s:
                    failures.append((s,d,fault,index))
                for j,x in enumerate((1,small,claim==s,small and claim==s,len(log),
                                      fault<0 and len(log),0<=fault<len(log),claim is None)):
                    stats[j] += x
    failed = sorted({(s,d) for s,d,_,_ in failures})
    count = model.targets.bit_count()-len(failed)
    if arm=='exact':
        check(n==5 and not failed,'Broken exact comparison')
    if arm not in ('exact','continued'):
        c = tuple(reader[23])
        code = dict(fixed='fixed',volume=VOLUME,conflict=CONFLICT,learned=c,
                    ablate=c[:3]+(1,1,c[-1]))[arm]
        sim = model.sweep(code,seed=991651+n)
        check(sim['rank']==(len(failed),len(failures),stats[4]) and sim['scans']==trial.scans,
              'Forecast disagrees with paid runs')
    print(n,arm,count,model.targets.bit_count(),len(failures),stats[4],trial.scans,flush=True)
    return dict(n=n,arm=arm,counts=stats,guaranteed=count,targets=model.targets.bit_count(),
                lost=failed,misses=len(failures),first=failures[:3],audit=trial.report(),
                history=trial.leaves if arm=='learned' else [])
