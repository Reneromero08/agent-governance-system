"""Replay every schedule of the repaired and unchanged policies on the same meter.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import check,ident,take,seal,source
from inquiry_cold import latest,WEIGHTS
from future_questions import Model
from policy_trial import Trial,meter
from unlabeled_meter import bit

PLAN = '58311cee6a26089c4ba89f1710ce474e7a12bd4455a98704aed43dbc88f5a5eb'
PRIOR = '66ec68e51f5f8d863612f603a612f8f700961daba1b3aafbb339594b49f580a9'


class Changed(Trial):
    def install(self,changes):
        self.replacements = {tuple(map(tuple,h)):q for h,q in changes}
        self.used = set()
        self.calls = 0

    def question(self,log,state,left):
        if log in self.replacements:
            self.used.add(log)
            return self.replacements[log],1
        return super().question(log,state,left)


def verify(reader,model,arm,forecast):
    c = Changed(reader,model,arm)
    c.install(forecast['changes'])
    n = model.n
    failing = []
    stats = [0]*6
    issued = set()
    for s in range(1,1<<n):
        for d in (0,1):
            for f in range(-1,model.cap):
                qs = []
                def fixture(i,_):
                    return bit(s,qs[i],d)^int(i==f)
                seed = 343111+99000*n+100*s+33*d+f
                send,receipt = meter(model.cap,seed,model.cap,fixture)
                def ask(q):
                    qs.append(q)
                    return send(len(qs)-1,0)
                claim,log,index = c.play(ask)
                bill = receipt()
                check(bill['issued']==len(log)<=model.cap and claim in (None,s),
                      'Unsafe or overspent')
                c.account((s,d,f),claim,log,index,bill)
                issued.add(index)
                target = s.bit_count()<=2
                if target and claim!=s:
                    failing.append((s,d,f,index))
                values = (1,target,claim==s,target and claim==s,len(log),int(f<0)*len(log))
                for j,a in enumerate(values):
                    stats[j] += a
    check(c.used==set(c.replacements) and issued==set(range(len(c.leaves))),'Dead plan')
    lost = sorted({(s,d) for s,d,f,j in failing})
    check(forecast['resolved']==(not lost) and
          forecast['work']['original_nodes']>0,'Prediction failure')
    report = c.report()
    print(n,arm,model.targets.bit_count()-len(lost),stats,report['leaves'],flush=True)
    # A log is an executable description of all remaining possible
    # worlds and used faults. Save all open cases, including large ones.
    unresolved = [[2*q+z for q,z in log] for log,state,v in c.leaves if v is None]
    return dict(n=n,arm=arm,targets=model.targets.bit_count(),lost=lost,stats=stats,
                failing=failing,unresolved=unresolved,audit=report)


def main(mode):
    _,reader = latest()
    plan = take('revisit.holo',PLAN)
    check(plan['origin']==WEIGHTS and plan['code']==ident(reader) and
          source(*plan['inputs'])==plan['inputs'],'Wrong proposal')
    previous = take('score23.holo',PRIOR)['exhaustive']
    results = []
    model = None
    for n,arm,proposed in plan['plans']:
        if model is None or model.n!=n:
            model = Model(reader,n,n+5)
        result = verify(reader,model,arm,proposed)
        if n<=8:
            orig, = [v for v in previous if (v['n'],v['arm'])==(n,arm)]
            check(set(result['lost'])<=set(map(tuple,orig['lost'])),'Regression')
            if not proposed['changes']:
                check(result['audit']==orig['audit'],'Unchanged arm drift')
        elif proposed['changes']:
            # If the unseen size required an edit, run the original as well.
            from policy_trial import exhaustive
            orig = exhaustive(reader,model,arm)
            check(set(result['lost'])<=set(map(tuple,orig['lost'])),'Regression')
            result['before'] = orig
        results.append(result)
    seal('revisited.holo',mode,dict(from_plan=PLAN,prior=PRIOR,results=results,
         inputs=source('verify_revisit.py','policy_trial.py','score_reliability.py',
                       'model_check.py','meter.py','unlabeled_meter.py','closure_rules.py')))


if __name__=='__main__':
    main(argv[1])
