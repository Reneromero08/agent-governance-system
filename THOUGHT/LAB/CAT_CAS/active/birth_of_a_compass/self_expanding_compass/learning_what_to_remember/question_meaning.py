"""Test the cut interpretation against every stored development choice without the policy scorer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import check,take,seal,source,ident
from inquiry_cold import latest,STUDY,WEIGHTS


def verify(leaves):
    choices = {}
    for trace,_,_ in leaves:
        prefix = ()
        for q,z in trace:
            check(choices.setdefault(prefix,q)==q,'Inconsistent plan')
            prefix += ((q,z),)
    # Direct set inclusion and disjointness on the six-name domain.
    names = {i:frozenset(k for k in range(6) if i&(1<<k)) for i in range(1,64)}
    def predicts(s,d,q):
        return int(bool(s&names[q]) if d else s<=names[q])
    attempts = ties = 0
    for history,actual in choices.items():
        possible = []
        for s in names.values():
            for d in (0,1):
                bad = sum(predicts(s,d,q)!=z for q,z in history)
                if bad<=1:
                    possible.append((s,d,6 if bad==0 else 1))
        seen = {q for q,_ in history}
        proposals = []
        for q in range(1,63):
            if q in seen:
                continue
            attempts += 1
            target = [0,0]
            big = [0,0]
            for s,d,weight in possible:
                bucket = target if len(s)<=2 else big
                bucket[predicts(s,d,q)] += weight
            a,b = target
            c,e = big
            gain = 8*a*b+26*(a*e+b*c)
            proposals.append((-gain,len(names[q]),q))
        best = min(proposals)
        check(actual==best[2],'Learned rule differs from cut')
        ties += sum(p[0]==best[0] for p in proposals)>1
    return [len(choices),attempts,ties]


def main(mode):
    _,reader = latest()
    study = take('discover23.holo',STUDY)['event']['study']
    check(study['selected']==reader[23],'Different program')
    rows = verify(study['prediction']['leaves'])
    check(rows[:2]==[study['prediction'][k] for k in ('nodes','scans')],'Missing prefix')
    print('independent cut',rows,flush=True)
    seal('meaning23.holo',mode,dict(reader=WEIGHTS,training=STUDY,counts=rows,
         code=ident(reader[-1]),inputs=source('question_meaning.py','FutureQuestions.lean')))


if __name__=='__main__':
    main(argv[1])
