"""Post-score localization of the first unavoidable conflicting pair on missed paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from functools import lru_cache
from evidence import check,source,seal,take,ident
from inquiry_cold import latest,WEIGHTS
from future_questions import Model,ids,unique
from policy_trial import EXACT

SCORE = '66ec68e51f5f8d863612f603a612f8f700961daba1b3aafbb339594b49f580a9'


def first(model,history,pair):
    # A fixed pair needs more future disagreements than their
    # combined remaining fault allowance. This condition is necessary
    # for a uniform guarantee. It does not decide a whole tree.
    a,b = pair
    delta = sum(1<<q for q in ids(model.allq)
                if (model.cols[q]>>a^model.cols[q]>>b)&1)
    state,left = model.root,model.allq
    for j,(q,z) in enumerate(history):
        tail = model.move(state,q,z)
        after = left^(1<<q)
        needed = 1+(tail[0]>>a&1)+(tail[0]>>b&1)
        available = (after&delta).bit_count()
        k = model.cap-j
        if min(k-1,available)<needed:
            return j,k,state,left,needed,available
        state,left = tail,after
    raise ValueError('Missing obstruction')


def loss(model,state,q):
    v = model.cols[q]
    def imbalance(mask):
        return sum(c*(2*(s&mask&v).bit_count()-(s&mask).bit_count())
                   for c,s in zip((6,1),state,strict=True))
    x,y = imbalance(model.targets),imbalance(model.blockers)
    return 2*x*x+13*x*y


def trace(model,code,history):
    @lru_cache(maxsize=None)
    def succeeds(state,left,k):
        live = state[0]|state[1]
        if unique(live) or not live&model.targets:
            return True
        if not k:
            return False
        return both(state,left,k,model.choose(code,state,left,k))
    def both(state,left,k,q):
        return all(succeeds(model.move(state,q,z),left^(1<<q),k-1) for z in (0,1))
    records = []
    for idx,(log,parts,claim) in enumerate(history):
        live = parts[0]|parts[1]
        if claim is not None or not live&model.targets:
            continue
        pairs = [(a,b) for a in ids(live&model.targets) for b in ids(live) if a//2!=b//2]
        j,k,state,left,need,have,pair = min((*first(model,log,p),p) for p in pairs)
        chosen = log[j][0]
        baseline = loss(model,state,chosen)
        options = sorted((loss(model,state,q),q.bit_count(),q) for q in ids(left))
        check(options[0][2]==chosen and not both(state,left,k,chosen),'Failure disagrees')
        better = [(value==baseline,q) for value,_,q in options if both(state,left,k,q)]
        records.append(dict(leaf=idx,at=j,remaining=k,pair=pair,required=need,
                   available=have,chosen=chosen,prefix=log[:j],
                   ties=sum(v==baseline for v,_,_ in options),counterfactuals=len(better),
                   equal=sum(t for t,_ in better),first=better[:1]))
    return records


def main(mode):
    _,reader = latest()
    score = take('score23.holo',SCORE)
    check(score['model']==WEIGHTS and score['exact']==EXACT,'Other study')
    found = {}
    for row in score['exhaustive']:
        if row['arm']!='learned':
            continue
        n = row['n']
        m = Model(reader,n,n+5)
        code = tuple(reader[23])
        controls = {'learned':code,'no_size':code[:-1]+(0,),'size_only':(0,0,0,5,9,5),
                    'no_cross':(2,0,0,5,9,5),'cross_only':(0,13,0,5,9,5),
                    'volume_cross_size':(1,2,0,8,9,5)}
        a = {k:m.sweep(v)['rank'] for k,v in controls.items()}
        check(a['learned']==(len(row['lost']),row['misses'],row['counts'][4]),'Replay drift')
        paths = trace(m,code,row['history'])
        print(n,a,[(z['leaf'],z['at'],z['remaining'],z['required'],z['available'],
                     z['equal'],z['counterfactuals']) for z in paths],flush=True)
        found[str(n)] = dict(controls=a,misses=paths)
    seal('why23.holo',mode,dict(results=found,inputs=source('why_open.py','future_questions.py'),
         study=SCORE,reader=WEIGHTS))


if __name__=='__main__':
    main(argv[1])
