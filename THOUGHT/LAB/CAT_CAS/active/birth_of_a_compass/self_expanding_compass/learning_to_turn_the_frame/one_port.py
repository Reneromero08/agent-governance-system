"""One-port test after the two-port census. Check the mathematical prediction on every frame.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from collections import Counter
from sys import argv
from carry import check,hashes,seal
from infer_views import direct,refine,groups
from signed_views import ind,compose,signatures
from recover_view import recover_reader,THIRD


def census(n,code):
    g = ind.group(n)
    ix = {x:i for i,x in enumerate(g)}
    rev = [ind.inverse(x) for x in g]
    actions = []
    for i in range(n-1):
        p = list(range(1,n+1))
        p[i],p[i+1] = p[i+1],p[i]
        actions.append(tuple(p))
    actions.append(tuple([-1]+list(range(2,n+1))))
    moves = [[ix[compose(h,m)] for m in g] for h in actions]
    pairs = signatures(tuple(j if m[0]>0 else -j for j in m) for m in g)
    count = Counter()
    details = []
    for a in g:
        output = [x[0] for x in ind.replies(a,g,rev)]
        layer = direct(code,output,moves)
        check(layer==refine(code,output,moves),'Direct and compiled disagree')
        cells = groups(layer[-1])
        diagonal = all(abs(k)==i+1 for i,k in enumerate(a))
        if diagonal:
            # Any permutation of the diagonal can be tested. A mixed
            # diagonal reveals the preimage of column 1. A constant
            # diagonal reveals no part of the hidden frame.
            constant = len({k>0 for k in a})==1
            expected = signatures(0 if constant else next(i for i,k in enumerate(m)
                                  if abs(k)==1) for m in g)
        else:
            expected = pairs
        check(cells==expected,'Unexpected final class')
        determined = sum(len(b) for b in cells if len({g[j][0]*g[j][1]>0 for j in b})==1)
        check(determined==(0 if diagonal else len(g)),'Wrong relative signs')
        count['diagonal' if diagonal else 'moving'] += 1
        count['forced'] += determined
        details.append(dict(probe=a,final=layer[-1],sizes=[max(s)+1 for s in layer]))
    record = dict(n=n,frames=len(g),count=dict(count),probes=details,
                  rounds=sorted(Counter(len(r['sizes'])-1 for r in details).items()))
    print(n,len(g),dict(count),record['rounds'],flush=True)
    return record


def main(mode):
    _,programs = recover_reader()
    results = [census(n,programs[-1]) for n in (3,4)]
    seal('one.holo',mode,dict(reader=THIRD,results=results,
                              sources=hashes('ONE_PORT.md','one_port.py','signed_views.py','infer_views.py')))


if __name__=='__main__':
    main(argv[1])
