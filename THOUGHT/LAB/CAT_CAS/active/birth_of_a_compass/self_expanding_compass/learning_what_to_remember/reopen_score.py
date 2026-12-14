"""Audit the entire compatible family without imposing a bound on its cardinality.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reopen.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find and repair unsupported termination in an inherited search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded membership measurements on passive synthetic switch panels
"""
from collections import Counter,defaultdict
from hashlib import sha256
from sys import argv
from evidence import source,ident,check,take,seal
from stop_panels import build,schedule,caps

MODEL = 'd9db8f7b2617b9c7f6bece797ef2e0335e98f22c849f825c46c61b06b1c2ef9c'


def bounds(n,trace):
    # A support must avoid all negative tests and hit every positive test.
    # The bounds alone do not encode the remaining positive clauses.
    upper = set(range(n))
    required = [upper.copy()]
    for xs,bit in trace:
        if bit:
            required.append(set(xs))
        else:
            upper.difference_update(xs)
    residual = [r&upper for r in required]
    check(all(residual),'Inconsistent support')
    lower = set().union(*(r for r in residual if len(r)==1))
    return lower,upper


def verify_trace(world,trace,family):
    n = world.n
    table = {}
    for xs,bit in trace:
        key = tuple(xs)
        check(key and tuple(sorted(set(xs)))==key and key[0]>=0 and key[-1]<n and
              key not in table,'Wrong address')
        table[key] = bit
        # An isolated unit contrast already disproves the dependence on
        # a miss. On a hit check the full empirical decoder as well.
        if bit:
            vals = set()
            paired = set()
            for r in world.rows:
                v = tuple(r[i] for i in xs)+r[n:-2]
                vals.add(v)
                paired.add((v,r[-2]))
            check(len(vals)==len(paired),'False positive measurement')
        else:
            z = -2
            baseline = next(r for r in world.rows if not any(r))
            check(any(r[z]!=baseline[z] and r[n:-2]==baseline[n:-2] and
                      all(r[i]==baseline[i] for i in xs) for r in world.rows),
                  'No counterexample')
        check(int(bool(set(xs)&family))==bit,'Overlap law false')


def grade(world,family,record,arm,label,cap):
    n = world.n
    trace = record['trace'][:cap]
    output = record['answer'] if len(trace)==len(record['trace']) else None
    lo,hi = bounds(n,trace)
    check(lo<=family<=hi,'Discarded known truth')
    account = record['accounts'][label]
    receipt = account['tape']
    lines = sha256()
    cfg = []
    cost = 0
    for q,(xs,z) in enumerate(trace):
        lines.update(f'{q},0,{z}|'.encode('ascii'))
        cfg.append(([7,8],[xs+list(range(n,n+world.depth)),[n+world.depth]]))
        cost += len(world.rows)*(len(xs)+world.depth+1)
    check(receipt['log']==lines.hexdigest() and account['channel']==ident(cfg)
          and receipt['pre']==receipt['post'] and len(trace)==receipt['issued']
          ==receipt['disturbed']<=cap and cost==account['cells'],'Unpaid or altered evidence')
    known = output is not None
    exact = known and set(output)==family
    certain = exact and lo==hi
    if arm=='learned':
        check(not known or certain,'New rule stopped prematurely')
    return dict(worlds=1,certified=int(certain),right=int(exact),wrong=int(known and not exact),
                pending=int(not known),unfixed=len(hi-lo),paid=len(trace),cells=cost,
                distinct=int(lo==hi),unsupported=int(known and not certain))


def main(mode,pin):
    sealed = take('resumed.holo',pin)
    check(sealed['reader']==MODEL and source(*sealed['source'])==sealed['source'],'Wrong controller')
    totals = defaultdict(Counter)
    results = []
    for case,task in zip(sealed['cases'],schedule(),strict=True):
        world = build(task)
        n,k,seed = task
        check(world.stamp==case['stamp'] and list(task)==case['task'],'Wrong setup')
        physical, = world.intervene()
        family = {i for i in range(n) if all(x[i]==x[physical] for x in world.rows)}
        check(len(family)==k,'Wrong physical support')
        scores = {}
        for arm,run in case['results'].items():
            verify_trace(world,run['trace'],family)
            for label,cap in caps(n).items():
                row = grade(world,family,run,arm,label,cap)
                scores[arm+'_'+label] = row
                for group in ('all','n'+str(n),'pair' if k<=2 else 'beyond'):
                    totals[group+'_'+label+'_'+arm].update(row)
        results.append(dict(task=task,live=physical,family=sorted(family),scores=scores))
    for key,t in sorted(totals.items()):
        if key.startswith('all_') or key.endswith('_original_learned'):
            print(key,*[t[x] for x in ('certified','right','wrong','pending','paid','cells')])
    seal('resumed_score.holo',mode,dict(choices=pin,cases=results,totals=dict(totals),
                                       source=source('reopen_score.py')))


if __name__=='__main__':
    main(*argv[1:])
