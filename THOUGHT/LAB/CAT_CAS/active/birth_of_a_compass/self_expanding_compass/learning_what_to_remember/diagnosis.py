"""Post-score audit. Check message lower bounds without changing the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from collections import Counter
from itertools import combinations,product
from random import Random
from sys import argv
from evidence import check,ident,seal,take,source
from judge import book
from transfer_banks import signed

SCORES = 'f0099f41379ad81d72b9c9c0d9e97dde5e27c3c47af22cb645b405511aed995c'


def minimum(rows):
    # Find chains under inclusion and equally many pairwise incompatible
    # demands. Certify both explicitly rather than trusting the matcher.
    masks = sorted(set(rows))
    ids = set(range(len(masks)))
    follows = [[b for b,y in enumerate(masks) if x!=y and x&y==x] for x in masks]
    match = {}
    def route(i,seen):
        for j in follows[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in match or route(match[j],seen):
                match[j] = i
                return True
        return False
    for i in sorted(ids):
        route(i,set())
    forward = {b:a for a,b in match.items()}
    chains = []
    for i in sorted(ids-set(match)):
        seq = [i]
        while seq[-1] in forward:
            seq.append(forward[seq[-1]])
        chains.append(seq)
    free = ids-set(forward)
    while True:
        dest = {j for i in free for j in follows[i] if j!=forward.get(i)}
        incoming = free|{match[j] for j in dest}
        if incoming==free:
            break
        free = incoming
    apart = sorted(free-dest)
    check(len(chains)==len(apart) and sorted(sum(chains,[]))==sorted(ids),'No tight cover')
    for chain in chains:
        for i,j in combinations(chain,2):
            check(not masks[i]&~masks[j],'Not nested')
    for i,j in combinations(apart,2):
        check(masks[i]&~masks[j] and masks[j]&~masks[i],'Not in conflict')
    return dict(minimum=len(apart),cover=chains,incompatible=apart,masks=masks)


def signed_check(parent):
    # Score the actual decoder on each menu by direct payoff bitsets, and
    # independently compare every paid and extrapolated result with truth.
    catalogue = take('catalogue.holo',parent)
    pin, = [key for family,key,_ in catalogue['index'] if family=='B4']
    run, = take('memory_B4.holo',pin)['runs']
    plan = run['controllers']['learned']['plan']
    rec = run['surveys']['learned']['data']
    lib = signed()
    probes = lib.group(4)
    Random(run['seed']).shuffle(probes)
    frames = lib.group(4)
    inverses = list(map(lib.inverse,frames))
    yes = [i for i,f in enumerate(frames) if f[0]*f[1]>0]
    no = [i for i,f in enumerate(frames) if f[0]*f[1]<0]
    collision = []
    for probe in probes:
        y = lib.replies(probe,frames,inverses)
        lookup = {}
        for k,i in enumerate(no):
            lookup[y[i]] = lookup.get(y[i],0)|(1<<k)
        collision.append(sum(lookup.get(y[i],0)<<(192*k) for k,i in enumerate(yes)))
    rows = [sum(1<<a for a,v in enumerate(collision) if not v&u) for u in collision]
    check(rows==rec['positive'] and all(x.bit_count()==384 for x in rec['known']),'Unresolved')
    bound = minimum(rows)
    check(len(set(plan['codes']))==len(plan['ranks'])==bound['minimum'],'Not minimal')
    total = 0
    for row,c in zip(rows,plan['codes'],strict=True):
        order = plan['ranks'][c]
        wins = [row>>a&1 for a in order]
        check(wins==sorted(wins,reverse=True),'Lost menu')
        total += sum((383-i)*x for i,x in enumerate(wins))
    check(total==26236268,'Different ceiling')
    first = [(2,-1,3,4),(1,2,4,3)]
    menu = [probes.index(v) for v in ((1,-2,3,4),(4,3,2,1))]
    messages = [plan['codes'][probes.index(f)] for f in first]
    selected = [min(menu,key=plan['ranks'][c].index) for c in messages]
    check(selected==menu,'Reversal failed')
    print('B4',bound['minimum'],total,'reversal',messages,selected,flush=True)
    return dict(bound=bound,success=total,earlier=first,messages=messages,selected=selected,
                answers=ident(rows),controller=ident(plan))


def run(mode):
    data = take('scores.holo',SCORES)
    diagnoses = []
    for rec in data['records']:
        if rec['rate']!=3 or rec['family'] not in ('linear','ring'):
            continue
        answers,_ = book(rec['family'],rec['n'],rec['seed'])
        exact = minimum(answers)
        limit = rec['limit']
        attained = rec['arms']['learned']['perfect']
        feasible = exact['minimum']<=limit
        check(not attained or feasible,'Broken lower bound')
        diagnoses.append(dict(family=rec['family'],seed=rec['seed'],limit=limit,
                               feasible=feasible,solved=attained,proof=exact))
    print(Counter((x['family'],x['feasible'],x['solved']) for x in diagnoses),flush=True)
    effect = signed_check(data['parent'])
    seal('bounds.holo',mode,dict(scores=SCORES,limits=diagnoses,signed=effect,code=source('diagnosis.py')))


if __name__=='__main__':
    run(argv[1])
