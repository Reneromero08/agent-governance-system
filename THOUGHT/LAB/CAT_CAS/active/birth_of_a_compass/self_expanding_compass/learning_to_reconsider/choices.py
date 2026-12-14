"""Exact final-action communication cost with constructive upper and lower bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B choices.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, measure the memory needed for the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 plans with a final probe menu
"""
from collections import Counter,defaultdict
from itertools import combinations
from sys import argv
from archive import check,HERE,source,load,digest,emit,open_record
from survivors import (G,UNIVERSE,columns,multiply,indices,
                       extract_locked_skeleton,verify_repair_preserves_lock,proof,PREVIOUS)

LAW = 'd8fedb3051a1071a36091b26d0358f81497ea283597f8e9e80f559ae54c77087'
SURVIVORS = 'aa90283c026b1d923acd72397fa0469d5cd5c81bc5befb8160dc99d4e9556422'


def cover(values):
    # Unique masks ordered by strict inclusion. Find a matching, but do not
    # trust its optimality without a separate pairwise conflict certificate.
    masks = sorted(set(values))
    n = len(masks)
    adj = [[j for j,y in enumerate(masks) if x!=y and not x&~y] for x in masks]
    incoming = {}

    def augment(u,visited):
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                if v not in incoming or augment(incoming[v],visited):
                    incoming[v] = u
                    return True
        return False

    for i in range(n):
        augment(i,set())
    succ = {i:j for j,i in incoming.items()}
    chains = []
    for i in sorted(set(range(n))-set(incoming)):
        seq = [i]
        while seq[-1] in succ:
            seq.append(succ[seq[-1]])
        chains.append(seq)
    check(sorted(i for seq in chains for i in seq)==list(range(n)),'Incomplete partition')

    left = set(range(n))-set(succ)
    while True:
        right = set(j for i in left for j in adj[i] if succ.get(i)!=j)
        expanded = left|{incoming[j] for j in right}
        if expanded==left:
            break
        left = expanded
    incompatible = sorted(left-right)
    check(len(chains)==len(incompatible),'No tight lower certificate')
    conflicts = []
    for i,j in combinations(incompatible,2):
        a,b = masks[i],masks[j]
        check(a&~b and b&~a,'Compatible histories')
        conflicts.append((i,j,next(indices(a&~b)),next(indices(b&~a))))
    codes = {}
    rankings = []
    for c,chain in enumerate(chains):
        order = []
        seen = 0
        for h in chain:
            current = masks[h]
            check(not seen&~current,'Order violation')
            order.extend(indices(current&~seen))
            seen = current
            codes[current] = c
        order.extend(indices(UNIVERSE^seen))
        check(sorted(order)==list(range(len(G))),'Missing probe')
        for h in chain:
            # Every winning candidate precedes every nonwinner. This
            # simultaneously checks every pair and every nonempty menu.
            wins = masks[h]
            check(all((wins>>a&1)==int(i<wins.bit_count()) for i,a in enumerate(order)),
                  'Suboptimal choice')
        rankings.append(order)
    return dict(messages=len(chains),bits=(len(chains)-1).bit_length(),chains=chains,
                codes=[codes[x] for x in values],masks=[hex(m) for m in masks],
                rankings=rankings,conflicts=conflicts,incompatible=incompatible)


def optimum(masks,classes):
    # For every memory class, a pair earns max(w_i,w_j) by choosing
    # the more frequent winner in this class. Sum via order statistics.
    groups = defaultdict(list)
    for mask,c in zip(masks,classes,strict=True):
        groups[c].append(mask)
    wins = 0
    for group in groups.values():
        counts = sorted(sum(x>>j&1 for x in group) for j in range(len(G)))
        wins += sum(k*v for k,v in enumerate(counts))
    return [len(groups),wins]


def solve():
    forecast = load('futures.holo',PREVIOUS)
    packet = load('survivors.holo',SURVIVORS)
    check(packet['old']==PREVIOUS,'Changed evidence')
    old = open_record((HERE.parent/'testing_the_second_question/adaptive.holo').read_bytes(),
                      forecast['archive'],'compass.adaptive_tetrahedron.v1')
    hs = [int(x['stabilizer'],16) for x in old['closed']]
    matrices = [columns(f) for f in G]
    centers = [sum(1<<i for i,y in enumerate(matrices) if multiply(x,y)==multiply(y,x))
               for x in matrices]
    states = [hs.index(c) for c in centers]
    outcomes = [z['profile'][-1]==384 for z in old['closed']]
    all_wins = []
    for family in packet['answer']['maximal']:
        unresolved = 0
        for catch in family:
            unresolved |= int(catch,16)
        all_wins.append(UNIVERSE^unresolved)
    # Check every payoff independently of the family representation.
    by_h = dict(zip(hs,outcomes,strict=True))
    check(all(mask==sum(1<<j for j,c in enumerate(centers) if by_h[h&c])
              for h,mask in zip(hs,all_wins,strict=True)),'Forecast disagreement')
    wins = [all_wins[i] for i in states]
    large,small = cover(all_wins),cover(wins)
    for tag,ans in [('all',large),('one',small)]:
        print(tag,len(ans['masks']),ans['messages'],ans['bits'],len(ans['conflicts']),flush=True)
    labels = forecast['evidence']['machines']
    # Current output, before the first refinement. Recover posterior
    # vote fractions from the raw cells instead of using future states.
    votes = sum(1<<i for i,f in enumerate(G) if f[0]*f[1]>0)
    def posterior(i):
        result = [None]*384
        for c in old['closed'][i]['cells']:
            m = int(c,16)
            size = m.bit_count()
            yes = (m&votes).bit_count()
            check((384*yes)%size==0,'Fractional vote')
            for k in indices(m):
                result[k] = 384*yes//size
        return tuple(result)
    beliefs = [posterior(i) for i in states]
    profiles = [tuple(old['closed'][j]['profile']) for j in states]
    scores = dict(none=optimum(wins,[0]*384),
                  certain=optimum(wins,[outcomes[i] for i in states]),
                  profile=optimum(wins,profiles),posterior=optimum(wins,beliefs),
                  derived=optimum(wins,small['codes']),
                  forecast=optimum(wins,[labels['resolved']['code'][i] for i in states]),
                  full=optimum(wins,range(384)))
    total = 384*384*383//2
    oracle = sum(384*383//2-(384-m.bit_count())*(383-m.bit_count())//2 for m in wins)
    check(oracle==scores['full'][1]==scores['derived'][1]==scores['forecast'][1],'Score mismatch')
    random_twice = 383*sum(m.bit_count() for m in wins)
    print('scores',scores,'of',total,'twice random',random_twice,flush=True)
    witness = None
    for i,j in combinations(range(384),2):
        if beliefs[i]!=beliefs[j] or profiles[i]!=profiles[j]:
            continue
        l,r = wins[i]&~wins[j],wins[j]&~wins[i]
        if l and r:
            score = l.bit_count()*r.bit_count()
            if witness is None or score>witness['menus']:
                witness = dict(first=[G[i],G[j]],next=[G[next(indices(l))],G[next(indices(r))]],
                               menus=score,profile=profiles[i])
    print('conflict',witness,flush=True)
    return dict(universe=large,first=small,scores=scores,total=total,random_twice=random_twice,
                example=witness)


def main(mode):
    data = solve()
    path = HERE/'Choice.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==2 and
          verify_repair_preserves_lock(skeleton,src)[0] and not verify_repair_preserves_lock(
          skeleton,src.replace('code s \u2260 code t','code s = code t'))[0],'Invalid claim')
    report = proof(path,['Choice.conflict','Choice.choose'])
    check(report['sha256']==LAW and report['status']=='lean_kernel_verified','Proof failed')
    emit('choice.holo',mode,dict(survivors=SURVIVORS,answer=data,law=report,lock=lock,
                                source=source('choices.py','CHOICE_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
