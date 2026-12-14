"""Explore whether the failures at exact binary capacity admit physical solutions.

FRAME: readout
OFF-FRAME: post-test reference search on retained observations, no weight update
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from collections import Counter
from functools import cache
from itertools import combinations
from sys import argv
from probe_history import emit,source,load,ident,check

TEST = '29abadefc921ba640a9bd0ed999da482dd02a2c5f5b454bf3a883924736e4f66'
SIX = '417e7b9f1e33c2857584f5025b784db0c024d1b037c82596595e37804a8e5c77'


def solve(t,depth,retry):
    n = len(t[0])
    check(n==2**depth,'This audit needs exact capacity')
    cols = [sum(1<<i for i,x in enumerate(c) if x) for c in t]
    count = Counter()

    def questions(mask):
        half = mask.bit_count()//2
        distinct = {}
        for j,c in enumerate(cols):
            x = c&mask
            count['columns'] += 1
            if 0<x.bit_count()<=half:
                distinct.setdefault(x,j)
        pieces = sorted(distinct,key=int.bit_count)
        used = set()
        # At a given node a complementary split has the same feasibility.
        # A fixed prefix plus any final tap is a small source of exact cuts.
        for offset in range(len(pieces)):
            acc = 0
            chosen = ()
            for x in pieces[offset:]+pieces[:offset]:
                count['extensions'] += 1
                proposal = acc|x
                if proposal==acc:
                    continue
                if proposal.bit_count()<half:
                    acc = proposal
                    chosen += (distinct[x],)
                elif proposal.bit_count()==half:
                    key = min(proposal,mask^proposal)
                    if key not in used:
                        used.add(key)
                        yield chosen+(distinct[x],),proposal
        # For small residuals, try every balanced subset. It is attainable
        # iff the union of all columns contained in it equals the subset.
        if half<=8:
            ids = [i for i in range(n) if mask>>i&1]
            for subset in combinations(ids,half):
                offered = sum(1<<i for i in subset)
                key = min(offered,mask^offered)
                if key in used:
                    continue
                word = []
                hit = 0
                count['subsets'] += 1
                for x,j in distinct.items():
                    count['mask_checks'] += 1
                    if x&~offered==0 and x&~hit:
                        word.append(j)
                        hit |= x
                if hit==offered:
                    used.add(key)
                    yield tuple(word),hit
        else:
            count['truncated'] += 1

    @cache
    def visit(mask):
        if mask.bit_count()==1:
            return mask.bit_length()-1
        count['nodes'] += 1
        for word,hit in questions(mask):
            count['tries'] += 1
            left = visit(mask^hit)
            if left is not None:
                right = visit(hit)
                if right is not None:
                    return [word,[(0,left),(1,right)]]
            count['failed_branches'] += 1
            if not retry:
                break
        return None

    tree = visit((1<<n)-1)
    visit.cache_clear()
    if tree is not None:
        # Independent verification by literal OR on physical tap sets.
        histories = set()
        for i,row in enumerate(zip(*t,strict=True)):
            node = tree
            path = ()
            while type(node) is list:
                taps,children = node
                check(len(taps)==len(set(taps))>0 and min(taps)>=0 and max(taps)<len(t),'Taps')
                reply = int(any(row[j] for j in taps))
                node = dict(children)[reply]
                path += (reply,)
            check(node==i and len(path)==depth,'Incorrect leaf')
            histories.add(path)
        check(len(histories)==n,'Missing word')
    return dict(solved=tree is not None,tree=tree,meter=dict(count))


def audit(mode):
    data = load('test6.holo',TEST)
    reference = load('development.holo',SIX)['blocked']['rejected'][0]
    negative = solve(reference['table'],reference['deadline'],True)
    check(not negative['solved'] and negative['meter']['subsets']==12870 and
          not negative['meter'].get('tries'),'Unreachable half')
    out = []
    for group in data['records'].values():
        for x in group:
            if 'groups' not in x:
                continue
            n,d = x['n'],x['d']
            t = [[0]*n for _ in x['columns']]
            for j,c in enumerate(x['columns']):
                for i in c:
                    t[j][i] = 1
            check(ident([t,d])==x['bank'],'Wrong unresolved table')
            before,after = set(sum(x['groups'],[])),set(sum(x['alternative_groups'],[]))
            simple = solve(t,d,False)
            thorough = solve(t,d,True)
            check(not simple['solved'] or simple['tree']==thorough['tree'],'First branch changed')
            item = dict(n=n,index=x['index'],bank=x['bank'],d=d,
                        old=len(before),candidate=len(after),gained=len(before-after),
                        lost=len(after-before),both=len(after&before),
                        first=simple['solved'],first_work=simple['meter'],reference=thorough)
            out.append(item)
            print(n,x['index'],item['first'],thorough['solved'],thorough['meter'].get('tries',0),
                  thorough['meter'].get('truncated',0),flush=True)
    print('banks',len(out),'solved',sum(x['first'] for x in out),
          sum(x['reference']['solved'] for x in out),'rows',sum(x['n'] for x in out),flush=True)
    emit('tight.holo',mode,dict(transfer=TEST,impossible=SIX,negative=negative,cases=out,
                                sources=source('tight_cases.py','probe_history.py')))


if __name__=='__main__':
    audit(argv[1])
