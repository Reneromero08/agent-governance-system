"""Prospective tests for the same decision at two different moments in search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
"""
from collections import Counter
from itertools import product
from random import Random
from sys import argv

from archive import emit,check,ident,source
from decision_cold import reopen_decision,TENTH
from relay_meter import Relay
from relay_search import explore
from acceptance import dictionary
from transfer_banks import signed

METHODS = ('literal','flip','late','early','simple')
KINDS = ('open','offset','closed','renamed','split','overlap')


def simple(want,rows):
    mapping = {}
    for d,row in zip(want,rows,strict=True):
        for v in row:
            if mapping.setdefault(v,d)!=d:
                return None
    return mapping


def encoding(kind,seed):
    p,q,r,s = Random(seed+54872).sample(range(10,500),4)
    return {'renamed':((p,),(q,)), 'split':((p,q),(r,s)),
            'overlap':((p,q),(q,r))}.get(kind,((0,),(1,)))


def pull(rows,mapping):
    return tuple(tuple(sorted({mapping[y] for y in row})) for row in rows)


def trial(k,seed,kind,method,program,rule):
    box = Relay(k,seed,kind if kind in ('offset','closed') else 'open')
    encoder = encoding(kind,seed)
    desired = [(program[0]>>j)&1 for j in range(4)]
    null = [j%2 for j in range(4)]
    accepted = {}
    counters = Counter()

    def signal(word):
        clean,rows = box.probe(word)
        encoded = tuple(tuple(sorted({u for x in row for u in encoder[x]})) for row in rows)
        return clean,encoded

    # A common empty calibration is charged even to methods ignoring it.
    _,basis = signal(())
    early = method in ('early','simple')
    reference = None
    if early:
        reference = simple(null,basis) if method=='simple' else dictionary(rule,null,basis)
        counters['decisions'] += 1

    def adapter(word):
        clean,rows = signal(word)
        if early:
            return clean,pull(rows,reference)
        if clean and method=='late':
            mapping = dictionary(rule,desired,rows)
            counters['decisions'] += 1
            if mapping is not None:
                accepted[word] = mapping
                return clean,pull(rows,mapping)
        if clean and method=='flip' and all(row==(1-d,) for row,d in zip(rows,desired,strict=True)):
            accepted[word] = {0:1,1:0}
            return clean,pull(rows,accepted[word])
        return clean,rows

    if early and reference is None:
        word,log = None,dict(calls=0,forward=0,trace='reference failed')
    else:
        word,log = explore(box.names,adapter,program)
    if word is not None:
        mapping = reference if early else accepted.get(word,{0:0,1:1})
        # Never query a source or a fixture identifier during decoding.
        for x,y,r in product(range(2),range(2),range(1<<k)):
            bit = box.live(x,y,r,word)
            for symbol in encoder[bit]:
                check(mapping[symbol]==desired[2*x+y],'Wrong live decoder')
                counters['verified'] += 1
        check(kind not in ('overlap','closed'),'Bad sensor promoted')
    audit = box.audit()
    check(log['calls']<=len(box.names)**2 and
          audit['work']['cal_reads']==(log['calls']+1)*(4<<k) and
          audit['work']['cal_pulses']==log['forward']*(8<<k),'Resource accounting')
    return dict(word=word,search=log,work=dict(counters),audit=audit)


def meters(code):
    program,rule = code[-2:]
    records,counts = [],{}
    for kind in KINDS:
        counts[kind] = Counter()
        for k in range(1,7):
            for i in range(2):
                seed = 640005+127*k+i
                runs = {m:trial(k,seed,kind,m,program,rule) for m in METHODS}
                for m,v in runs.items():
                    counts[kind][m] += int(v['word'] is not None)
                check(runs['early']==runs['simple'],'Difference from direct dictionary')
                records.append(dict(seed=seed,k=k,kind=kind,runs=runs))
        print(kind,dict(counts[kind]),flush=True)
    history = [trial(k,376808+31*k+i,'offset','early',program,rule)
               for k in range(1,7) for i in range(4)]
    print('historical',sum(w['word'] is not None for w in history),flush=True)
    return dict(records=records,counts={k:dict(v) for k,v in counts.items()},historical=history)


def frames(rule,n):
    lib = signed()
    group = lib.group(n)
    inverse = [lib.inverse(f) for f in group]
    probes = Random(560351+n).sample(group,5)
    keys = list(zip(*(lib.replies(p,group,inverse) for p in probes),strict=True))
    # The calibration book is public. This is a sufficiency test over all
    # possibilities, with no claim to have predicted an unseen frame label.
    tests = dict(axis=[abs(f[0]) for f in group],
                 relative=[int(f[0]*f[1]>0) for f in group],
                 absolute=[int(f[0]>0) for f in group],
                 full=list(range(len(group))))
    signs = [int(f[0]<0) for f in group]
    signatures = dict(base=[(key,) for key in keys],
                      redundant=[((key,0),(key,1)) for key in keys],
                      signed=[((key,v),) for key,v in zip(keys,signs,strict=True)])
    results = []
    for name,rows in signatures.items():
        for task,want in tests.items():
            decoded = dictionary(rule,want,rows)
            reference = simple(want,rows)
            check(decoded==reference,'Signed reference conflict')
            if decoded is not None:
                check(all(decoded[s]==w for w,row in zip(want,rows,strict=True) for s in row),
                      'Wrong task decoder')
            results.append([name,task,decoded is not None])
    print('frames',n,len(set(keys)),results,flush=True)
    return dict(n=n,probes=probes,results=results,keys=ident(keys),classes=len(set(keys)))


def main(mode):
    _,code = reopen_decision()
    sensors = meters(code)
    tests = [frames(code[-1],n) for n in (3,4)]
    emit('decoder_test.holo',mode,dict(reader=TENTH,sensors=sensors,frames=tests,
         sources=source('decision_cases.py','decision_cold.py','run_decoder.py','DECODER_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
