"""Prospective instruments, matched calibration controls and explicit alias tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from collections import Counter
from functools import cache
from random import Random
from sys import argv

from archive import emit,ident,check,source
from relay_cold import recover,NINTH
from relay_meter import Relay
from relay_search import explore,menu,plan,feature
from relay_verify import verify_word,walk
from transfer_banks import signed


def calibrate(k,seed,kind,rule,strategy='chosen',matched=None):
    b = Relay(k,seed,kind)
    w,search = explore(b.names,b.probe,rule,strategy,seed+821,matched)
    direct = verify_word(b,w,rule[0]) if w else None
    return b,w,dict(word=w,search=search,checked=direct,audit=b.audit())


def wiring(rule):
    records = []
    for k in range(1,7):
        for i in range(4):
            seed = 376808+31*k+i
            for kind in ['open','closed','offset']+(['fork'] if k>1 else []):
                _,w,result = calibrate(k,seed,kind,rule)
                row = dict(k=k,seed=seed,kind=kind,chosen=result)
                if kind=='open':
                    _,_,row['nested'] = calibrate(k,seed,kind,rule,'nested')
                    _,_,row['shuffled'] = calibrate(k,seed,kind,rule,'blind',result['search']['lengths'])
                    a,c = [row[m]['audit']['work'] for m in ('chosen','shuffled')]
                    check(all(a[key]==c[key] for key in ('cal_pulses','cal_reads')),'Unequal calibration')
                if kind=='closed':
                    check(w is None,'Inaccessible input')
                records.append(row)
    for kind in ('open','closed','offset','fork'):
        rows = [row for row in records if row['kind']==kind]
        for key in (('chosen','nested','shuffled') if kind=='open' else ('chosen',)):
            print(kind,key,len(rows),sum(row[key]['word'] is not None for row in rows),
                  sum(row[key]['audit']['work']['cal_pulses'] for row in rows),flush=True)
    return records


def possible(t,steps):
    # Independent search on tuples. Reject by binary capacity only.
    @cache
    def feasible(ids,left):
        if len(ids)==1:
            return True
        if len(ids)>2**left or not left:
            return False
        for c in t:
            a = tuple(j for j in ids if not c[j])
            b = tuple(j for j in ids if c[j])
            if a and b and feasible(a,left-1) and feasible(b,left-1):
                return True
        return False
    answer = feasible(tuple(range(len(t[0]))),steps)
    feasible.cache_clear()
    return answer


def banks(code):
    rule = code[-1]
    b,w,receipt = calibrate(5,392700,'open',rule)
    records,classes = [],Counter()
    for i in range(96):
        rows = Random(392901+i).sample(range(32),16)
        t = [[(x>>j)&1 for x in rows] for j in range(5)]
        # A feasibility baseline with the complete inherited menu.
        old = plan(t,4,code)
        new = plan(t,4,code,rule[0]) if w else old
        # Regenerate both menus independently with arithmetic on raw fixture codes.
        legacy = [[int(x&mask!=0) for x in rows] for mask in range(1,32)]
        extra = [[(x>>a^x>>q)&1 for x in rows] for a in range(5) for q in range(a)]
        check(set(map(tuple,legacy+extra))==set(map(tuple,menu(t,rule[0])[0])),'Different controls')
        feasible = (possible(legacy,4),possible(legacy+extra,4))
        check(feasible==(old['tree'] is not None,new['tree'] is not None),'Oracle mismatch')
        check(not feasible[0] or feasible[1],'Regression')
        # Leave solvable trees unchanged. Meter the extra work only on failures.
        use = feasible[1] and not feasible[0]
        live = walk(t,4,new,b,w,rule[0]) if use else walk(t,4,old,b) if feasible[0] else None
        fifth = None if feasible[0] else walk(t,5,plan(t,5,code),b)
        state = 'recovered' if use else 'kept' if live else 'unresolved'
        classes[state] += 1
        records.append(dict(index=i,rows=rows,old=old['meter'],new=new['meter'],state=state,
                            baseline=fifth,run=live,tree=new['tree'] if use else old['tree']))
    print('five taps',dict(classes),flush=True)
    return dict(instrument=receipt,records=records,classes=dict(classes),audit=b.audit())


def signed_case(n,rule):
    lib = signed()
    group = lib.group(n)
    inv = [lib.inverse(f) for f in group]
    probes = Random(887100+n).sample(group,5)
    keys = list(zip(*(lib.replies(a,group,inv) for a in probes),strict=True))
    old = len(set(keys))
    lookup = {f:i for i,f in enumerate(group)}
    other = [lookup[tuple(-u for u in f)] for f in group]
    check(all(keys[j]==keys[i] for i,j in enumerate(other)),'Unexpected sign')
    b,w,proof = calibrate(n+1,877960+n,'open',rule)
    check(bool(w),'Missing calibration')
    unary = [feature(b.probe((j,)))[1] for j in b.names]
    check(all(op is None or op&3==op>>2 for op in unary),'A single action reveals the source')
    results = {}
    # Both sources are supplied physical parities. The controller cannot
    # access the hidden signs directly, or see which parity is coupled.
    for m in (2,3):
        tokens = []
        for i,(f,key) in enumerate(zip(group,keys,strict=True)):
            x = sum(a<0 for a in f[:m])%2
            y = int(key[0][0]<0)
            tokens.append(b.live(x,y,(57*i+31)%(1<<b.k),w))
        count = len(set(zip(keys,tokens,strict=True)))
        split = sum(tokens[i]!=tokens[j] for i,j in enumerate(other))//2
        if m==2:
            check(count==old and not split,'Even source leaked orientation')
        results[str(m)] = dict(classes=count,split=split,digest=ident(tokens))
    print('B',n,'old',old,'even',results['2']['classes'],'odd',results['3']['classes'],
          'total',len(group),flush=True)
    return dict(n=n,probes=probes,classes=old,frames=len(group),keys=ident(keys),unary=unary,
                parities=results,instrument=proof,audit=b.audit())


def run(mode):
    _,code = recover()
    rule = code[-1]
    records = wiring(rule)
    cases = banks(code)
    frames = [signed_case(n,rule) for n in (3,4,5)]
    emit('relay_test.holo',mode,dict(reader=NINTH,recipe=ident(rule),wires=records,banks=cases,
                                    frames=frames,sources=source('relay_trials.py','relay_cold.py',
                                    'transfer_banks.py','RELAY_PLAN.md','run_relay.py')))


if __name__=='__main__':
    run(argv[1])
