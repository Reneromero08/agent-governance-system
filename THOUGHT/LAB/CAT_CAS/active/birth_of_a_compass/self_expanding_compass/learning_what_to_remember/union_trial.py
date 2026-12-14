"""Grade full strategies after deploying the learned one against a metered device.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from sys import argv
from random import Random
from itertools import product
from evidence import check,source,ident,take,seal
from union_cold import latest,MODEL,witness
from combine_queries import Strategy,dispatch,external,WAVE,volume
from fit_preimage import evaluate
from build_query import Bank
from capacity_cold import literal
from generation_controls import remaining,assess,follow
from packed_inverse import generate
from inverse_trial import audit_wide
from law_devices import load,device,bit,PIN
from horizon_devices import device as raw
from generation_trial import panels
from bundle_machine import wiring
from future_questions import Model
from policy_trial import Trial

PRIOR = '359a9b7cd2f31f445b07bd49d2e6a0e96a35b4ef178351e704daf11a41ae3b6f'


def add(rows):
    return [sum(t) for t in zip([0]*4,*rows,strict=True)]


def trial(reader,owner,wave,n,four,wide,opening,old=None):
    # First use is with the live policy. The callbacks carrying truth
    # and unused readings never enter dispatch or its search objects.
    prefix,read,done = opening()
    if four:
        seen = generate(reader,n,prefix)[0]
    else:
        seen = remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(2)],prefix)
    m = Bank(reader,n,seen)
    used = set(dict(prefix))
    selected,bills = dispatch(reader,wave,m,used,4,reader[31])
    preview = add([c for a,p,c in bills])
    check(preview[0]<=8*volume(m,m.start,4) and len(bills)<=2,'Inspection overrun')
    def play(arm,read,done):
        tail = []
        def ask(q):
            z = read(q)
            tail.append((q,z))
            return z
        driver = Strategy(reader,wave,m,arm,4)
        claim,final = driver.act(used,4,ask)
        truth,stamp,cells = done(tail)
        labels = {s for s,d,t in final}
        check(len(tail)==driver.work()[0]<=4 and final==remaining(owner,seen,tail) and
              truth in labels and claim==(truth if len(labels)==1 else 0),'Bad paid claim')
        return [tail,claim,stamp,ident(final),driver.work(),cells]
    paid = play(selected,read,done)
    if four:
        check(audit_wide(owner,n,prefix)==seen,'Independent decoder mismatch')
        if not wide:
            check(remaining(owner,[(s,d,2) for s in range(1,1<<n) for d in range(4)],prefix)
                  ==seen,'Full family mismatch')
    charge = literal(seen,4)
    target = int(bool(m.small))
    check(charge==m.price(m.start,4),'Wrong capacity')
    simple = not target or charge>16 or bool(m.answer(m.start))
    check(simple==(not bills) and (not simple or selected==0),'Wrong shortcut')
    logs,plans = [],[]
    shortcut = wide and simple
    for arm in range(1 if shortcut else 3):
        paid_prefix,read,done = opening()
        check(prefix==paid_prefix,'Unequal starting evidence')
        replay = play(arm,read,done)
        logs.append(replay)
        if shortcut:
            continue
        driver = Strategy(reader,wave,m,arm,4)
        ok,solved,neg,tree = evaluate(driver,m.start,used,4)
        a,b,c,d = assess(owner,seen,n,tree,used,4)
        check((a,c,d)==(ok,solved,neg),'Full simulation disagrees')
        follow(tree,*replay[:2])
        for action,path,cost in bills:
            if action==arm:
                witness(owner,seen,4,tree,a,path)
        plans.append([a*target,b,c,d,ident(tree),driver.work()])
    check(paid==logs[selected],'Paid replay changed')
    wins = ([int(target and bool(m.answer(m.start)))]*3 if shortcut else
            [p[0] for p in plans])
    check(wins[selected]==max(wins),'Lost a possible guarantee')
    if simple:
        check(len(set(wins))==1,'Shortcut hid a difference')
    if old is not None:
        check(list(map(list,seen))==old['seen'] and plans[0][:5]==old['plans']['switch']
              and ident(logs[0][:4])==ident(old['logs']['switch'][:4]),'Lost reader 30')
    return dict(n=n,prefix=prefix,seen=seen,charge=charge,target=target,
                selected=selected,bills=bills,preview=preview,logs=logs,
                plans=plans,wins=wins,paid=paid,shortcut=shortcut)


def raw_cases(owner,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 101420000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+9),2)))[t]
        yield bank,seed,d,t,flips


def two(reader,owner,wave,factory,archived):
    wire = wiring(reader[:14])
    before = ({p['seed']:p for p in take('past30.holo',PRIOR)['records']} if archived else {})
    for n in range(8,13):
        if not archived:
            parent = Trial(reader,Model(reader,n,n+5),'learned')
        for bank,seed,d,t,flips in (panels if archived else raw_cases)(factory,n):
            old = before.get(seed)
            check(archived==(old is not None),'Unknown past seed')
            def opening():
                read,bill = raw(reader,wire,bank,seed,d,flips)
                if archived:
                    prefix = old['prefix']
                    check(all(read(q)==z for q,z in prefix),'Different archive')
                else:
                    _,prefix,_ = parent.play(read)
                def done(tail):
                    s,log,stamp,cells = bill()
                    check(list(log)==[tuple(x) for x in prefix]+tail,'Changed raw path')
                    return s,stamp,cells
                return prefix,read,done
            row = trial(reader,owner,wave,n,False,False,opening,old)
            yield dict(row,seed=seed,pattern=t,flips=flips)
        print('archive' if archived else 'raw',n,flush=True)


def four_laws(reader,owner,wave,wide):
    for n in ((16,32,64,128) if wide else (8,9,10,11)):
        sizes = (1,2,3,n-1) if wide else (1,2,2,3,3,4,n-1,n)
        for i,(d,f,size) in enumerate(product(range(4),range(3),sizes)):
            seed = 101650000+n*1000+i
            rng = Random(seed)
            s = sum(1<<x for x in rng.sample(range(n),size))
            qs = owner.build_fixed_queries(n,(2 if wide else 3)*n,seed)
            flips = sorted(rng.sample(range(len(qs)+(4 if f==2 else 0)),f))
            def opening():
                read,bill = device(owner,n,s,d,flips,seed,len(qs)+4)
                prefix = [(q,read(q)) for q in qs]
                def done(tail):
                    record = bill()
                    check(record['issued']==len(prefix)+len(tail) and record['pre']==record['post']
                          and all(z==bit(owner,d,s,q)^int(j in flips)
                              for j,(q,z) in enumerate(prefix+tail)),'Bad reading')
                    return s,ident(record),record['issued']
                return prefix,read,done
            row = trial(reader,owner,wave,n,True,wide,opening)
            yield dict(row,seed=seed,d=d,flips=flips,size=size)
        print('wide' if wide else 'mixed',n,flush=True)

def summarize(rows):
    def cost(logs):
        return [sum(bool(p[1]) for p in logs),sum(len(p[0]) for p in logs),
                *add([p[4] for p in logs]),sum(p[5] for p in logs)]
    sets = [(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)]
    return dict(guarantees=[sum(max(p['wins'][a] for a in arms) for p in rows) for arms in sets],
        targets=sum(p['target'] for p in rows),paid=cost([p['paid'] for p in rows]),
        previews=add([p['preview'] for p in rows]),
        full_trees=add([a[5] for p in rows for a in p['plans']]),
        inspected=[sum(len(p['bills'])==i for p in rows) for i in range(3)],
        chosen=[sum(p['selected']==i for p in rows) for i in range(3)],
        controls=[cost([p['logs'][a] for p in rows]) for a in range(min(len(p['logs']) for p in rows))])


def main(mode):
    _,reader = latest()
    factory,wave = external()
    owner = load()
    inputs = source('UNION_TRIAL.md','union_trial.py','union_cold.py','combine_queries.py',
                    'fit_preimage.py','generation_controls.py','build_query.py','capacity_cold.py',
                    'authority_cold.py','change_generator.py','preimage_search.py','pair_language.py',
                    'generation_trial.py','packed_inverse.py','inverse_trial.py','law_devices.py',
                    'horizon_devices.py','bundle_machine.py','policy_trial.py','future_questions.py',
                    'meter.py','run_union.py')
    seeds = set()
    for name,count,stream in [('past31',480,two(reader,owner,wave,factory,True)),
                              ('raw31',480,two(reader,owner,wave,factory,False)),
                              ('score31',384,four_laws(reader,owner,wave,False)),
                              ('wide31',192,four_laws(reader,owner,wave,True))]:
        rows = list(stream)
        ids = {p['seed'] for p in rows}
        check(len(rows)==count==len(ids) and not ids&seeds,'Panel error')
        seeds |= ids
        stats = summarize(rows)
        print(name,stats,flush=True)
        seal(name+'.holo',mode,dict(reader=MODEL,wave=WAVE,owner=PIN,past=PRIOR,
                                    inputs=inputs,total=stats,records=rows))


if __name__=='__main__':
    main(argv[1])
