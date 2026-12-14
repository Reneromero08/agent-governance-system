"""Audit old and expanded languages under the same questions and disturbance schedule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from itertools import product
from random import Random
from sys import argv
from evidence import check,ident,seal,source
from law_cold import current,NET
from law_devices import load,PIN,bit,device
from mixed_laws import model,act,Family
from capacity_cold import literal

ARMS = ('grown','previous','fixed','no_capacity','supplied')


def keep(owner,seen,log):
    for q,z in log:
        seen = [(a,b,r) for a,b,t in seen if (r:=t-int(bit(owner,b,a,q)!=z))>=0]
    return seen


def match(m,state,possible):
    rows = sorted((s,d,3-j) for s,d,_,j in m.worlds(state))
    check(rows==possible,'Lost unresolved world')


def cases(owner,n):
    for i,(d,f,j) in enumerate(product(range(4),range(3),range(8))):
        seed = 74460300+n*1000+i
        rng = Random(seed)
        size = (1,2,2,3,3,4,n-1,n)[j]
        s = sum(1<<x for x in rng.sample(range(n),size))
        qs = owner.build_fixed_queries(n,3*n,seed)
        flips = sorted(rng.sample(range(len(qs)+(4 if f==2 else 0)),f))
        yield seed,d,s,qs,flips


def trials(owner,reader,n):
    grown,old = model(reader,n),model(reader[:-1],n)
    supplied = Family(n,[lambda s,q,d=d:bit(owner,d,s,q) for d in range(4)])
    check(grown.width==4 and old.width==2 and grown.cols==supplied.cols,'Prediction drift')
    worlds = [(s,d,2) for s in range(1,1<<n) for d in range(4)]
    rows = []
    for seed,d,s,qs,flips in cases(owner,n):
        arms,stats = [],[]
        prefix = None
        for j,m in enumerate((grown,old,grown,grown,supplied)):
            read,finish = device(owner,n,s,d,flips,seed,len(qs)+4)
            paid = [(q,read(q)) for q in qs]
            if prefix is None:
                prefix = paid
                seen = keep(owner,worlds,prefix)
            check(paid==prefix,'Prefix mismatch')
            tail = []
            def ask(q):
                tail.append((q,read(q)))
                return tail[-1][1]
            mode = ('learned','learned','fixed','no_capacity','learned')[j]
            claim,base,state,price,code,work = act(reader,m,prefix,4,ask,mode)
            bill = finish()
            check(bill['issued']==len(prefix)+len(tail) and len(tail)<=4 and
                  bill['pre']==bill['post'] and all(
                      z==bit(owner,d,s,q)^int(i in flips)
                      for i,(q,z) in enumerate(prefix+tail)),'Bad measurement')
            allowed = [v for v in seen if v[1]<m.width]
            final = keep(owner,allowed,tail)
            match(m,base,allowed)
            match(m,state,final)
            labels = {a for a,b,t in final}
            only = next(iter(labels)) if len(labels)==1 else 0
            check(claim==only and price==literal(allowed,4),'Wrong certificate')
            if m.width==4:
                check(s in labels and claim in (0,s),'Expanded model made a false claim')
            arms.append(dict(claim=claim,history=tail,guard=state,invoice=ident(bill),
                             price=price,code=code,work=work))
            stats.append([int(claim==s),int(claim not in (0,s)),int(not claim),len(tail),
                          int(not final),int(price>16),work[-1]])
        check(arms[0]==arms[-1],'Paid oracle trajectory disagreement')
        rows.append(dict(n=n,seed=seed,d=d,size=s.bit_count(),faults=flips,prefix=prefix,
                         seen=seen,results=stats,arms=arms))
    return rows


def totals(rows):
    return [list(map(sum,zip(*(p['results'][i] for p in rows),strict=True)))
            for i in range(len(ARMS))]


def compare(rows,index):
    rng = Random(132497)
    def diff(p):
        return p['results'][0][0]-p['results'][index][0]
    groups = [[diff(p) for p in rows if p['n']==n] for n in range(7,11)]
    values = sorted(sum(sum(rng.choices(g,k=len(g))) for g in groups) for _ in range(2000))
    return [sum(map(diff,rows)),values[49],values[1949]]


def main(mode):
    _,reader = current()
    owner = load()
    rows,sizes = [],[]
    for n in range(7,11):
        batch = trials(owner,reader,n)
        rows.extend(batch)
        sizes.append(totals(batch))
        print(n,[r[:4] for r in sizes[-1]],flush=True)
    foreign = [p for p in rows if p['d']>=2]
    check(len({p['seed'] for p in rows})==384 and len(foreign)==192,'Missing test')
    stats = dict(total=totals(rows),sizes=sizes,foreign=totals(foreign),
                 domains=[totals([p for p in rows if p['d']==d]) for d in range(4)],
                 noise=[totals([p for p in rows if len(p['faults'])==i]) for i in range(3)],
                 differences={a:compare(rows,i) for i,a in enumerate(ARMS) if i},
                 held=5*totals(foreign)[0][0]>=4*len(foreign))
    print('complete',stats['held'],stats['total'],stats['foreign'],stats['differences'],flush=True)
    seal('score26.holo',mode,dict(reader=NET,owner=PIN,order=ARMS,records=rows,summary=stats,
         inputs=source('LAW_GROWTH_PLAN.md','law_trial.py','law_cold.py','law_language.py',
                       'law_devices.py','mixed_laws.py','horizon_logic.py','continue_reading.py',
                       'capacity_grammar.py','capacity_cold.py','sensor_program.py','meter.py')))


if __name__=='__main__':
    main(argv[1])
