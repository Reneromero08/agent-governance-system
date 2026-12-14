"""Independent small-game controls and a direct online interface.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from random import Random
from itertools import product
from evidence import check,ident
from build_query import Bank,Search,extend,live,loads,update
from fit_generation import walk
from horizon_audit import volume
from capacity_cold import literal
from law_devices import bit

ARMS = ['learned','ablate','finished','random','draws']


def menu(arm,width):
    if arm in ARMS[:3]:
        return None
    def offer(m,used,k):
        if arm=='literal':
            return [q for q in range(1,m.full) if q not in used]
        count = min(2*width*(m.n if arm=='draws' else 1),m.full-1-len(used))
        rng = Random(923051+m.n*17+sum(used)*193+k*551)
        sample = set()
        while len(sample)<count:
            q = rng.randrange(1,m.full)
            if q not in used:
                sample.add(q)
        return sorted(sample)
    return offer


def acquire(m,program,used,k,read,arm='learned'):
    # Only the public information enters the generator.
    search = Search(m,program,arm if arm in ARMS[:3] else 'control')
    offer = menu(arm,program[4])
    state = m.start
    while k and not m.answer(state):
        control = None if offer is None else offer(m,used,k)
        q = search.ask(state,used,k,control=control)
        z = read(q)
        col = m.column(q)
        state = update(state,col if z else ~col)
        check(live(state),'Empty family')
        used = used|{q}
        k -= 1
    if arm in ARMS[:3]:
        partial,full,_,_,steps,_,_ = search.work
        check(full<=2*program[4]*steps and full+partial<=2*program[4]*m.n*steps,
              'Exceeded construction cap')
    return m.answer(state),search.work,m.rows(state)


def forecast(m,program,used,k,arm):
    offer = menu(arm,program[4])
    driver = Search(m,program,arm if offer is None else 'control')
    return walk(driver,m.start,used,k,offer),driver.work


def remaining(owner,seen,tail):
    for q,z in tail:
        seen = [(s,d,v) for s,d,t in seen if (v:=t-int(bit(owner,d,s,q)!=z))>=0]
    return seen


def assess(owner,seen,n,tree,used,k):
    labels = {s for s,d,t in seen}
    target = any(s.bit_count()<=2 for s in labels)
    mass = sum(volume(k,t) for s,d,t in seen)
    if isinstance(tree,int):
        check(tree==(next(iter(labels)) if len(labels)==1 else 0)
              and (not mass or tree or not k),'Wrong claim')
        return int(not target or bool(tree)),mass if tree and target else 0,mass if tree else 0,0
    q,a,b = tree
    check(k and len(labels)>1 and 0<q<(1<<n)-1 and q not in used,'Bad tree')
    children = [remaining(owner,seen,[(q,z)]) for z in range(2)]
    check(sum(volume(k-1,t) for child in children for s,d,t in child)==mass,'Lost path')
    l,r = [assess(owner,child,n,branch,used|{q},k-1)
           for child,branch in zip(children,(a,b),strict=True)]
    return min(l[0],r[0]),l[1]+r[1],l[2]+r[2],l[3]+r[3]-mass


def follow(tree,tail,answer):
    for q,z in tail:
        check(tree[0]==q,'Simulated question differs')
        tree = tree[1+z]
    check(tree==answer,'Wrong forecast')


def tight(reader,owner):
    # Include both viable and overloaded children at the parent limit.
    rng = Random(161982)
    worlds = list(product(range(1,32),range(4)))
    records = []
    for h in (1,2,3,4):
        count = 0
        while count<20:
            rows = [(s,d,rng.randrange(3)) for s,d in rng.sample(worlds,rng.randrange(3,15))]
            if not any(s.bit_count()<=2 for s,d,r in rows):
                continue
            v = literal(rows,h+1)
            if not 1<<h < v <= 1<<(h+1):
                continue
            m = Bank(reader,5,rows)
            costs = [[literal(remaining(owner,rows,[(q,z)]),h) for z in range(2)]
                     for q in range(32)]
            won = [max(costs[q])<=1<<h for q in range(32)]
            stats = [0]*5
            for labels in product(range(3),repeat=5):
                bits = (0,0,0,0)
                free = 0
                for j,b in enumerate(labels):
                    if b<2:
                        bits = extend(bits,m.incidence[j],b)
                    else:
                        free |= m.incidence[j]
                cut,p = loads(m,m.start,h+1,reader[27][:4],m.votes(bits,free))
                options = [q for q in range(1,31) if all(b==2 or q>>j&1==b
                           for j,b in enumerate(labels))]
                if not options:
                    continue
                can = any(won[q] for q in options)
                check(all(p[z]<=costs[q][z] for q in options for z in range(2))
                      and not (cut and can),'Unsafe veto')
                stats[0] += 1
                stats[1] += int(can)
                stats[2] += int(cut)
                stats[3] += int(cut and 2 in labels)
                stats[4] += int(not can and not cut)
            records.append([h,rows,stats])
            count += 1
    total = list(map(sum,zip(*(x[2] for x in records),strict=True)))
    check(min(total[:4])>0,'One-sided test')
    return dict(records=records,total=total)


def totals(rows,arms=ARMS):
    return {a:list(map(sum,zip(*(x['scores'][a] for x in rows),strict=True))) for a in arms}
