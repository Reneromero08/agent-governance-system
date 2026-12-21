"""Compile conjunctions of positive witnesses under competing wiring hypotheses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cover.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring composite detectors while the reversible input is unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps
"""
from itertools import product

STOCKS = 'ab'


class Cap(Exception):
    pass


def text(t):
    return t if isinstance(t,str) else '+'+''.join(map(text,t))


def plug(t,q):
    if isinstance(t,str):
        return q if t=='?' else t
    return tuple(plug(child,q) for child in t)


def abstract(t,q):
    # All ways to replace one occurrence. Keep the child positions as data.
    if t==q:
        yield '?',()
    elif isinstance(t,tuple):
        for j,x in enumerate(t):
            for p,path in abstract(x,q):
                yield t[:j]+(p,)+t[j+1:],(j,)+path


def partitions(total,k):
    if k==1:
        yield (total,)
    else:
        for n in range(total+1):
            for tail in partitions(total-n,k-1):
                yield (n,)+tail


def terms(d,size,hole=False):
    if not size:
        yield from '?' if hole else STOCKS
        return
    for split in partitions(size-1,d):
        for slot in range(d) if hole else [-1]:
            yield from combine(d,split,slot,())


def combine(d,split,slot,prefix):
    j = len(prefix)
    if j==d:
        yield prefix
        return
    for t in terms(d,split[j],j==slot):
        yield from combine(d,split,slot,prefix+(t,))


def enter(port,device,d,memory,mode='live',trusted=None,deny=lambda probes:False,rule=None):
    before = memory.get(device,tuple(range(d)))
    slots = set(before if trusted is None else (trusted,))
    port.buy('b')
    cache,positive,rows,model = {},[],[],{}
    stats = dict(proposals=0,ops=0,reuse=0,abstracted=0)
    eliminated = []
    status = 'open'

    def ask(c,q):
        key = c,q
        if key not in cache:
            cost = text(q).count('+')
            if cost>128 or len(cache)>=25000 or stats['ops']+2*cost>2000000:
                raise Cap
            stats['ops'] += 2*cost
            cache[key] = port.read(c,text(q))
            if cache[key]:
                positive.append(key)
        else:
            stats['reuse'] += 1
        return cache[key]

    def fits(probes,q):
        return all(ask(c,plug(p,q)) for c,p in probes)

    def proposals():
        # Try inserting an application anywhere a prior test accepts input.
        # A later exhaustive grammar also permits unnamed ground partners.
        known = [r['sample'] for r in rows]
        for r in rows:
            for c,p in r['probes']:
                if mode=='flat' and p!='?':
                    continue
                for args in product(known,repeat=d-1):
                    for j in sorted(slots):
                        yield c,plug(p,args[:j]+('?',)+args[j:])
        if mode!='flat':
            for n in range(1,129):
                for p in terms(d,n,True):
                    for c in STOCKS:
                        yield c,p

    def invent(q):
        chosen,missing,seen = [],set(slots),set()

        paths = []
        def support(path,i):
            if rule is not None:
                return rule.vote(path,i)
            return all(j==i for j in path)

        def consume(c,t):
            for p,path in abstract(t,q):
                stats['abstracted'] += 1
                votes = {i for i in missing if support(path,i)}
                if not votes or (mode=='flat' and len(path)>1):
                    continue
                chosen.append((c,p))
                missing.difference_update(votes)
                paths.append(path)
                if rule is not None:
                    if rule.decide(paths,slots):
                        return True
                    continue
                if not missing or mode=='first':
                    return True
            return False

        for c,t in positive:
            if consume(c,t):
                return chosen
        for c,p in proposals():
            stats['proposals'] += 1
            if stats['proposals']>50000:
                raise Cap
            if (c,p) in seen:
                continue
            seen.add((c,p))
            path = next(abstract(p,'?'))[1]
            if not any(support(path,i) for i in missing):
                continue
            t = plug(p,q)
            if ask(c,t) and consume(c,t):
                return chosen
        return None

    try:
        hits = []
        for args in product(STOCKS,repeat=d):
            for c in STOCKS:
                if ask(c,args):
                    for other,out in hits:
                        diff = [i for i in range(d) if args[i]!=other[i]]
                        if c==out and len(diff)==1 and diff[0] in slots:
                            slots.remove(diff[0])
                            eliminated.append((diff[0],text(other),text(args),c))
                    hits.append((args,c))
                    break
        assert slots
        memory[device] = tuple(sorted(slots))
        rows = [dict(sample=c,probes=[(c,'?')],at=len(cache)) for c in STOCKS]
        skipped = set()
        while True:
            n = len(rows)
            todo = [ix for ix in product(range(n),repeat=d)
                    if ix not in model and ix not in skipped]
            if not todo:
                if not skipped:
                    status = 'certified'
                break
            for ix in todo:
                q = tuple(rows[i]['sample'] for i in ix)
                k = next((j for j,r in enumerate(rows) if fits(r['probes'],q)),None)
                if k is None:
                    tests = invent(q)
                    if not tests or deny(tests):
                        skipped.add(ix)
                        continue
                    k = len(rows)
                    rows.append(dict(sample=q,probes=tests,at=len(cache)))
                model[ix] = k
    except Cap:
        status = 'cap'
    return dict(rows=rows,table=model,status=status,before=before,slots=sorted(slots),
                eliminated=eliminated,reads=len(cache),**stats)
