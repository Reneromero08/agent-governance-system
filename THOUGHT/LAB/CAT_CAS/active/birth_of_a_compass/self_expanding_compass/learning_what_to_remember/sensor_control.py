"""Assess an answer by reconstructing every compatible set, including larger supports.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from evidence import check
from sensor_program import cost,act,traced
from sensor_lab import earlier
from meter import meter


def explain(n,log):
    # Each family is represented exactly by an allowed mask and
    # a list of masks that must all be hit. Nonempty is required.
    full = (1<<n)-1
    possible = []
    answers = set()
    for invert in (False,True):
        top = full
        hits = [full]
        for query,value in log.items():
            if invert:
                query,value = full^query,1-value
            if value:
                hits.append(query)
            else:
                top &= ~query
        must = sorted(set(q&top for q in hits))
        if not must[0]:
            continue
        forced = sum(q for q in must if q.bit_count()==1)
        possible.append((int(invert),top,must))
        answers.add(top)
        if forced!=top:
            # Dropping one unforced element leaves all clauses hit.
            bit = top^forced
            answers.add(top^(bit&-bit))
    only = next(iter(answers)) if len(answers)==1 else None
    return only,possible


def literal(n,log):
    candidates = set()
    for a in range(1,1<<n):
        if (all(bool(a&q)==z for q,z in log.items()) or
            all((a&q==a)==z for q,z in log.items())):
            candidates.add(a)
    return candidates


def hand(n,ask):
    # Separate transparent construction. Descend from the high
    # end for an odd block, use the other child for witness search.
    full = (1<<n)-1
    def halves(m):
        k = (m.bit_count()+1)//2
        cut = (1<<(m.bit_length()-k))-1
        return m^ (m&cut),m&cut
    m = full
    while m.bit_count()>1:
        a,b = halves(m)
        x,y = ask(a),ask(b)
        if x!=y:
            m = a if x else b
            continue
        def witness(t):
            while t.bit_count()>1:
                j,k = halves(t)
                t = j if (ask(j) if x else 1-ask(full^j)) else k
            return t
        w = witness(a)|witness(b)
        if w==full:
            return w
        more = ask(full^w) if x else 1-ask(w)
        return None if more else w
    return m


def run(n,reader,mode,query):
    ask,log = traced(n,query,cost(n))
    if mode=='old':
        result = earlier(n,reader,ask)
    elif mode=='hand':
        result = hand(n,ask)
    else:
        check(mode=='new','Unknown arm')
        result = act(n,reader[20],ask)
    answer,family = explain(n,log)
    return result,answer,family,log


def flag(support,query,device):
    return int((query&support)==support if device else bool(query&support))


def trial(n,reader,mode,support,device,seed,flipped=-1):
    qs = []
    def fixture(i,j):
        return flag(support,qs[i],device)^int(i==flipped)
    issue,bill = meter(cost(n),seed,cost(n),fixture)
    def query(q):
        qs.append(q)
        return issue(len(qs)-1,0)
    out,only,fam,log = run(n,reader,mode,query)
    tape = bill()
    check(tape['issued']==len(log),'Lost query')
    if flipped<0:
        check(any(support&m==support and all(support&z for z in clauses)
                  for _,m,clauses in fam),'True support excluded')
        if mode!='old':
            check(out is None or out==only==support,'Unsound new claim')
            check(out==support or support.bit_count()>2,'Lost small support')
    return out,only,fam,log,tape
