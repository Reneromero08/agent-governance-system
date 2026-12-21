"""Build positive names and replay purchases using only the learned table.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_reference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when an extra reference can be replaced
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible tables with declared extra sensor access
"""
from itertools import combinations
from growth import Limit, mix, readout
from transport import period, wrap


def run(bench,stocks,law,recipes=(),policy='defer',blocked=lambda p:False):
    slot,word = law
    block = period(word)
    assert slot==0
    cache,steps,products = {},[],{}
    activated,controls,used = [],list(stocks),[]
    remaining = iter(recipes)
    ops = 0
    model = None
    status = 'open'

    def ask(probe,x):
        nonlocal ops
        stock,context = probe
        q = readout(context,x)
        k = stock,q
        if k not in cache:
            cost = 2*q.count('+')
            if cost>256 or len(cache)>=25000 or ops+cost>2000000:
                raise Limit
            cache[k] = bench.read(stock,q)
            ops += cost
        return cache[k]

    def name(x):
        for i,row in enumerate(steps):
            if ask(row['probe'],x):
                return i
        return None

    def install(x,p,parent=None,ctrl=None):
        assert ask(p,x)
        steps.append(dict(sample=x,probe=p,parent=parent,ctrl=ctrl,
                          reads=len(cache),operations=ops))
        if x not in controls:
            controls.append(x)
        return len(steps)-1

    def activate(x):
        if x!=stocks[0]:
            bench.buy(x)
        activated.append(x)
        install(x,(x,'?'))

    def identify(i,r):
        row = steps[i]
        q = mix(row['sample'],r)
        match = name(q)
        if match is not None:
            return match
        # Transport a positive name through the inferred inverse stream.
        stock,old = row['probe']
        inner = '?'
        for j in range(129):
            inner = wrap(inner,block[j%len(block)],r)
            probe = stock,readout(old,inner)
            if ask(probe,q):
                if blocked(probe):
                    return None
                return install(q,probe,i,r)
        raise Limit

    try:
        activate(stocks[0])
        if policy=='prepay':
            for stock in stocks[1:]:
                activate(stock)
        while True:
            # Both lists may grow. Revisit older rows under new controls.
            while len(products)<len(steps)*len(controls):
                for i,_ in enumerate(steps):
                    for r in controls:
                        if (i,r) not in products:
                            products[i,r] = identify(i,r)
            ids = [name(x) for x in stocks]
            if None not in ids:
                samples = [s['sample'] for s in steps]
                table = [[products[i,r] for r in samples] for i in range(len(samples))]
                if all(None not in line for line in table):
                    model = dict(stocks=ids,table=table,samples=samples,
                                 lamp=[int(ask((stocks[0],'?'),q)) for q in samples])
                    status = 'certified'
                break
            nxt = next((q for q in remaining if q not in controls),None)
            if nxt is not None:
                controls.append(nxt)
                used.append(nxt)
            elif policy=='withhold':
                break
            else:
                activate(stocks[ids.index(None)])
    except Limit:
        status = 'cap'
    return dict(model=model,status=status,steps=steps,activated=activated,
                used=used,reads=len(cache),operations=ops,
                query_bytes=sum(1+len(q) for _,q in cache),controls=len(controls))


def simulate(table,stocks,extra):
    # What would the same closure have cost with these available controls?
    known = {stocks[0]}
    paid = 0
    while True:
        while True:
            more = {table[i][j] for i in known for j in known|set(stocks)|set(extra)}
            if more<=known:
                break
            known |= more
        missing = next((x for x in stocks if x not in known),None)
        if missing is None:
            return paid
        known.add(missing)
        paid += 1


def recover(result):
    # All samples were physically made. Retain only expressions, never IDs.
    if result['model'] is None or len(result['activated'])==1:
        return [],0
    m = result['model']
    table,ids = m['table'],m['stocks']
    needed = simulate(table,ids,range(len(table)))
    if needed==len(result['activated'])-1:
        return [],1
    choices = sorted(set(range(len(table)))-set(ids),
                     key=lambda i:(len(m['samples'][i]),m['samples'][i]))
    tried = 1
    for n in range(1,len(choices)+1):
        for subset in combinations(choices,n):
            tried += 1
            if simulate(table,ids,subset)==needed:
                return [m['samples'][i] for i in subset],tried
    raise AssertionError('all controls should suffice')


class Pilot:
    def __init__(self,law):
        self.law = law
        self.memory = []

    def enter(self,bench,stocks):
        report = run(bench,stocks,self.law,self.memory)
        learned,work = recover(report)
        new = [q for q in learned if q not in self.memory]
        self.memory.extend(new)
        report.update(added=new,simulations=work)
        return report
