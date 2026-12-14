"""Generate counterfactual extensions from the earlier Boolean and split programs.

FRAME: bridge
CONSTRUCTION INPUTS: earlier programs and fresh local sensor fixtures
VERIFICATION INPUTS: independent row simulation, a full prefix scan and sealed transfer cases
CARRIER: catalytic_tape
REPRO: python -B run_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a safe stopping rule for composite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from random import Random
from itertools import combinations,product
from probe_history import check,ident
from compose_probe import Instrument,planner,leverage,fuse
from path_cost import play


def witness(programs):
    script = programs[4][:4]
    log = []
    for n in (8,16,32):
        rng = Random(97003+n)
        d = (n-1).bit_length()
        for i in range(3000):
            width = rng.randint(n//2,n+3)
            bank = [()]+list(combinations(range(width),1))+list(combinations(range(width),2))
            if len(bank)<n:
                continue
            rows = rng.sample(bank,n)
            t = [[int(j in row) for row in rows] for j in range(width)]
            q = Instrument(t,True)
            def test(code):
                return planner(q,d,programs[:4],code,programs[3][1],True)
            base = test(script)
            if base['stats']['miss']:
                other = test(script[:3]+[0])
                log.append([n,i,base['stats']['miss'],other['stats']['miss']])
                if other['stats']['miss']==0:
                    check(max(play(t,other['tree']))<=d,'Wrong fix')
                    return dict(table=t,depth=d,before=base,after=other,attempts=i+1,
                                earlier=ident(log),failures=len(log),size=n)
    raise ValueError('No development witness')


def successors(op,n,k):
    # Each of the n old bits can be paired with either new bit.
    # Given just k, every independent assignment is possible here.
    possible = {0}
    for i in range(n):
        outputs = {fuse(op,int(i<k),v,1) for v in (0,1)}
        possible = {s+x for s in possible for x in outputs}
    return possible


def reach(op,n):
    edges = [successors(op,n,k) for k in range(n+1)]
    for j in range(n+1):
        for s in edges:
            if j in s:
                s.update(edges[j])
    return edges


def stop(code,n,k):
    a,b,c = (v-3 for v in code)
    return a*k+b>=c*n


def synthesize(prior):
    op,score = prior[3][1],prior[0]
    pool = list(product(range(7),repeat=3))
    transcript = []
    population = []
    for n in range(2,18):
        edges = reach(op,n)
        def key(k):
            return (-leverage(score,(k,n-k)),max(k,n-k),int(k>n-k))
        for k in range(1,n):
            wish = all(key(k)<=key(j) for j in edges[k])
            population.append([n,k,sorted(edges[k]),wish])
            survivors = [p for p in pool if stop(p,n,k)==wish]
            if len(survivors)!=len(pool):
                transcript.append([n,k,wish,len(survivors)])
            pool = survivors
    check(pool,'No rule in the current language')
    picked = min(pool,key=lambda p:(sum(abs(v-3) for v in p),p))
    return dict(edit=list(picked),pool=pool,interventions=transcript,records=population,
                boolean=op,split=score)


def scan(t,d,prior,code):
    # Reconstruct the earlier sorted-prefix planner. The only editable
    # expression is its termination predicate after each proposal.
    check(prior[4][:3]==[3,0,2],'Different growth, price or tie rule')
    q = Instrument(t,True)
    log = dict(columns=0,extensions=0,offers=0,stops=0,flat=0)
    stuck = []
    def visit(mask,r):
        n = mask.bit_count()
        if n==1:
            return mask.bit_length()-1
        atoms = {}
        if r:
            for j,m in enumerate(q.atoms):
                hit = m&mask
                log['columns'] += 1
                if hit and hit!=mask:
                    atoms.setdefault(hit,j)
        if not atoms:
            stuck.append([i for i in range(q.n) if mask>>i&1])
            return None
        offers = []
        def add(word,hit):
            if hit and hit!=mask:
                k = hit.bit_count()
                gain = leverage(prior[0],(n-k,k))
                offers.append(((-gain,max(k,n-k)),int(n-k<k),word,hit))
                log['offers'] += 1
        for hit,j in atoms.items():
            add((j,),hit)
        if n>2:
            word = ()
            hit = 0
            for extra in sorted(atoms,key=int.bit_count):
                new = extra if not word else fuse(prior[3][1],hit,extra,mask)
                word += (atoms[extra],)
                log['extensions'] += 1
                log['flat'] += int(hit==new)
                hit = new
                add(word,hit)
                if stop(code,n,hit.bit_count()):
                    log['stops'] += 1
                    break
        _,_,word,hit = min(offers)
        return [word,[(0,visit(mask^hit,r-1)),(1,visit(hit,r-1))]]
    tree = visit((1<<q.n)-1,d)
    log['work'] = sum(log[k] for k in ('columns','offers','extensions'))
    return dict(tree=tree,open=stuck,work=log)
