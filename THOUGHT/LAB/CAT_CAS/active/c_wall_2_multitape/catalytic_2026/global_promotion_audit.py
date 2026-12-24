"""Truth-table spans without character arithmetic. Also check free port paths.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_promotion
CORE_TARGET: deterministic multitape
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite proof audit
Research-Gate: diagnostic finite cross-checks of two mathematical lemmas
CONSTRUCTION INPUTS: local sum tables, support and public dimensions
VERIFICATION INPUTS: character path receipt and all small interface components
REPRO: python3 -B global_promotion_audit.py
"""
from itertools import combinations, product
from pathlib import Path
from hashlib import sha256
import json

def need(ok):
    if not ok:
        raise ValueError('audit mismatch')

def patterns(indices,q,k):
    for r in range(min(len(indices),k)+1):
        for support in combinations(indices,r):
            for vals in product(range(1,q),repeat=r):
                yield tuple(zip(support,vals))

def reduce_row(v,tag,basis,p):
    while v:
        pivot = max(v)
        c = v[pivot]
        if pivot not in basis:
            inv = pow(c,-1,p)
            basis[pivot] = ({j:t*inv%p for j,t in v.items()},
                            {j:t*inv%p for j,t in tag.items()})
            return False
        for dst,src in zip((v,tag),basis[pivot]):
            for j,t in src.items():
                u = (dst.get(j,0)-c*t)%p
                if u:
                    dst[j] = u
                elif j in dst:
                    del dst[j]
    return True

def local_kernel(scope,legal,q,k,p):
    basis = {}
    for pat in patterns(scope,q,k):
        v = {i:1 for i,row in enumerate(legal) if all(row[j]==a for j,a in pat)}
        tag = {pat:1}
        if reduce_row(v,tag,basis,p):
            yield tag

def span(test,k,p,numeric=False,promoted=(),target_wire=None):
    # Independent representation: omit label zero from the indicator basis.
    n,h,q = test['n'],test['h'],test['q']
    wires = tuple(range(n*(h+1)))
    cols = {pat:i for i,pat in enumerate(patterns(wires,q,k))}
    rows = {}
    # Each promoted literal contributes only its actual consequence
    # 1-[z=0] and its context multiples, never a new gate truth table.
    for z in promoted:
        for context in patterns([i for i in wires if i!=z],q,k-1):
            v = {cols[tuple(sorted(context+((z,a),)))]:1 for a in range(1,q)}
            reduce_row(v,{},rows,p)
        # Contexts overlapping z can isolate each nonzero label.
        for context in patterns([i for i in wires if i!=z],q,k-1):
            for a in range(1,q):
                reduce_row({cols[tuple(sorted(context+((z,a),)))]:1},{},rows,p)
    for z in wires:
        ins = [] if z<n else [z-n]
        if ins and not test['identity']:
            ins.append((z//n-1)*n+(z+1)%n)
        scope = sorted(ins+[z])
        legal = [dict(zip(ins+[z],v+(sum(v)%q,))) for v in product(range(q),repeat=len(ins))]
        out = [i for i in wires if i not in scope]
        for r in range(min(k-1,len(out))+1):
            kernel = list(local_kernel(scope,legal,q,k-r,p))
            if not kernel:
                continue
            for s in combinations(out,r):
                for val in product(range(1,q),repeat=r):
                    context = tuple(zip(s,val))
                    for law in kernel:
                        v = {cols[tuple(sorted(pat+context))]:a for pat,a in law.items()}
                        reduce_row(v,{},rows,p)
    root = n*h if target_wire is None else target_wire
    target = {cols[((root,a),)]:(a if numeric else 1) for a in range(1,q)}
    return len(cols)-len(rows),reduce_row(target,{},rows,p)

def port(n,q,h,s,wide):
    # Enumerate actual arrays a_0..a_h by the top and all residuals.
    # Every possible one-coordinate change is checked, including reversals.
    coordinates = tuple(range(n*h))
    available = set()
    for pat in patterns(coordinates,q,s):
        error = dict(pat)
        for top in product(range(q),repeat=n):
            word = top
            for i in reversed(range(h)):
                lower = tuple((error.get(i*n+j,0)+
                               (sum(word[:n]) if wide else word[j]))%q for j in range(n))
                word = lower+word
            available.add(word)
    total = len(available)
    diameter = components = 0
    while available:
        stack = [available.pop()]
        components += 1
        tops = set()
        while stack:
            w = stack.pop()
            a = w[-n:]
            if a not in tops:
                for b in tops:
                    diameter = max(diameter,sum(u!=v for u,v in zip(a,b)))
                tops.add(a)
            for j,t in enumerate(w):
                for u in range(q):
                    if t!=u:
                        v = w[:j]+(u,)+w[j+1:]
                        if v in available:
                            available.remove(v)
                            stack.append(v)
    return total,components,diameter

def entry(tables,q,i,j,h):
    if h==1:
        return sum(col[i]==j for col in tables)%q
    acc = 0
    for b in range(len(tables[0])):
        x = entry(tables,q,i,b,h//2)
        y = entry(tables,q,b,j,h-h//2)
        acc = (acc+x*y)%q
    return acc

def scalar(tables,q,h,x,z,borrow):
    total = 0
    for j,v in enumerate(x):
        c = entry(tables,q,0,j,h)
        if not borrow:
            total = (total+c*v)%q
            continue
        for b in range(2):
            bit = (v>>b)&1
            total = (total-(c<<b)*z)%q
            z ^= bit
            total = (total+(c<<b)*z)%q
            z ^= bit
            total = (total+(c<<(b+1))*(z&bit))%q
    return total,z

def actual_format():
    # Each tuple maps output slots to input addresses.
    from itertools import permutations, islice
    tables = tuple(islice(permutations(range(4)),13))
    n = 4
    h = 1+n*(n+1).bit_length()
    answers = {}
    for q in (2,3):
        values = []
        for x in product(range(q),repeat=n):
            row = x
            for _ in range(h):
                row = tuple(sum(row[perm[i]] for perm in tables)%q for i in range(n))
            need(scalar(tables,q,h,x,0,False)==(row[0],0))
            for z in range(2):
                need(scalar(tables,q,h,x,z,True)==(row[0],z))
            values.append(row[0])
        need(set(values)==set(range(q)))
        answers[q] = values
    yes = sum(a==b==0 for a,b in product(answers[2],answers[3]))
    need(yes==6**(n-1))
    print('13 lists, width',n,'depth',h,'mixed inputs',6**n,'accepted',yes)

if __name__=='__main__':
    here = Path(__file__).resolve().parent
    data = json.loads((here/'global_promotion.json').read_text())
    need(sha256((here/'global_promotion.py').read_bytes()).hexdigest()==data['sources']['global_promotion.py'])
    count = 0
    for test in data['paths']:
        q = test['q']
        for k,cap in enumerate(test['caps'],1):
            dim,proved = span(test,k,5-q)
            need((dim,int(proved))==(cap[0],cap[-1]))
            count += 1
            if proved:
                break
        need(span(test,1,q,numeric=True)[1])
        need(span(test,1,q)[1]==(q==2 or test["identity"]))
        need(span(test,q-1,q)[1])
        if test['h']==2:
            n = test['n']
            # Only actual first-round labels become premises.
            known = [j for j in range(n,2*n) if span(test,2,5-q,target_wire=j)[1]]
            need(len(known)==n)
            need(not span(test,2,5-q)[1])
            need(span(test,2,5-q,promoted=known)[1])
            print('second round',q,n,'used',known)
    print('independent spans',count,'plus matched controls',len(data['paths']))
    for q in (2,3):
        for wide in (False,True):
            totals = port(4,q,2,1,wide)
            need(totals[-1]==(0 if wide else 4))
            print('port',q,wide,totals)
    actual_format()
