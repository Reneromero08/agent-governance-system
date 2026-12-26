"""Replay the proof obligations without fitting, and reconstruct the prime table by reduction.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from ledger22 import read,save,need,pin,HERE
from fractions import Fraction as F
from math import isqrt,comb
from flint import ctx,arb
import sys
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import possible,directions,reduce_form
ctx.threads = 1
ctx.prec = 224
S,E,Q = 2**68,2**32,2**56


def independently_check(block,plan):
    n = len(block[0])
    rows = plan["rows"]
    need(len(rows)==n-1 and all(len(w)==161 for w in rows),"dimension")
    last = [(Q if i==0 else 0)-sum(x) for i,x in enumerate(zip(*rows))]
    W = rows+[last]
    e = []
    for site in block:
        radius = max([S]+[2+abs(x)+abs(y) for x,y in site])
        e.extend([2+(radius-1)//E]*2)
    defects = []
    for a in range(n):
        v = [S]+sum([r[a] for r in block],[])
        defects.append(sum(abs(sum(x*y for x,y in zip(v,w,strict=True))-int(i==a)*S*Q)
                           for i,w in enumerate(W)))
    need(max(defects)==plan["fit"],"indicator residual")
    B = [[a*b for a,b in zip(w[1:],e,strict=True)] for w in W]
    need(sum(abs(t) for row in B for t in row)==plan["box"],"box")
    gram = 0
    for i,row in enumerate(B):
        for j in range(i+1):
            gram += (1 if i==j else 2)*abs(sum(a*b for a,b in zip(row,B[j],strict=True)))
    g = plan["gram"]
    need((g-1)**2<160*gram<=g**2,"quadratic")
    bound = F(max(defects)+min(g,plan["box"]),S*Q)
    k = plan["k"]
    need(F(plan["bound"])==bound and F(plan["error"])==bound+F(n,2*k),"propagation")
    need(bound+F(n,2*k)<F(1,8192)<=bound+F(n,2*(k-1)),"denominator")
    d = n-1
    b = plan["lower_bits"]
    need(2**(b-1)*comb(2*d,d)<16384**d<=2**b*comb(2*d,d),"volume floor")
    need(2**(plan["bits"]-1)<comb(k+d,d)<=2**plan["bits"],"code width")
    return dict(modes=n,stream=True,packing=True,fit=max(defects),sites=len(block))


def prime_check(q,info,primes,scale):
    # Independent of the shell-count algorithm and the E20 cosine matrix.
    # A primitive representation of p gives the equivalent form (p,b,c).
    order = info["order"]
    inv = [order.index(i) for i in range(len(order))]
    start = 0
    split = 0
    for d,n in zip(info["fields"],info["sizes"],strict=True):
        forms = possible(d)
        chain = [forms[0]]
        while len(chain)<len(forms):
            cand = set(directions(chain[-1])[0])-set(chain)
            need(len(cand)==1,"chain")
            chain.extend(cand)
        need(sorted(chain)==forms and len(chain)==n+1,"class count")
        h = 2*n+1
        lut = [(2*arb.pi()*i/h).cos() for i in range(h)]
        for p,row in zip(primes,q["prime"],strict=True):
            roots = [b for b in range(1,2*p,2) if (d+b*b)%(4*p)==0]
            need(len(roots) in (0,2),"unramified")
            idx = {chain.index(reduce_form(p,b,(d+b*b)//(4*p))) for b in roots}
            need(len(idx)==int(bool(roots)),"conjugates")
            split += bool(roots)
            for j in range(1,n+1):
                value = row[inv[start+j-1]]
                need(q["field"][inv[start+j-1]]==d,"column order")
                if roots:
                    z = lut[(j*next(iter(idx)))%h]
                    need(abs(z*scale-value)<1 and abs(value)>1,"class phase")
                else:
                    need(value==0,"inert")
        start += n
    need(start==len(order),"dictionary")
    return dict(split=split,inert=6*len(primes)-split,entries=len(primes)*len(order))


def check_fields(panel):
    # Component count and direct rank for the field dictionary crossed
    # with one three-way grouping. Unused sign labels are omitted.
    import flint
    census = {}
    fields = panel["field"]
    for row in panel["prime"]:
        edges = set(zip(fields,[(x>0)-(x<0) for x in row]))
        labels = sorted(set(t for _,t in edges))
        nodes = set(fields)|set(labels)
        groups = 0
        while nodes:
            seen = {nodes.pop()}
            for _ in range(len(nodes)):
                seen |= {b for a,b in edges if a in seen}|{a for a,b in edges if b in seen}
            nodes -= seen
            groups += 1
        M = [[int(d==f) for d,t in edges] for f in sorted(set(fields))]
        M += [[int(t==r) for d,t in edges] for r in labels]
        direct = flint.fmpz_mat(M).rank()-1
        need(direct==len(M)-groups-1,"overlap prediction")
        census[str(direct)] = census.get(str(direct),0)+1
    return census


if __name__=="__main__":
    q = read("queries")
    primes = q["primes"]
    need(primes==[i for i in range(4097,primes[-1]+1) if all(i%j for j in range(2,isqrt(i)+1))]
         and len(primes)==256,"prime list")
    results = []
    for p,block in enumerate(read("../entropy/menu")):
        panel = q["panels"][p]
        row = independently_check(block,read("design")["panels"][p])
        row.update(prime_check(panel,read("../entropy/menu_key")["info"][p],primes,q["scale"]))
        row["overlap"] = check_fields(panel)
        print(row)
        results.append(row)
    save("audit",dict(results=results,design=pin("design.json"),queries=pin("queries.json")))
