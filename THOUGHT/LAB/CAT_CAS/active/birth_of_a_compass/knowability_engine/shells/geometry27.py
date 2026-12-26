"""Exact question and rival compiler. No source or character values.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: integer form incidence, labels for the folded class orbit, normalization.
VERIFICATION INPUTS: none. The grader uses separate lattice counts.
"""
import sys
from fractions import Fraction as F
from math import isqrt,lcm
from base27 import HERE,need,save,pin,dot
sys.path.insert(0,str(HERE.parent/"amplitude"))
from routes26 import prime,possible,directions,represented


def select(start):
    tests=0
    for d in range(start+1,start+4097):
        if d%24!=23 or not prime(d):
            continue
        tests+=1
        fs=possible(d)
        if not 16<=len(fs)-1<=48:
            continue
        seq=fs[:1]
        while len(seq)<len(fs):
            choices=set(directions(seq[-1])[0])-set(seq)
            if len(choices)!=1:
                break
            seq.append(choices.pop())
        if sorted(seq)==fs:
            return d,seq,tests
    raise ValueError("no field in release")


def route(f):
    attempts=0
    for p in range(3000001,3300000,2):
        if not prime(p):
            continue
        attempts+=1
        found=represented(f,p)
        if found:
            return dict(form=f,ticket=found,tests=attempts)
    raise ValueError("unrouted")


def e(n,k):
    return [int(j==k) for j in range(n)]


def rows(seq):
    # Up to 8 all these forms have y=0 by Q(x,y)>=d*y^2/(4a).
    need(all(4*a*c-b*b>32*a for a,b,c in seq),"small shells")
    out=[]
    for k in range(2,9):
        z=[int(k%a==0 and isqrt(k//a)**2==k//a) for a,b,c in seq]
        out.append((z[1:],F(z[0],2)))
    return out


def encode(x):
    v=lcm(*(a.denominator for a in x))
    return [v]+[int(a*v) for a in x]


def solve(q,bank,exchange):
    n=len(q)
    # A pivot row keeps its representation in the original observations.
    base=[]
    rivals=[]
    def reduce(v,co):
        for pivot,row,recipe in base:
            scale=v[pivot]
            if scale:
                v=[x-scale*y for x,y in zip(v,row)]
                co=[x-scale*y for x,y in zip(co,recipe)]
        return v,co
    m=len(bank)+1
    for k,(row,fixed) in enumerate([([1]*n,F(1,2))]+bank):
        v,co=reduce(list(map(F,row)),list(map(F,e(m,k))))
        if any(v):
            p=next(i for i,x in enumerate(v) if x)
            base.append((p,[a/v[p] for a in v],[a/v[p] for a in co]))
        z,mix=reduce(list(map(F,q)),[F(0)]*m)
        if not any(z):
            gain=[-a for a in mix]
            offset=-gain[0]/2-dot(gain[1:],[b for r,b in bank])
            return dict(depth=k,formula=encode([offset]+gain[1:]),rivals=rivals)
        # Work backward to find a vector killed by the retained rows.
        u=list(map(F,e(n,max(range(n),key=lambda j:abs(z[j])))))
        for p,r,_ in reversed(base):
            u[p]=-dot(r,u)
        if k==len(bank) and dot(exchange,q) and all(dot(exchange,a)==0 for a,b in bank):
            u=list(map(F,exchange))
        size=sum(map(abs,u))
        u=[a/size for a in u]
        need(sum(u)==0 and all(dot(u,r)==0 for r,_ in bank[:k]) and abs(dot(u,q))>F(1,100),"dual")
        rivals.append(encode(u))
    return dict(depth=None,formula=None,rivals=rivals)


def panel(start):
    d,seq,tried=select(start)
    n=len(seq)-1
    desired=[(2,None),(3,None),(4,None),(6,1),(6,5),(8,None)]
    labels=["two","three","four","left","right","eight"]
    tasks={}
    targets={}
    for label,(a,b) in zip(labels,desired,strict=True):
        ids=[i for i,f in enumerate(seq) if a==f[0] and (b is None or f[1]==b)]
        need(len(ids)==1,"form multiplicity")
        targets[label]=route(seq[ids[0]])
        tasks[label]=e(n,ids[0]-1)
    for tag,sign in (("sum",1),("difference",-1)):
        tasks[tag]=[x+sign*y for x,y in zip(tasks["left"],tasks["right"],strict=True)]
    shell=rows(seq)
    moments=[(e(n,k),F(0)) for k in range(n-1)]
    table={}
    for tag,q in tasks.items():
        table[tag]=dict(q=q,shell=solve(q,shell,tasks["difference"]),
                        moment=solve(q,moments,tasks["difference"]))
    horizon=(d+1)//24
    return dict(d=d,forms=seq,prime_tests=tried,tasks=table,targets=targets,
                rows=[encode([b]+r) for r,b in shell],first_split=horizon)


if __name__=="__main__":
    panels=[panel(s) for s in (8192,12288)]
    for f in panels:
        print(f["d"],len(f["forms"])-1,f["first_split"],[(k,t["shell"]["depth"],t["moment"]["depth"])
                for k,t in f["tasks"].items()])
    save("geometry",dict(panels=panels,plan=pin("PLAN.md"),compiler=pin("geometry27.py")))
