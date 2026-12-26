"""Wave apparatus. No prime response table is produced here.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from random import Random
from functools import lru_cache
from flint import arb as R,acb as C,ctx,dirichlet_char,fmpz_mat
from units25 import S,QS,N,HERE,TRAIN,need,dot,save,pin
import sys
sys.path.insert(0,str(HERE.parent/"critical"))
from source import critical,matrix,grid,box,catos,derivative,invert
from holdout import split

ctx.threads=1
ctx.prec=768


def setup(index):
    rng=Random(250041+index)
    labels=[("Q"+str(q),0) for q in rng.sample(QS,16-5*index)]
    if index:
        for d in (47,71):
            labels.extend(("C"+str(d),j) for j in range(1,len(grid(d))))
    rng.shuffle(labels)
    need(len(labels)==N,"number of modes")
    weights=[[rng.randint(1,9) for _ in labels] for _ in labels]
    need(fmpz_mat(weights).rank()==N,"hidden mixing")
    # Kept separate from the discovery columns. Mix and shuffle independently.
    extra=[[rng.randint(1,9) for _ in labels] for _ in range(12)]
    extra.extend([[int(i==j) for j in range(N)] for i in range(N)])
    rng.shuffle(extra)
    return labels,weights,extra


@lru_cache(None)
def character(q):
    chi=dirichlet_char(q,q-1)
    need(chi.is_real() and chi.order()==2 and chi.is_primitive() and chi.conductor()==q,"character")
    return chi


@lru_cache(None)
def class_model(d):
    return matrix(d,len(grid(d))-1)


@lru_cache(None)
def get(g,t):
    d=int(g[1:])
    if g[0]=="Q":
        ctx.prec=224
        chi=character(d)
        s=C(R(1)/2,t)
        answer=s.dirichlet_l(chi)
        if t in (151,174):
            alt=C(d)**(-s)*sum(chi(i)*s.zeta(R(i)/d) for i in range(1,d))
            need(abs(alt-answer)<R(2)**-95,"Hurwitz check")
        return [answer],1
    ctx.prec=768
    M=class_model(d)
    packet,calls=critical(d,R(t))
    results=[dot(w,packet) for w in M]
    if t in (151,174):
        alt,tail,_=split(d,t)
        for w,v in zip(M,results,strict=True):
            need(abs(dot(w,alt)-v)+tail*sum(map(abs,w))<R(2)**-72,"theta check")
    return [None]+results,calls


def mode_rows(labels,times):
    return [[get(g,t)[0][index] for g,index in labels] for t in times]


def center(z):
    def word(x):
        a=int((x.mid()*S+R(1)/2).floor().unique_fmpz())
        need(abs(x*S-a)<1,"source interval")
        return a
    return [word(z.real),word(z.imag)]


def observe(raw,weights):
    return [[center(dot(row,w)/sum(w)) for w in weights] for row in raw]


def main():
    data=[]
    unknown=[]
    groups=set()
    for i in range(2):
        labels,cols,extra=setup(i)
        groups.update(g for g,j in labels)
        raw=mode_rows(labels,TRAIN)
        data.append(observe(raw,cols))
        unknown.append(observe(raw,extra))
        print("wave panel",i,"recorded",flush=True)
    oracle=catos(256)
    shells=0
    for g in sorted(groups):
        if g[0]=="C":
            d=int(g[1:])
            vals=invert(derivative(oracle,d),range(1,257))
            points=box(grid(d)[0],64)
            need(all(vals[4*i-1]==points.get(i,0) for i in range(1,65)),"CatOS")
            shells+=64
    need(shells==128,"shell checks")
    save("observed",dict(heights=TRAIN,panels=data))
    save("queries",dict(heights=TRAIN,panels=unknown))
    counts={tag:sum(get(g,t)[1] for g in sorted(groups) if g[0]==tag for t in TRAIN)
            for tag in ("C","Q")}
    save("capture",dict(counts=counts,catos=shells,checks=2*sum(len(get(g,151)[0])-
                        int(g[0]=="C") for g in groups),waves=pin("observed.json"),
                        separate=pin("queries.json"),source=pin("waves25.py"),plan=pin("PLAN.md")))


if __name__=="__main__":
    main()
