"""Build legal blind probes and adversaries from the sealed instruments.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: public table, 35 triples and sealed rival witnesses.
VERIFICATION INPUTS: no posterior predictions.
"""
from records import E,S,U,H,sizes,groups,operator,emit,pin,load,indices,require,supports,triples
from geometry import raw,legal
from random import Random
from fractions import Fraction as F


def words(v,rows,phase):
    # Integer exact signal rounding followed by a deterministic perturbation.
    ans=[]
    for k,row in enumerate(rows):
        val=sum(a*b for a,b in zip(row,v))
        ans.append(round(val*U/S)+((phase+3*k)%7-3)*(U//(8*E)))
    return ans


def build():
    rows,_=operator()
    store=[]
    for j,cols in enumerate(supports):
        for kind in ("equal","ramp","edge"):
            v=[F(0)]*89
            for i in cols:
                if kind=="equal":
                    v[i]=F(1,len(cols))
                elif kind=="ramp":
                    v[i]=F(1+((37*(i+1)+11)%101))
                else:
                    g=groups[i]
                    units=(1,1365,2730)[triples[j].index(g)]
                    v[i]=F(units,4096*sizes[g])
            m=sum(v)
            v=[x/m for x in v]
            store.append((kind,j,v,words(v,rows,len(store))))
    for g,n in enumerate(sizes):
        x=[F(int(i==g),n) for i in groups]
        store.append(("one",g,x,words(x,rows,g)))
    def add(kind,j,x,yes):
        store.append((kind,j,[F(t,H) for t in x],yes))
    def match(kind,j,rec,idx):
        for side in ("x","y"):
            v=rec[side]
            ans=raw(v,rows)
            for i,t in zip(idx,rec["common"],strict=True):
                ans[i]=t
            add(kind,j,v,ans)
    match("prefix",0,load("lower")["prefix"],indices(0))
    for j,plan in enumerate(load("geometry")["endings"],27):
        match("fixed",j,plan["traps"][0],indices(j))
    fork=load("fork")["result"]
    add("fork",0,fork["source"],fork["common"])
    for j,rec in enumerate(fork["rivals"],27):
        v=rec["y"]
        vals=raw(v,rows)
        for i in indices(j):
            vals[i]=fork["common"][i]
        add("fork",j,v,vals)
    match("all",0,load("obstruction")["result"],range(58))
    Random(180289).shuffle(store)
    emit("observed",dict(waves=pin("waves"),samples=[p[3] for p in store]))
    emit("truth",dict(observed=pin("observed"),
                      cases=[[k,j,list(map(str,v))] for k,j,v,t in store]))
    print("released",len(store))


if __name__=="__main__":
    build()
