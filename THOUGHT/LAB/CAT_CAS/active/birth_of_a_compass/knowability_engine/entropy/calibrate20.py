"""Acquire fresh anonymous columns in disjoint discovery and measurement blocks.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from receipts import HERE,need,pin,save,S,read
import sys
from random import Random
sys.path.insert(0,str(HERE.parent/"critical"))
from source import matrix,grid,critical,R,catos,invert,box,derivative,ctx,word
from holdout import split
from common import prime
from release import orbit
ctx.threads=1


def census(start):
    ds=[]
    for d in range(start+7,start+1024,8):
        if prime(d) and orbit(d):
            ds.append(d)
        if len(ds)==6:
            return ds
    raise ValueError("census")


def acquire(mode):
    need(mode in ("learn","menu"),"usage")
    if mode=="menu":
        need(read("groups")["calibration"]==pin("learn.json"),"unsealed grouping")
    oracle=catos(256)
    panels=[]
    info=[]
    for start in (2048,3072):
        ctx.prec=768
        ds=census(start)
        counts=[len(grid(d))-1 for d in ds]
        W=[matrix(d,n) for d,n in zip(ds,counts)]
        if mode=="learn":
            for d in ds:
                a=invert(derivative(oracle,d),range(1,257))
                data=box(grid(d)[0],64)
                need(all(a[4*i-1]==data.get(i,0) for i in range(1,65)),"CatOS")
        shuffle=list(range(sum(counts)))
        Random(203117+start).shuffle(shuffle)
        calls=theta=checked=0
        rows=[]
        for t in (range(1,25) if mode=="learn" else range(104,24,-1)):
            ctx.prec=512 if t<=32 else (640 if t<=68 else 768)
            line=[]
            for d,M in zip(ds,W):
                v,k=critical(d,R(t))
                calls+=k
                vals=[word(sum(p*q for p,q in zip(w,v,strict=True))) for w in M]
                line.extend(vals)
                if t in (25,64,104):
                    alt,tail,k=split(d,t)
                    theta+=k
                    for w,(x,y) in zip(M,vals,strict=True):
                        z=sum(p*q for p,q in zip(w,alt,strict=True))
                        need(max(abs(z.real*S-x),abs(z.imag*S-y))+tail*S*sum(map(abs,w))<1,
                             "theta mismatch")
                        checked+=1
            need(len(line)==sum(counts),"columns")
            rows.append([line[i] for i in shuffle])
            if t%10==0 or t in (24,25,104):
                print(start,t,calls,theta,flush=True)
        panels.append(rows)
        info.append(dict(start=start,fields=ds,sizes=counts,order=shuffle,bessel=calls,
                         theta=theta,checked=checked,catos=len(ds)*64 if mode=="learn" else 0))
    save(mode,panels)
    save(mode+"_key",dict(info=info,public=pin(mode+".json")))


if __name__=="__main__":
    acquire(sys.argv.pop(1))
