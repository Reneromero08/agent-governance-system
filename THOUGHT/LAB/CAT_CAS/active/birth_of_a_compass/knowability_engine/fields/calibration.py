"""All inverse-folded class modes, two numerical expansions and CatOS counts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
from pathlib import Path
from records import ROOT, sizes, S, emit, require, load, pin
sys.path.insert(0,str(ROOT.parent/"menu"))
from calibrate import row, word
from independent import grid, box, invert, derivative, theta, catos, R, ctx
from common import forms
from release import directions
ctx.threads=1
ctx.prec=920


def matrix(d,n):
    fs = [grid(d)[0]]
    while len(fs) <= n:
        choices = set(directions(fs[-1])[0])-set(fs)
        require(len(choices)==1,"not one orbit")
        fs.append(choices.pop())
    seq = list(forms(d))
    require(sorted(fs)==seq==grid(d),"reduced class census")
    h = 2*n+1
    for m,f in enumerate(fs):
        def fold(k):
            return fs[min(k%h,(-k)%h)]
        require(sorted(directions(f)[0])==sorted((fold(m-1),fold(m+1))),"orbit")
    W = [[-2*(2*R.pi()*k*fs.index(f)/h).cos() for f in seq[1:]] for k in range(1,n+1)]
    require(all(abs(sum(w)-1)<R(2)**-150 for w in W),"root sums")
    return W


def run():
    prior = load("../universal/dictionary")
    fields=prior["fields"]
    require(prior["orders"]==[2*n+1 for n in sizes],"orders")
    matrices=[matrix(d,n) for d,n in zip(fields,sizes)]
    oracle=catos(256)
    for d in fields:
        counts=box(grid(d)[0],64)
        z=invert(derivative(oracle,d),range(1,257))
        require(all(z[4*i-1]==counts.get(i,0) for i in range(1,65)),"CatOS")
    out=[]
    calls=pairs=checked=matched=0
    for j in range(1,30):
        line=[]
        for i,(d,W) in enumerate(zip(fields,matrices)):
            v,n=row(d,R(4*j))
            calls+=n
            vals=[word(sum(x*y for x,y in zip(w,v,strict=True))) for w in W]
            if j in (5,10,15):
                require(vals[0]==prior["gas"][j//5-1][i],"E17 calibration")
                matched+=1
            if j in (1,13,26,27,28,29):
                b,tail,k=theta(d,j,30)
                pairs+=k
                for w,(x,y) in zip(W,vals):
                    z=sum(a*c for a,c in zip(w,b,strict=True))
                    require(max(abs(z.real*S-x),abs(z.imag*S-y))+tail*S*sum(map(abs,w))<1,
                            "independent theta")
                    checked+=1
            line.extend(vals)
        require(len(line)==89,"columns")
        out.extend(list(t) for t in zip(*line))
        if j%4==0 or j==29:
            print(j,"sites",calls,"Bessel",pairs,"Gamma pairs",checked,flush=True)
    emit("waves",dict(rows=out,fields=fields,sizes=sizes,bessel=calls,gamma_pairs=pairs,
                      independent=checked,catos=448,shared=matched,prior=pin("../universal/dictionary")))


if __name__=="__main__":
    run()
