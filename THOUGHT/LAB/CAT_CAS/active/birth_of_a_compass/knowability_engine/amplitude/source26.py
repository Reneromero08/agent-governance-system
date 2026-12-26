"""Class wave acquisition using the E19 source. Keep templates separate from queries.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
from random import Random
from base26 import R,C,ctx,HERE,S,U,JMAX,read,save,pin,need,nearest,dot
sys.path.insert(0,str(HERE.parent/"critical"))
from source import critical,matrix,grid,box,catos,derivative,invert
from holdout import split
ctx.prec=288
ctx.threads=1
T=2**68


def recipes(d,n):
    rnd=Random(260000+d)
    data=[]
    for i in range(11):
        row=[rnd.randint(1,9) for _ in range(n)]
        data.append(("blend"+str(i),[R(x)/sum(row) for x in row]))
    x=[(2*R.pi()*k/(2*n+1)).cos() for k in range(1,n+1)]
    h=(n-1)//2
    def spiked(k):
        return [(R(1)/n+4*int(k==j))/5 for j in range(n)]
    def endpoints(mean,add_uniform):
        t=(mean-x[-1])/(x[0]-x[-1])
        w=[t]+[R(0)]*(n-2)+[1-t]
        return [(R(1)/n+4*v)/5 for v in w] if add_uniform else w
    data.extend([("high",spiked(0)),("low",spiked(n-1)),("middle",spiked(h)),
                 ("chord",endpoints(x[h],True)),("cancel",endpoints(R(0),False))])
    rnd.shuffle(data)
    need(all(min(w,key=float)>=0 and abs(sum(w)-1)<R(2)**-192 for _,w in data),"mixtures")
    return data


def word(z,unit):
    out=[]
    for v in (z.real,z.imag):
        c=nearest(v,unit)
        need(abs(v*unit-c)<1,"precision")
        out.append(c)
    return out


def evaluate(d):
    n=len(grid(d))-1
    mat=matrix(d,n)
    data=recipes(d,n)
    packets=[[] for _ in data]
    pure=[]
    counts=dict(bessel=0,theta=0,cross=0)
    for j in range(JMAX+1):
        t=R(j)/2
        if j:
            basis,jobs=critical(d,t)
            counts["bessel"]+=jobs
        if j in (0,1,JMAX):
            comp,tail,units=split(d,t)
            counts["theta"]+=units
            if j==0:
                basis=[z+C(R(0,tail),R(0,tail)) for z in comp]
            else:
                need(all(abs(a-b)+tail<R(2)**-80 for a,b in zip(basis,comp,strict=True)),"theta")
                counts["cross"]+=len(comp)
        values=[dot(row,basis) for row in mat]
        pure.append([word(z,T) for z in values])
        for row,(_,w) in zip(packets,data,strict=True):
            row.append(word(dot(values,w),S))
        if j%24==0:
            print("acquired",d,j,n,flush=True)
    return dict(d=d,packets=packets),dict(d=d,pure=pure,counts=counts)


def main():
    dsg=read("design")
    need(dsg["routes"]==pin("routes.json") and dsg["reader"]==pin("design26.py"),"bound")
    actual=[]
    private=[]
    oracle=catos(256)
    for f in dsg["panels"]:
        d=f["d"]
        seq=invert(derivative(oracle,d),range(1,257))
        ref=box(grid(d)[0],64)
        need(all(seq[4*k-1]==ref.get(k,0) for k in range(1,65)),"CatOS")
        a,b=evaluate(d)
        actual.append(a)
        private.append(b)
    save("waves",dict(panels=actual,unit=S,design=pin("design.json"),source=pin("source26.py")))
    save("templates",dict(panels=private,unit=T,catos=128,data=pin("waves.json")))


if __name__=="__main__":
    main()
