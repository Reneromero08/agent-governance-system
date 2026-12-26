"""Anonymous complex samples of nontrivial class blends, including strict interior rivals.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import sys
from random import Random
from base27 import R,C,ctx,HERE,S,JMAX,read,save,pin,need,nearest,dot
sys.path.insert(0,str(HERE.parent/"critical"))
from source import critical,grid,box,catos,derivative,invert
from holdout import split
ctx.prec=416
ctx.threads=1
T=2**120


def cosines(n):
    root=2*R.pi()/(2*n+1)
    return [[(root*i*j).cos() for j in range(1,n+1)] for i in range(1,n+1)]


def rivals(cos,row):
    n=len(cos)
    den,*v=row
    need(sum(v)==0 and sum(map(abs,v))==den,"direction")
    shift=[dot(c,v)/(2*den*(2*n+1)) for c in cos]
    return [[R(1)/n+sign*x for x in shift] for sign in (1,-1)]


def recipes(p):
    d=p["d"]
    n=len(p["forms"])-1
    mat=cosines(n)
    rnd=Random(270000+d)
    data=[]
    for i in range(8):
        row=[rnd.randint(1,9) for _ in range(n)]
        data.append(("mix"+str(i),[R(x)/sum(row) for x in row]))
    for key in ("three","four","eight","left"):
        row=p["tasks"][key]["shell"]["rivals"][-1]
        a,b=rivals(mat,row)
        data.extend([(key+"+",a),(key+"-",b)])
    rnd.shuffle(data)
    need(all(all(x>0 for x in w) and abs(sum(w)-1)<R(2)**-320 for _,w in data),"interior")
    return data


def word(z,unit):
    out=[]
    for v in (z.real,z.imag):
        c=nearest(v,unit)
        need(abs(v*unit-c)<1,"precision")
        out.append(c)
    return out


def evaluate(p):
    d=p["d"]
    seq=list(map(tuple,p["forms"]))
    fs=grid(d)
    need(sorted(seq)==fs,"census")
    n=len(fs)-1
    # Critical returns principal minus each other partial zeta. Restore
    # the coefficients in this library's sorted form order.
    mat=[[-2*c[seq.index(f)-1] for f in fs[1:]] for c in cosines(n)]
    need(all(abs(sum(r)-1)<R(2)**-320 for r in mat),"normalization")
    data=recipes(p)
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
                need(all(abs(a-b)+tail<R(2)**-115 for a,b in zip(basis,comp,strict=True)),"theta")
                counts["cross"]+=len(comp)
        values=[dot(row,basis) for row in mat]
        pure.append([word(z,T) for z in values])
        for row,(_,w) in zip(packets,data,strict=True):
            row.append(word(dot(values,w),S))
        if j%36==0:
            print("acquired",d,j,n,flush=True)
    return dict(d=d,packets=packets),dict(d=d,pure=pure,counts=counts)


if __name__=="__main__":
    dsg=read("design")
    need(dsg["geometry"]==pin("geometry.json") and dsg["program"]==pin("design27.py"),"bound")
    actual=[]
    private=[]
    oracle=catos(256)
    for p in read("geometry")["panels"]:
        d=p["d"]
        seq=invert(derivative(oracle,d),range(1,257))
        ref=box(grid(d)[0],64)
        need(all(seq[4*k-1]==ref.get(k,0) for k in range(1,65)),"CatOS")
        a,b=evaluate(p)
        actual.append(a)
        private.append(b)
    save("waves",dict(panels=actual,unit=S,design=pin("design.json"),source=pin("source27.py")))
    save("templates",dict(panels=private,unit=T,catos=128,data=pin("waves.json")))
