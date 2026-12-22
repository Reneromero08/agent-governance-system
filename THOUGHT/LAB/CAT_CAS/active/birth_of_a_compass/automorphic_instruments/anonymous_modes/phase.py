"""Recover a complex family from real coefficients and one sign.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from reader import fits,circle
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../prime_return").resolve()))
from base import *


def recover(t,meta):
    n=len(t["table"])
    for k,p in enumerate(meta["labels"]):
        if k<14:
            js=list(range(n))
            vals=meta["cal"][k]
        else:
            js=t["first"][:]
            vals=meta["paid"][k-14][:]
            q=meta["more"][k-14]
            if q is not None:
                js.append(q[0])
                vals.append(q[1])
        x,=fits(t,js,vals)
        if len(set(vals))==1:
            yield p,x,None
            continue
        # In a real mode, x(0)=A, x(g)=A cos + B sin. The imaginary
        # part is A sin - B cos. Recover it via the translation identity.
        i=next(j for j in js if j and not x[j].overlaps(x[0]))
        j=t["table"][i].index(0)
        c=(x[i]+x[j])/(2*x[0])
        s=(1-c*c).sqrt()
        need(s>0,"pivot")
        y=[(x[t["table"][a][j]]-x[t["table"][a][i]])/(2*s) for a in range(n)]
        need(abs(y[0])>0,"orientation")
        yield p,x,y


def pivot(cols):
    return max((float(abs(y[0])),p) for p,x,y in cols[:14] if y is not None)[1]


def orient(cols,h,msg):
    _,a,u=next(z for z in cols if z[0]==h)
    d=abs(u[0])*msg["bit"]
    out={}
    for p,x,y in cols:
        z=d if p==h else (a[0]*x[0]-box(R(msg["star"][str(p)])/10**14,R("5.01e-15")))/d
        if y is None:
            y=[z]*len(x)
        else:
            need(not z.contains(0),"undecided")
            if not z.overlaps(y[0]):
                y=[-v for v in y]
            need(z.overlaps(y[0]),"phase error")
        out[p]=[C(r,i) for r,i in zip(x,y)]
    return out


def value(row):
    s=C(5,"1.25")
    v=C(1)
    for p,z in row.items():
        u=(-s*R(p).log()).exp()
        v/=1-z*u+(z/z.conjugate())*u*u
    logtail=R(2)/(4*199**4)/(1-R(1)/200**5)
    return disk(v,abs(v)*(logtail.exp()-1))


def run(final):
    guard(["laws","labelled"]+(["pivots","links"] if final else []),
          "complex" if final else "pivots")
    laws=load("laws")
    results=[]
    for k,meta in enumerate(load("labelled")):
        table=laws[meta["bank"]]
        cols=list(recover(table,meta))
        h=pivot(cols)
        if not final:
            results.append(h)
            continue
        need(load("pivots")[k]==h,"pivot drift")
        waves=orient(cols,h,load("links")[k])
        out=[]
        for values in zip(*waves.values()):
            row=dict(zip(waves,values))
            flip={p:z.conjugate() for p,z in row.items()}
            out.append(dict(coeff=[put(z) for z in values],value=put(value(row)),flip=put(value(flip))))
        results.append(out)
    save("complex" if final else "pivots",results)


if __name__=="__main__":
    run(sys.argv[1]=="finish")
