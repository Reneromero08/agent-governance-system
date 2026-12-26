"""Ask new prime questions only of the phase reader's already fixed blocks.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: inferred block masses and fixed linear decoder, independent wave columns.
VERIFICATION INPUTS: none. Each query column is decoded alone. No source code import.
"""
from math import isqrt
from units25 import S,N,EPS,TRAIN,need,pin,read,save,primes
from phase25 import R,M,block,unpack,pack,real_rows


def known(g,p):
    d=int(g[1:])
    if g[0]=="Q":
        # Identification plus the known quadratic character law.
        x=pow(p,(d-1)//2,d)
        need(x in (0,1,d-1),"symbol")
        return -1 if x==d-1 else x
    # The supplied class prior is only the constant sector. We do not
    # compute a phase-dependent coefficient for any individual class mode.
    if pow(-d,(p-1)//2,p)==p-1:
        return 0
    for b in range(isqrt(4*p//d)+1):
        a=isqrt(4*p-d*b*b)
        if a*a+d*b*b==4*p and (a-b)%2==0:
            return 1
    return None


def estimate(rules,masses):
    nominal=R(0)
    extra=R(0)
    for r,w in zip(rules,masses,strict=True):
        if r is None:
            extra+=abs(w)
        else:
            nominal+=r*w
    center,radius=pack(nominal+R(0,extra.abs_upper()))
    return [center,radius] if radius<=EPS else None


def apply(info,lines):
    need(info["state"]=="forced","unresolved inventory")
    rows=real_rows(lines)
    decoder=block(info["decoder"])
    masses=[list(t) for t in zip(*info["masses"])]
    # The decoder was fixed without access to query columns, which have
    # no role in phase identification, ranking or calibration.
    for j in range(len(lines[0])):
        ans=decoder*M([[rows[i][j]] for i in info["pivots"]])
        masses.append([pack(v[0]) for v in ans.tolist()])
    rules=[[known(g,p) for g in info["groups"]] for p in primes()]
    outputs=[[estimate(r,[unpack(x) for x in w]) for r in rules] for w in masses]
    print("outputs",sum(z is not None for row in outputs for z in row),
          "of",len(outputs)*len(rules),"endpoints",sum(all(x is not None for x in r) for r in rules),
          "mass radius",max(x[1] for row in masses for x in row)/S,flush=True)
    return dict(masses=masses,answers=outputs,rules=rules)


if __name__=="__main__":
    frozen=read("inferred")
    new=read("queries")
    need(new["heights"]==TRAIN and frozen["reader"]==pin("phase25.py") and
         frozen["menu"]==pin("units25.py"),"binding")
    results=[apply(f,q) for f,q in zip(frozen["panels"],new["panels"],strict=True)]
    save("predictions",dict(panels=results,primes=primes(),inference=pin("inferred.json"),
                            queries=pin("queries.json"),method=pin("forecast25.py")))
