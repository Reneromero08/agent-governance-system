"""Rebuild in the erased ideal class, check full spatial reflection and all scores.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products
"""
from pathlib import Path
from hashlib import sha256
from math import gcd,isqrt
import sys,json
from flint import arb,acb,ctx

# P=(3,omega). Q=(q,omega-t) was used on the other side.
P = {23:(-4,2,2,0),59:(7,1,5,0),83:(-5,1,7,0),107:(1,1,11,3)}
S = 10**12


def need(t,msg):
    if not t:
        raise ValueError(msg)


def load(name,pin):
    b=Path(name+".json").read_bytes()
    need(sha256(b).hexdigest()==pin,name)
    return json.loads(b)


def representations(d,n):
    for y in range(1+isqrt(4*n//d)):
        u = isqrt(4*n-d*y*y)
        for k in set([u,-u]):
            if (k-y)%2==0 and k*k+d*y*y==4*n and (y or k>0):
                yield (k-y)//2,y


def class_data(d):
    forms=[]
    for a in range(1,1+isqrt(d//3)):
        for b in range(-a,a+1):
            c,rem = divmod(d+b*b,4*a)
            if rem==0 and a<=c and (b>=0 or (abs(b)<a<c)) and gcd(a,b,c)==1:
                forms.append([a,b,c])
    need(len(forms)==3,"class number")
    a,b,q,t = P[d]
    need(a*a+d*b*b==108 and (a-b)%6==0 and b%3,"cube")
    need(not list(representations(d,3)) and not list(representations(d,q)),"nonprincipal")
    # If P Q is principal then their signs differ. If P Qbar is
    # principal they agree. Compute without assuming the correspondence.
    signs = [s for s,r in [(-1,t),(1,1-t)] if
             any(x%3==0 and (x+r*y)%q==0 for x,y in representations(d,3*q))]
    need(len(signs)==1,"class pairing")
    u=acb(a,b*arb(d).sqrt())
    return forms,signs[0],u*u/108


def full(d,x,w):
    omega = acb(1,arb(d).sqrt())/2
    coeff = [[arb(0)]*1025 for _ in range(2)]
    for n in range(1,1025):
        for q in [1,3]:
            for a,b in representations(d,n*q):
                if q==3 and (a+b)%3:
                    continue
                z = (a+b*omega)**6/(n*q)**3
                coeff[0][n] += 1 if q==1 else 2*x.real
                coeff[1][n] += z.real if q==1 else 2*(x*w*z).real
    return coeff


def check_data(d,coeff,obs,r):
    # Full spatial wave, including the withheld prime. No Mellin filter.
    pi=arb.pi()
    def spatial(z):
        h = arb(z).exp()/arb(d).sqrt()
        t = 2*pi*h
        rem = h.sqrt()*1025*(1025*t)**r*(-1025*t).exp()
        ratio = (arb(1026)/1025)**(r+1)*(-t).exp()
        value = h.sqrt()*sum(a*(t*n)**r*(-t*n).exp() for n,a in enumerate(coeff) if n)
        return value+arb(0,(rem/(1-ratio)).upper())
    a,b=spatial("0.37"),spatial("-0.37")
    need(abs(a-b)<arb("1e-50") and not (a+b).contains(0),"spatial reflection")
    # Independently regenerate all readings using the P lattice, with
    # a separate phase evaluation at each frequency.
    ticks = [acb(0)]*145
    for n in range(1,1025):
        if n%3==0 or coeff[n]==0:
            continue
        base = coeff[n]/n**16
        step = acb(0,-arb(n).log())
        for j in range(145):
            ticks[j] += base*(j*step).exp()
    need(len(obs)==145,"frequencies")
    for z,(a,b) in zip(ticks,obs):
        need(abs(z-acb(a,b)/10**41)+arb(1024)**-14/14<arb("1e-40"),"gas")


def disk(a):
    return arb(a[0]).union(arb(a[1]))/S


def includes(v,z):
    return disk(v[0]).contains(z.real) and disk(v[1]).contains(z.imag)


def orientation(result,x,w):
    need(includes(result["phase"],w),"phase")
    need(not includes(result["omit"],x*x),"mixed-term control")
    need(includes(result["defect"],acb(0)),"local square")
    worst = arb(0)
    for k,c in [("prime",x),("square",x*x)]:
        v = result[k]
        need(includes(v,c) and not includes(v,c.conjugate()),"orientation")
        diag = (sum(arb(h-l)**2 for l,h in v)).sqrt()/(2*S)
        need(diag<arb("0.03"),"width")
        worst=max(worst,diag.upper())
    return float(worst)


def grade():
    ctx.prec=384
    keys=load("key","2a0e990f3dbac0d11dd7531d65c8400b9e531a5bdce691a7218cad23aec26eb5")
    gas=load("gas","f78293964e587e279b5c7de7f0c3bfddd7cd5f6171a029fedb0417b72caa5d94")
    report=load("result","c78f24d961261af80a55430d0de899073d6ed44b68021e31db12f970ee3147fb")
    extra=load("extra","7d8d7a76f105eb36e11d80bc225bc7ae7cb3603b3be4d37244336d4854375cee")
    need(sorted(keys)==sorted([[d,s] for d in P for s in (1,-1)]),"coverage")
    need(sorted(report["extra"])==list(range(8)) and len(gas)==8,"questions")
    out=[]
    for i,(d,s) in enumerate(keys):
        forms,axis,w = class_data(d)
        x=acb(-1,s*axis*arb(3).sqrt())/2
        coeffs=full(d,x,w)
        row=report["records"][i]
        post=extra["records"][i]
        mate=keys.index([d,-s])
        need(gas[i][0]==gas[mate][0] and gas[i][1]!=gas[mate][1],"radial tie")
        need(row["multiplicity"]==2,"tie detection")
        hit_count=[]
        for k,r,coeff,obs in zip(("initial","angular"),(0,3),coeffs,gas[i]):
            check_data(d,coeff,obs,r)
            hits=row[k]["hits"]
            need([h["d"] for h in post[k]["hits"]]==[d],"degree-two")
            expected={(d,r,1)}
            if 3*d<=120:
                for sign in (1,-1):
                    if abs(coeff[3]+sign*arb(3).sqrt())<3:
                        expected.add((3*d,r,sign))
            need({(h["d"],h["r"],h["sign"]) for h in hits}==expected,"alternatives")
            hit_count.append(len(hits))
            for h in hits:
                c = arb(0) if h["d"]==d else h["sign"]*arb(3).sqrt()
                for j,n in enumerate((3,9,27)):
                    need(disk(h["local"][j]).contains(coeff[n]+c*coeff[n//3]),"local")
        mate_coeff=full(d,x.conjugate(),w)[1]
        for j,n in enumerate([3,9],1):
            # Verify the forecast directly even for the ambiguous traces.
            # mate is conjugated by reversing the sign on the angular probe.
            other=mate_coeff[n]
            mixed=int(j==2)
            residual = (coeffs[1][n]+other)/2-mixed-(w**j).real*(coeffs[0][n]-mixed)
            need(residual.contains(0) and abs(residual)<arb("1e-60"),"attenuation")
        first = row["recovery"]
        need(bool(first)==(hit_count==[1,1]),"abstain")
        first_width=orientation(first,x,w) if first else None
        width=orientation(post["conditional"],x,w)
        need(includes(extra["records"][mate]["conditional"]["prime"],x.conjugate()),"swap")
        out.append(dict(d=d,forms=forms,sign=s*axis,hits=hit_count,primary=first_width,
                        conditional=width,cosines=[float(w.real),float((w*w).real)]))
    return out


if __name__=="__main__":
    out=grade()
    path=Path("audit.json")
    if sys.argv[1:]==["--check"]:
        need(out==json.loads(path.read_text()),"grade drift")
    else:
        need(not sys.argv[1:],"args")
        with path.open("x") as f:
            f.write(json.dumps(out,indent=1)+"\n")
    for t in out:
        print(t["d"],t["sign"],t["hits"],t["primary"],t["conditional"],t["cosines"])
