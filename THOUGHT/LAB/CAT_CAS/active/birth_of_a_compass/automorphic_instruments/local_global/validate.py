"""Spatial grading in skew coordinates, rival maps and a separate Mellin split.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from source import *
from itertools import combinations
from fractions import Fraction
from collections import defaultdict


def places(n):
    p=2
    out=[]
    while n>1:
        if n%p==0:
            power=1
            while n%p==0:
                power*=p
                n//=p
            out.append((p,power))
        p+=1
    return out


def isometry(f,g,m):
    a,b,c=f
    A,B,H=g
    need(A==a,"axis")
    e=t=0
    signs=[]
    for p,h in places(m):
        for s in (1,-1):
            z=Fraction(s*B-b,2*a)
            if z.denominator%p:
                signs.append(s)
                break
        else:
            raise ValueError("local map")
        need(a*z*z+b*z+c==H,"transport")
        k=m//h*pow(m//h,-1,h)
        e+=k*s
        t+=k*z.numerator*pow(z.denominator,-1,h)
    need(gcd(e,m)==1 and (a*e*e-A)%m==0 and
         (e*(2*a*t+b)-B)%m==0 and (a*t*t+b*t+c-H)%m==0,"map")
    return [e%m,t%m,signs]


def ring(r):
    return C(R(0,r),R(0,r))


def analytic(f):
    u,v,w=skew(f)
    det=(R(4*u*w-v*v)/4).sqrt()
    limit=32
    small=Counter()
    total=Counter()
    for x in range(-3*limit,3*limit+1):
        for y in range(-2*limit,2*limit+1):
            n=u*x*x+v*x*y+w*y*y
            if n:
                total[n]+=1
                if abs(x)<=30 and abs(y)<=20:
                    small[n]+=1
    need(det<f[0]*R(10).sqrt()/2,"shape")
    direct=sum(h*(R(n)/det)**C(-6,-2) for n,h in total.items())
    direct+=ring(R(800)/limit**10)
    # Reflected point and different split. Include a larger skew box.
    z=C(".5","-1.25")
    T=R(4)/3
    completed=T**(z-1)/(z-1)-T**z/z
    for n,h in small.items():
        k=R(n)*R.pi()/det
        if k>120:
            continue
        for s,bound in [(z,T),(1-z,1/T)]:
            completed+=h*C(k*bound).gamma_upper(s)/k**s
    completed+=ring("1e-25")
    return [direct,completed*R.pi()**(1-z)/(1-z).gamma()]


def verify():
    key=load("secret")
    plans=load("policy")
    readings=load("local")
    data=load("sealed")
    bits=load("bits")
    groups=defaultdict(list)
    errors=[0.,0.]
    nonzero=gaussian=visits=queries=linear=badprime=0
    refs=[]
    for i,(f,p,out) in enumerate(zip(key,plans,data,strict=True)):
        a,b,c=f
        d=4*a*c-b*b
        need(out["form"]==f and p["d"]==d,"identity")
        need(all(h==l for h,l in places(a)) and gcd(a,b)==1,"squarefree")
        need(2*len(p["options"])==2**len(places(a)),"orbit")
        need(len(bits[i])==len(places(a))-1,"budget")
        queries+=len(bits[i])
        linear+=min(1+p["options"].index(f),len(p["options"])-1)
        groups[a,d].append(i)
        local=[zeros(f,j) for j in probes]
        need(local==readings[i]["zeros"],"basis control")
        need([zeros(skew(f),j) for j in held]==p["predicted"],"held out local")
        values=counts(f,4096)
        expected=[values[t] for t in shells]
        need(expected==out["prime"],"prime")
        need(a==min(values) and c==min(n for n,k in values.items()
            if k>2*int(n%a==0 and isqrt(n//a)**2==n//a)),"minima")
        nonzero+=sum(v!=0 for v in expected)
        odd=[q for q,h in zip(shells,expected) if h and q%4==3]
        gaussian+=len(odd)
        badprime+=int(bool(odd))
        values2=analytic(f)
        for j,(z,r) in enumerate(zip(out["values"],values2,strict=True)):
            y=C(*map(R,z))
            need(y.overlaps(r) and abs(y-r)<R("1e-8"),"analytic")
            errors[j]=max(errors[j],float(abs(y-r).upper()))
        refs.append(dict(odd=odd,analytic=[[s.str(36,more=True)
                     for s in [r.real,r.imag]] for r in values2]))
    cases=[]
    m=2**7*3**4*5**3*7**2*11*13
    for (a,d),idx in sorted(groups.items()):
        possible=plans[idx[0]]["options"]
        need(sorted(key[i] for i in idx)==possible,"full orbit")
        need(len({tuple(bits[i]) for i in idx})==len(idx),"transcripts")
        ends=Counter(tuple(bits[i][:-1]) for i in idx)
        need(set(ends.values())=={2},"one missing bit")
        pairs=[]
        for i,j in combinations(idx,2):
            need(readings[i]==readings[j] and plans[i]==plans[j],"local disclosure")
            x,y=data[i],data[j]
            alt=next((p for p,r,s in zip(shells,x["prime"],y["prime"]) if r!=s),None)
            def apart(k):
                return not C(*map(R,x["values"][k])).overlaps(C(*map(R,y["values"][k])))
            pairs.append(dict(i=i,j=j,map=isometry(key[i],key[j],m),prime=alt,
                              regular=apart(0),central=apart(1)))
            visits+=1
        cases.append(dict(a=a,d=d,labels=idx,pairs=pairs))
    summary=dict(groups=len(groups),records=len(key),bits=queries,linear=linear,pairs=visits,
                 local=len(probes),fresh=len(held),prime_columns=len(shells),nonzero=nonzero,
                 gaussian=gaussian,rows_against_gaussian=badprime,errors=errors,
                 prime_distinct=sum(bool(z["prime"]) for c in cases for z in c["pairs"]),
                 gas_distinct=sum(z["regular"] for c in cases for z in c["pairs"]),
                 center_distinct=sum(z["central"] for c in cases for z in c["pairs"]))
    print(summary)
    return dict(summary=summary,groups=cases,records=refs,modulus=m)


if __name__=="__main__":
    need(Path("predictions.sha256").exists(),"forecast")
    save("audit",verify())
