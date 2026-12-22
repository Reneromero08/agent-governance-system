"""Independent unmasked integrals, Euler deletion and direct Fourier synthesis.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: challenge rival primitive bases before paying for another observation
OFF-FRAME: scalar reflection bound, three character options, level-one eigenform and arbitrary reflected copies
"""
import sys,json
from pathlib import Path
from functools import cache
from hashlib import sha256
from flint import ctx,arb,acb,arb_mat
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"blind_reflection"))
import reader
from observe import guard,read,save,height,need
ctx.prec=224

import oracle
from collections import Counter
ctx.prec=246
PI=2*arb.pi()
EPS=arb("1e-18")


def clock(p,j):
    if j==0:
        return arb(2)/5
    if j<3:
        return arb(2)/5+PI*j/arb(p).log()
    return arb([85,140,191,260][j-3])/100


@cache
def lines(k):
    x,y=[oracle.basis(k,b)[2] for b in (-1,1)]
    need(x<y or x>y,"T2 degeneracy")
    return (-1,1) if x<y else (1,-1)


@cache
def base(k,i,q,p,j):
    if p:
        return complete(k,i,q,50,p if j in (1,2) else 0,j)
    return complete(k,i,q,37,0,-1)


@cache
def complete(k,i,q,sigma,p,j):
    a=oracle.twist(k,q,lines(k)[i])
    s=acb(arb(sigma)/100,clock(p,j) if j>=0 else arb(191 if sigma==37 else -191)/100)
    c=PI/q
    r=arb(k-1)/2
    def high(z,t):
        u=c*t
        total=sum(a[n]*acb(u*n).gamma_upper(z+r)/acb(c*n)**z for n in range(1,171) if a[n]!=0)
        n=171
        rat=(arb(n+1)/n)**(k//2+1)*(-u).exp()
        need(u*n>k and rat<1,"tail ratio")
        tail=2*n*(u*n)**(k//2)*(-u*n).exp()/(1-rat)
        e=arb(0,tail.upper())
        return total+acb(e,e)
    return (high(s,arb(5)/4)+(-1)**(k//2+(q!=1))*high(1-s,arb(4)/5))*acb(c)**s/(s+r).gamma()


@cache
def point(k,i,q,d,h):
    a=oracle.twist(k,q,lines(k)[i])
    y=arb(h)/arb(d).sqrt()
    w=acb(-PI*y,PI*19*y/100).exp()
    n=max(84,int((arb(72)/y).upper().ceil().unique_fmpz())+2)
    need(n<=oracle.N,"Fourier range")
    val=acb(0)
    for m in reversed(range(1,n)):
        val=(val+a[m]*m**(k//2-1)*arb(m).sqrt())*w
    ratio=(arb(n+1)/n)**(k//2+1)*abs(w)
    need(ratio<1,"geometric")
    e=arb(0,(n**(k//2+1)*abs(w)**n/(1-ratio)).upper())
    return (val+acb(e,e))*y**(k//2)


def evaluate(model,cs,p,j):
    k,d,i,q,sign=model
    if not p and j==1:
        return sum(v*point(k,i,q,d,h) for h,v in cs.items())
    if not p:
        u=acb(arb(13)/100,-arb(191)/100)
        val=base(k,i,q,p,0)
        if j==2:
            u=-u
            val=complete(k,i,q,63,0,-1)
        return val*sum(c*acb(h)**u for h,c in cs.items())
    t=clock(p,j)
    h=acb(p)**acb(-arb(1)/2,-t)
    a=oracle.twist(k,q,lines(k)[i])
    den=1-a[p]*h+(a[p]**2-a[p*p])*h*h
    return base(k,i,q,p,j)*den*sum(c*acb(m)**acb(0,-t) for m,c in cs.items() if m%p)


def weights(model,x):
    k,d,i,q,sign=model
    need(i in (0,1) and q in (1,3,4) and d%(q*q)==0 and sign in (-1,1),"branch")
    m=d//(q*q)
    hs=[h for h in range(2,m) if m%h==0 and (h*h<m or (h*h==m and sign>0))]
    cs={1:arb(1),m:arb(sign)}
    for h,v in zip(hs,x,strict=True):
        cs[h]=arb(v)/10**44
        cs[m//h]=sign*cs[h]
    need(cs[1]==1,"normalization")
    return cs


def challenge(proof,record,law,query):
    models=[]
    largest=arb(0)
    for model,x in proof:
        need(model[:2]==law,"wrong law")
        cs=weights(model,x)
        models.append((model,cs))
        for p,j,t in record:
            diff=abs(evaluate(model,cs,p,j)-acb(*t)/10**24)
            need(diff<EPS,"invalid rival")
            largest=max(largest,diff.upper())
    def gap(p,j):
        return abs(evaluate(*models[0],p,j)-evaluate(*models[1],p,j))
    output=max(gap(0,0).lower(),gap(0,1).lower())
    separation=gap(*query)
    need(output>arb("2e-7") and separation>2*EPS,"unearned query")
    return [float(largest),float(output),float(separation.lower())]


def verify():
    need(sha256(Path("final.json").read_bytes()).hexdigest()=="ba3e874829c47995604220d65a19b9363121903d1c6584532e87643e605a6e8c","changed answers")
    keys=read("keys")
    need(sorted(keys)==sorted(oracle.roster()) and len(keys)==112,"population")
    opening=read("gas")
    laws=read("laws")
    fixed=read("fixed")
    states=[read("round"+str(j)) for j in range(4)]
    responses=[read("reply"+str(j)) for j in range(3)]
    need(states[-1]==read("final"),"last round")
    stats=Counter()
    paths=Counter()
    atscale=Counter()
    worst=[0.0,0.0]
    examples=[]
    for row,(key,tape,law,control,raw) in enumerate(zip(keys,opening,laws,fixed["laws"],fixed["raw"],strict=True)):
        k,side,d,q,sign=key
        i=lines(k).index(side)
        model=[k,d,i,q,sign]
        cs=oracle.weights(key)
        need(law["law"]==[k,d],"incorrect law")
        need(control["law"] in (None,[k,d]),"incorrect fixed")
        stats["fixed_unique"]+=int(control["law"] is not None)
        atscale[(d,tape[-1][0])]+=1
        record=[[p,j,z] for p,packet in tape for j,z in enumerate(packet)]
        path=[]
        for step,batch in enumerate(states):
            v=batch[row]
            need(model in v["models"],"actual model excluded")
            if "ask" in v:
                vals=challenge(v["witness"],record,[k,d],v["ask"])
                a,b=[c[0] for c in v["witness"]]
                stats["within" if a==b else "between"]+=1
                examples.append([row,step,a,b,v["ask"],*vals])
                p,j=v["ask"]
                path.append((p,j))
                rec=responses[step][row]
                need(len(rec)==1,"reply")
                record.append([p,j,rec[0]])
            else:
                need(v==states[-1][row],"decision drift")
        paths[tuple(path)]+=1
        stats["adaptive_packets"]+=len(record)
        for p,j,z in record+[[3,j,z] for j,z in enumerate(raw)]:
            need(abs(evaluate(model,cs,p,j)-acb(*z)/10**24)<EPS,"observation")
        result=states[-1][row]
        need(result["models"]==[model],"wrong sibling or twist")
        if d%9==0 and d%16==0:
            stats["twist_test"]+=1
            stats["initial_multiple"]+=int(len(states[0][row]["models"])>1)
        for j,box in enumerate(result["answer"]):
            y=evaluate(model,cs,0,j)
            re,im=[arb(z[0]).union(arb(z[1]))/10**14 for z in box]
            need(acb(re,im).contains(y),"truth escaped")
            diameter=sum((b-a)**2 for a,b in box)
            need(diameter<10**14,"target")
            worst[j]=max(worst[j],diameter**0.5/1e14)
        s=acb(arb(37)/100,arb(191)/100)
        def G(t):
            return acb(arb(d).sqrt()/PI)**t*(t+arb(k-1)/2).gamma()
        y=evaluate(model,cs,0,0)
        yy=evaluate(model,cs,0,2)*G(1-s)/G(s)
        eta=(-1)**(k//2+(q!=1))*sign
        need(abs(y-eta*yy)<arb("1e-40") and abs(y+eta*yy)>arb("1e-7"),"reflection")
        stats["rows"]+=1
    return dict(stats=dict(stats),max_diameters=worst,paths=[[list(map(list,path)),count] for path,count in sorted(paths.items())],
                third=[[d,p,v] for (d,p),v in sorted(atscale.items())],challenges=examples)


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    result=verify()
    save("grade",result,check)
    print({k:v for k,v in result.items() if k!="challenges"})
