"""Second enumeration, exact residual and independent tape and output tests.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from math import isqrt
import numpy as np
from design import N,C,S,load,save,check,calibration,digest

getcontext().prec=64


def catalogue():
    return sorted(d for q in range(1,65664) if
                  65409 <= (d:=q if q%4==3 else 4*q) <= 65663 and
                  all(q%(p*p) for p in range(2,isqrt(q)+1)))


def folded(d):
    rows=[]
    for a in range(1,isqrt(d//3)+1):
        for c in range(a,(d+a*a)//(4*a)+1):
            if 4*a*c<d:
                continue
            b=isqrt(4*a*c-d)
            if b<=a and b*b==4*a*c-d:
                rows.append((a,b,c))
    return sorted(rows)


def grid(f,top=N):
    a,b,c=f
    x=np.arange(-isqrt(2*top//a),isqrt(2*top//a)+1)
    y=np.arange(-isqrt(2*top//c),isqrt(2*top//c)+1)[:,None]
    n=a*x*x+b*x*y+c*y*y
    unique,cnt=np.unique(n[(n>0)&(n<=top)],return_counts=True)
    check(np.all(cnt%2==0),"sign")
    return np.repeat(unique,cnt//2)


def check_certificate(words,design,fields):
    # Direct lattice boxes count both signs. No sparse matrix reused.
    amounts=np.zeros(len(fields),dtype=np.int64)
    labels=[]
    maxw=int(np.abs(words).max())
    for j,d in enumerate(fields):
        fs=folded(d)
        check(grid(fs[0]).tolist()==[k*k for k in range(1,isqrt(N)+1)],"square")
        total=np.zeros(len(fields),dtype=np.int64)
        for a,b,c in fs[1:]:
            labels.append((j,a,b,c))
            indices=grid((a,b,c))
            check((maxw*len(indices)+C)*2*len(fs)<2**63,"residual safety")
            col=words[indices-1,:].sum(axis=0)
            col[j]-=C
            total+=(1 if b in (0,a) or a==c else 2)*np.abs(col)
        amounts=np.maximum(amounts,total)
    check(digest(labels)==design["labels_sha256"],"forms")
    ceilings=[isqrt((n**5)<<80)+1 for n in range(1,N+1)]
    for j,r in enumerate(design["certificate"]):
        check(r["d"]==fields[j] and int(amounts[j])==r["residual_units"],"residual")
        sq=sum(int(w)**2*v for w,v in zip(words[:,j],ceilings))
        # Recompute gain with squared outward rounding and compare by squaring.
        slack=r["joint_e12"]*C-int(amounts[j])*10**12
        check(slack>=0 and (slack<<20)**2 >= 530**2*sq,"joint budget")
    return len(labels)


def audit_packets(words,fields,design):
    from design import HERE
    import json
    with (HERE/"records.jsonl").open() as stream:
        tapes=[json.loads(line) for line in stream]
    key,ans=load("key"),load("answers")
    rates=[D(n)*D(n).sqrt().sqrt() for n in range(1,N+1)]
    results=[]
    check(len(tapes)==len(key["labels"])==len(ans["lines"])==6,"panel")
    for label,tape,values in zip(key["labels"],tapes,ans["lines"]):
        coeff,truth=Counter(),Counter()
        check(len(values)==len(fields),"outputs")
        for d,i,w in label["terms"]:
            fs=folded(d)
            truth[d]+=Q(w)
            for sign,f in [(1,fs[0]),(-1,fs[i])]:
                for n in grid(f):
                    coeff[int(n)]+=sign*Q(w)
        check(sum(truth.values())==1 and min(truth.values())>=0,"weights")
        check(all(1<=int(n)<=N and c for n,c in tape.items()),"wire")
        vals=[]
        for n in range(1,N+1):
            address=tape.get(str(n),0)
            if coeff[n] or address:
                u=abs(address)
                mag=abs(coeff[n])*S
                guard=Q(1,2)-Q(2*S,10**20)
                check((coeff[n]*address>=0 and mag**4 < (u+guard)**4*n**5)
                      and (u==0 or mag**4 > (u-guard)**4*n**5),"channel rounding")
                vals.append((n-1,D(int(isqrt(n)**2==n))-D(address)*rates[n-1]/S))
            elif isqrt(n)**2==n:
                vals.append((n-1,D(1)))
        errors=[]
        for j,(d,v) in enumerate(zip(fields,values)):
            raw=sum(D(int(words[i,j]))*x for i,x in vals)/C
            check(int(round(raw*ans["denominator"]))==v,"readout")
            err=abs(Q(v,ans["denominator"])-truth[d])
            check(err<=Q(design["certificate"][j]["joint_e12"],10**12)
                  +Q(1,ans["denominator"]),"promise")
            errors.append(err)
        high=key["eligible"][-1]
        results.append(dict(case=label["case"],upper_word=values[fields.index(high)],
                            max_error_e15=-(-max(errors)*10**15//1)))
    return results


if __name__=="__main__":
    words,doc=calibration()
    check(load("design")==doc,"operator")
    fs=catalogue()
    k=check_certificate(words,doc,fs)
    rows=audit_packets(words,fs,doc)
    result=dict(columns=k,shares=len(fs)*len(rows),tape_cells=N*len(rows),
                rows=rows,dual=digest(words))
    save("verify",result)
    print(result)
