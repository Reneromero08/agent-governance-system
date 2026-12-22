"""Reconstruct critical samples at signed frequencies and test the weight selector.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from instrument import *
from independent import alternative
from collections import Counter
def select(first,eps):
    j=max(range(7),key=lambda i:abs(first[i]).lower())
    need(abs(first[j])>eps*2700,"peak")
    return j
def decode(first,j,answer,eps,crit):
    possible=[]
    for k in weights:
        if abs(answer-ratio(k,freq[j])*first[j])>2*eps:
            continue
        if k in (12,18):
            # First entry determines the sole amplitude up to disk error.
            scale=crit[k][1][0]/crit[k][0][0]
            if abs(first[1]-scale*first[0])>eps*(1+abs(scale)):
                continue
        possible.append(k)
    return possible
def negative(table,t,forms,k):
    m=k//2
    s=C(m,-t)
    z=C(tau)**s/s.gamma()
    sign=(-1)**m
    return [z*(sum(g[i]*(table[m][i-1]+sign*table[m][i-1].conjugate())
                   for i in range(1,N+1))+box(tail)) for g in forms]
if __name__=="__main__":
    forms=alternative()
    crit={k:[] for k in weights}
    mirror={k:[] for k in weights}
    for t in freq[:7]:
        p=integral_table(t)
        q=integral_table(-t)
        for k in weights:
            # Remove column scaling on positives to match negatives.
            crit[k].append([x/j**(k//2) for j,x in enumerate(evaluate(k,0,t,p,forms[k]),1)])
            mirror[k].append(negative(q,t,forms[k],k))
    counts=Counter()
    for k in weights:
        d=len(forms[k])
        for r in range(d):
            v=M([[C(int(i==r),int((i+1)%d==r))] for i in range(d)])
            a=M(crit[k])*v
            b=M(mirror[k])*v
            for j,t in enumerate(freq[:7]):
                need((b[j,0]-ratio(k,t)*a[j,0]).contains(0),"signed value")
            size=max(abs(x[0]).upper() for x in a.tolist())
            eps=R("0.00035")
            def reply(x,i):
                return x/size+eps*C(3*(-1)**i,4*(-1)**(i//2))/6
            first=[reply(a[i,0],i) for i in range(7)]
            j=select(first,eps)
            result=decode(first,j,reply(b[j,0],j+7),eps,crit)
            need(result==[k],"decision")
            counts[str(freq[j])]+=1
    ratios=[abs(crit[k][5 if k==12 else 6][0]/crit[k][1][0]) for k in (12,18)]
    need(all(x>1.7 for x in ratios),"resonant peak")
    out=dict(identified=sum(counts.values()),frequencies=dict(counts),
             stronger_than_t4=[fmt(x) for x in ratios])
    print(out)
    save("mirror",out)
