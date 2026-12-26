"""Public association of distant split primes with two folded forms.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from math import isqrt
import sys
from base26 import HERE,need,save,pin
sys.path.insert(0,str(HERE.parent/"companion"))
from derive import possible,directions


def prime(p):
    return p>1 and all(p%i for i in range(2,isqrt(p)+1))


def selected(start):
    tested=0
    for d in range(start+7,start+1024,8):
        if not prime(d):
            continue
        tested+=1
        fs=possible(d)
        n=len(fs)-1
        if not 12<=n<=32:
            continue
        seq=fs[:1]
        while len(seq)<=n:
            later=set(directions(seq[-1])[0])-set(seq)
            if len(later)!=1:
                break
            seq.append(later.pop())
        if sorted(seq)==fs:
            need(seq[1]==(2,1,(d+1)//8),"2")
            return d,seq,tested
    raise ValueError("no field")


def represented(f,p):
    a,b,c=f
    # Count no shells. Solve for one positive representation, if any.
    d=4*a*c-b*b
    for y in range(isqrt(4*a*p//d)+1):
        v=4*a*p-d*y*y
        k=isqrt(v)
        if k*k==v:
            for t in (k,-k):
                x,rem=divmod(t-b*y,2*a)
                if rem==0:
                    need(a*x*x+b*x*y+c*y*y==p,"route")
                    return [p,x,y]


def build(start):
    d,seq,tested=selected(start)
    answers=[[],[]]
    calls=tried=0
    for p in range(2000001,2100000,2):
        tried+=1
        if not prime(p):
            continue
        for i,out in enumerate(answers):
            if len(out)<4:
                hit=represented(seq[i+1],p)
                calls+=1
                if hit:
                    out.append(hit)
        if all(len(x)==4 for x in answers):
            break
    need(all(len(x)==4 for x in answers),"missing route")
    return dict(d=d,forms=seq[1:3],tickets=answers,tests=calls,odd_candidates=tried,prime_fields=tested)


if __name__=="__main__":
    routes=[build(s) for s in (4096,6144)]
    save("routes",dict(panels=routes,protocol=pin("PLAN.md"),selector=pin("routes26.py")))
    for r in routes:
        print(r["d"],r["tests"],[[p for p,*_ in group] for group in r["tickets"]])
