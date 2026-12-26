"""Evaluate the noiseless sampled filter analytically, including all aliases.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: fixed Gaussian window, arithmetic forms and sealed weights.
VERIFICATION INPUTS: none. The key never enters the reader.
"""
from design import N,S,FIELDS,load,save,check
from window import R,BIAS,SIG,budgets
from bank import prime,forms,count,mass
from fractions import Fraction as Q
from functools import lru_cache
from random import Random


@lru_cache(None)
def packet(d,i):
    fs=forms(d)
    check(sum(map(mass,fs))%2==1 and fs[1][0]==2,"nonreal first packet")
    out={}
    for n in range(1,N+1):
        a=count(fs[0],n)-count(fs[i],n)
        if a:
            out[n]=a
    return out


def signals():
    eligible=[d for d in FIELDS if d>65536 and d%8==7 and prime(d)]
    a,b=eligible[0],eligible[-1]
    check(len(eligible)>=3 and a!=b,"distinct fields")
    low,high=packet(a,1),packet(b,1)
    first=next(n for n in range(1,N+1) if low.get(n)!=high.get(n))
    check(first>8191 and low!=packet(a,-1),"prefix")
    cases=[("lower",[(a,1,Q(1))]),("upper",[(b,1,Q(1))]),
           ("half",[(a,1,Q(1,2)),(b,1,Q(1,2))]),
           ("tiny",[(a,1,Q(4095,4096)),(b,1,Q(1,4096))]),
           ("same",[(a,1,Q(1,2)),(a,-1,Q(1,2))]),
           ("all",[(d,1,Q(1,len(eligible))) for d in eligible])]
    Random(150125).shuffle(cases)
    return dict(eligible=eligible,first=first,first_values=[low.get(first,0),high.get(first,0)],
                labels=[dict(case=case,terms=[[d,i,str(w)] for d,i,w in parts])
                        for case,parts in cases])


def release(key):
    # z_n is the actual finite Gaussian sum, rounded at 44 fractional
    # bits. Prove its word without materializing all 64,885,921 heights.
    check(budgets()==load("window") and BIAS*S<R(1)/2,"filter")
    output=[]
    for entry in key["labels"]:
        coeff={}
        for d,i,w in entry["terms"]:
            for n,a in packet(d,i).items():
                coeff[n]=coeff.get(n,Q(0))+Q(w)*a
        tape={}
        for n,a in coeff.items():
            value=R(a.numerator)/a.denominator*R(n)**(-SIG)
            word=((value+R(0,BIAS))*S+R(1)/2).floor().unique_fmpz()
            check(word is not None,"rounding threshold "+str(n))
            if word:
                tape[str(n)]=int(word)
        output.append(tape)
    return output


if __name__=="__main__":
    key=signals()
    raw=release(key)
    from design import HERE
    from hashlib import sha256
    import json,sys
    names=["PLAN.md","source.py","design.py","window.py","window.json",
           "../conductor/bank.py","../mass/schedule.json"]
    sources={name:sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    data=b"".join((json.dumps(t,sort_keys=True,separators=(",",":"))+"\n").encode() for t in raw)
    target=HERE/"records.jsonl"
    if sys.argv[1:]==["--record"]:
        with target.open("xb") as f:
            f.write(data)
    check(target.read_bytes()==data,"anonymous channels")
    save("tape",dict(sources=sources,records=sha256(data).hexdigest(),count=len(raw)))
    save("key",key)
    print(len(raw),"anonymous tapes with",sum(map(len,raw)),"nonzero words")
