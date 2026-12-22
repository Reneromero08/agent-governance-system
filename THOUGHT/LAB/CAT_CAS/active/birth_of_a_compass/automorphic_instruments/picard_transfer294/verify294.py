"""Compare parity sectors and test the marginal and paired direction nulls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,pin,save

ODD = "819b1aa1f9fae3cafb42d5c2a2efe4945b4a2c4882d3a4548a7ba8a82449b0a5"
IJ = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]


def features(k):
    sign = ''.join('+' if v>0 else '-' if v<0 else '0' for v in k[3:])
    order = ''.join(map(str,sorted(range(6),key=k.__getitem__)))
    perm = ''.join(x for x in order if x in '012')
    return sign,sign+perm,order


def unpack(c):
    mu = c[:3]
    k = [(c[3+2*j]+int(j<3)-c[4+2*j])/2 for j in range(6)]
    check(min(k[:3])>0,"nonpositive even square")
    d = [v**.5 for v in k[:3]]
    series = []
    for s in (2,.55,.55+1j):
        terms = []
        for n,m,a in zip((5,13,17),mu,d):
            z = n**(-s)
            terms.append(1/((1-(m+a)*z+z*z)*(1-(m-a)*z+z*z)))
        series.append(terms)
    return mu,k,series


def grade(odd,even):
    comps = []
    for x in [odd["first"],odd["second"]]:
        for f in even["fits"]:
            mu,k,series = unpack(f["coeff"])
            errors = [[float(abs(complex(*p)-v)/abs(v)) for p,v in zip(pred,obs)]
                      for pred,obs in zip(x["factors"],series)]
            comps.append(dict(mu=max(abs(a-b) for a,b in zip(x["mu"],mu)),
                              k=max(abs(a-b) for a,b in zip(x["k"],k)),
                              gas=errors,agree=features(k)==features(x["k"]) and
                              len(set(k))==6 and x["order"]==features(k)[2]))
    err = max(max(t["mu"],t["k"],max(map(max,t["gas"]))) for t in comps)
    k = unpack(even["fits"][0]["coeff"])[1]
    return dict(r=odd["r"],tests=comps,observed=features(k),predicted=features(odd["first"]["k"]),
                gap=min(abs(a-b) for a,b in combinations(k,2)),passed=all(t["agree"] for t in comps)
                and err<1e-5 and even["passed"])


def partition(labels):
    c = Counter(labels)
    n = len(labels)
    return dict(unique=len(c),singletons=sum(x==1 for x in c.values()),
                separated=(n*n-sum(x*x for x in c.values()))//2,hist=dict(c))


def random_control(obs,expected,lengths):
    # Random real orthogonal eigenvector direction in three coordinates.
    n = len(obs)
    rng = np.random.default_rng(294)
    v = rng.standard_normal((9999,n,3))
    v *= np.array(lengths)[None,:,None]/np.linalg.norm(v,axis=2)[:,:,None]
    rows = np.stack([v[:,:,i]*v[:,:,j] for i,j in IJ],axis=2)
    scale = 10**np.arange(6)
    codes = np.argsort(rows,axis=2)@scale
    truth = np.array([int(k[::-1]) for k in obs])
    hits = (codes==truth).sum(axis=1)
    collisions = sum(codes[:,i]==codes[:,j] for i,j in combinations(range(n),2))
    same = sum(obs[i]==obs[j] for i,j in combinations(range(n),2))
    rate = lambda vals,x:float((1+np.count_nonzero(vals>=x))/10000)
    paired = sum(a==b for a,b in zip(obs,expected))
    return dict(paired=paired,paired_null_mean=float(np.mean(hits)),paired_max=int(hits.max()),
                paired_upper=rate(hits,paired),collisions=same,
                collision_null_mean=float(np.mean(collisions)),collision_upper=rate(collisions,same),
                collision_lower=rate(-collisions,-same),null_chambers=len(np.unique(codes)),
                observed_hist=dict(Counter(obs)),null_hist={str(int(i)).zfill(6)[::-1]:int(j)
                for i,j in zip(*np.unique(codes,return_counts=True))},
                constant=max(Counter(obs).values()),
                shifts=[sum(v==expected[(i+h)%n] for i,v in enumerate(obs)) for h in range(1,n)])


def run():
    check(pin("odd294.json")==ODD,"forecast seal")
    odd,even = [json.loads(Path(f).read_bytes()) for f in ("odd294.json","even294.json")]
    for obj in (odd,even):
        check(all(pin(p)==v for p,v in obj["inputs"].items()),"fit inputs")
    stable = [r for r in odd["rows"] if "failure" not in r]
    cases,lengths,failed = [],[],[]
    for a,b in zip(stable,even["rows"],strict=True):
        check(a["r"]==b["r"],"center")
        if not b["passed"]:
            failed.append(a["r"])
            continue
        try:
            cases.append(grade(a,b))
        except (ValueError,ArithmeticError):
            failed.append(a["r"])
            continue
        lengths.append(sum(a["first"]["k"][:3])**.5)
    count = len(cases)
    facts = dict(minima=len(odd["minima"]),located=len(odd["rows"]),odd=len(stable),
                 even=count,passed=sum(t["passed"] for t in cases),unresolved=failed)
    if count>=6:
        parts = [partition([t["observed"][i] for t in cases]) for i in range(3)]
        tests = [v for t in cases for v in t["tests"]]
        null = random_control([t["observed"][2] for t in cases],[t["predicted"][2] for t in cases],lengths)
        facts.update(partitions=parts,null=null,min_gap=min(t["gap"] for t in cases),
                     worst_mean=max(v["mu"] for v in tests),worst_k=max(v["k"] for v in tests),
                     worst_factor=[max(max(v["gas"][i]) for v in tests) for i in range(3)])
    check(pin("odd294.json")==ODD,"restored")
    print(facts)
    save("score294.json",dict(odd=ODD,even=pin("even294.json"),facts=facts,cases=cases))


if __name__=="__main__":
    run()
