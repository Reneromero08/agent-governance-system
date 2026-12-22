"""Check all native cosine coefficients and the isotropic order probabilities.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh audit294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
from collections import Counter
from itertools import combinations
from math import comb,prod,factorial,pi,sqrt
from pathlib import Path
import json
import sys

from scipy.integrate import quad

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import pin,save,check


def direction_null(n,observed):
    # x=a/b, y=c/b. Integrate y from 1/x to infinity for ac>b^2.
    p = 12/pi*quad(lambda x:(1-1/sqrt(1+x*x+x**4))/(1+x*x),0,1,epsabs=1e-13)[0]
    probs = [1/24]*12+[p/24]*12+[(1-p)/24]*12
    check(abs(sum(probs)-1)<1e-12,"probabilities")
    # Sum multinomial weights over occupancies up to the observed collision count.
    states = {(0,0):1.}
    for prob in probs:
        nxt = Counter()
        for (used,ties),v in states.items():
            for k in range(n-used+1):
                t = ties+comb(k,2)
                if t>observed:
                    break
                nxt[used+k,t] += v*comb(used+k,k)*prob**k
        states = nxt
    return dict(above=p,expected=comb(n,2)*sum(q*q for q in probs),
                lower=sum(v for (m,c),v in states.items() if m==n))


def run():
    inputs = ["odd294.json","even294.json","score294.json"]
    odd,even,score = [json.loads(Path(p).read_bytes()) for p in inputs]
    check(score["odd"]==pin(inputs[0]) and score["even"]==pin(inputs[1]),"bindings")
    check(all(c["passed"] for c in score["cases"]),"failed case")
    primes = [2+1j,3+2j,4+1j]
    pairs = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]
    def address(z):
        return sorted([abs(int(z.real)),abs(int(z.imag))],reverse=True)
    checks = []
    for o,e,c in zip(odd["rows"],even["rows"],score["cases"],strict=True):
        check(o["r"]==e["r"]==c["r"],"centers")
        err = []
        for side in ("first","second"):
            y = o[side]
            # No prime squares or cubes needed for the order alone.
            dots = [y["prime"][i]*y["prime"][j] for i,j in pairs]
            check(''.join(map(str,sorted(range(6),key=dots.__getitem__)))==c["observed"][2],"odd order")
            m = y["mu"]
            for f in e["fits"]:
                def C(z):
                    return f["coeff"][even["modes"].index(address(z))]
                delta = []
                for i,j in pairs:
                    a,b = primes[i],primes[j]
                    delta.extend([C(a*b)-(m[i]*m[j]+y["k"][len(delta)//2]-int(i==j)),
                                  C(a*b.conjugate())-(m[i]*m[j]-y["k"][len(delta)//2])])
                err.append(max(map(abs,delta)))
        checks.append(max(err))
    seq = [c["observed"] for c in score["cases"]]
    hist = Counter(t[2] for t in seq)
    tied = [(i,j) for i,j in combinations(range(len(seq)),2) if seq[i][2]==seq[j][2]]
    bend = [(i,j) for i,j in combinations(range(len(seq)),2)
            if seq[i][1]==seq[j][1] and seq[i][2]!=seq[j][2]]
    null = direction_null(len(seq),len(tied))
    print(null,"worst raw",max(checks),"ties",tied,"bend",bend)
    save("audit294.json",dict(inputs={f:pin(f) for f in inputs},ties=tied,bend=bend,
          raw_errors=checks,isotropic=null,
          paired_permutation=[prod(factorial(x) for x in hist.values()),factorial(len(seq))]))


if __name__=="__main__":
    run()
