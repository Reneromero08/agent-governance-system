"""Enclose the first individual reversal and test the population peaks over a continuum of biases.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh crossover228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import json
from flint import arb, arb_mat, ctx

from audit227 import weights, power, response
from joint228 import PACKETS
from peel227 import PACKETS as OLD
from peel227 import HERE, P, SCALE, encoded, digest, save, need, mode

INDEX = P.index(127)
Q = (2,3,5,7,127)
K = 128


def moments():
    w = weights(80)
    cols = []
    for name in OLD+PACKETS:
        nums = (HERE/name).read_text().splitlines()
        cols.append([arb(int(x))/SCALE for x in nums])
    rows = []
    for q in Q:
        f = 2*arb(q).log()/132
        rows.append([2*power(q)*v*(f*j).cos_pi() for j,v in enumerate(w)])
    sign = [1 if z>0 else -1 for z in rows[-1]]
    need(all(a*b>0 for a,b in zip(rows[-1],sign)),"Cosine sign")
    moments = arb_mat(rows)*arb_mat(cols+[sign,[1]*len(w)]).transpose()
    return [[moments[i,j] for i in range(len(Q))] for j in range(len(cols)+2)]


def kernel():
    h = []
    tail = arb(0)
    for q in Q[:4]:
        def gain(k):
            x,y = k*arb(q).log(),arb(127).log()
            return power(127)*(response(x-y,80)+response(x+y,80))/(k*power(q)**k)
        h.append([gain(k) for k in range(2,K+1)])
        z = arb(7)/5/power(q)
        tail += 4*power(127)*z**(K+1)/((K+1)*(1-z))
    need(tail<arb("1e-31"),"Tail")
    return h,arb(0,tail)


def thresholds(x,target,signed,const,terms):
    limit = arb(1)/100000
    bound = [(abs(s)+limit*abs(c))/(1-limit**2) for s,c in zip(signed,const,strict=True)]
    # The local roots have modulus at most 1.4 for |x| <= 2.1.
    need(all(abs(a)+limit*d<arb(21)/10 for a,d in zip(x[:4],bound[:4],strict=True)),"Roots")
    lip = 2*power(127)*sum(bound[i]/power(q)*((1-arb(7)/5/power(q))**-2-1)
                            for i,q in enumerate(Q[:4]))
    slope = signed[-1]-limit*abs(const[-1])
    need(2*slope>lip and slope>0,"No monotone midpoint")
    def pair(b):
        y = [a-s*b.atanh()-c*(1-b*b).log()/2 for a,s,c in zip(x,signed,const,strict=True)]
        v = terms[1]
        for co,h in zip(y[:4],terms[0],strict=True):
            f,g = arb(2),co
            for z in h:
                f,g = g,co*g-f
                v += z*g
        return y[-1]-target,v
    raw,c = pair(arb(0))
    corrected = raw-c
    need(abs(c)>lip*limit and abs(raw)>abs(corrected),"Correction sign or clean outcome")
    sign = 1 if c>0 else -1
    def delta(m):
        e,d = pair(arb(m)*sign/10**13)
        return sign*(2*e-d)
    lo,hi = 0,10**8
    need(delta(lo)>0 and delta(hi)<0,"No unique reversal")
    while hi-lo>1:
        mid = (lo+hi)//2
        test = delta(mid)
        need(abs(test)>0,"Unresolved crossover")
        if test>0:
            lo = mid
        else:
            hi = mid
    return dict(sign=sign,lower=lo,upper=hi,unit_ppm="1e-7",
                raw=float(raw),corrected=float(corrected),lip_upper=float(lip.upper())),(
                raw,abs(corrected)+lip*limit)


def run(write):
    ctx.prec = 176
    ctx.threads = 1
    src = {f:digest((HERE/f).read_bytes()) for f in ("crossover228.py","audit227.py",
            "references227.json","hecke228.json","joint228.py","peel227.py",*PACKETS,*OLD)}
    old = json.loads((HERE/"references227.json").read_bytes())["rows"]
    new = json.loads((HERE/"hecke228.json").read_bytes())
    terms = kernel()
    data = moments()
    sets = {}
    for group,files,j0 in (("prior",OLD,0),("new",PACKETS,len(OLD))):
        vals = {}
        comparisons = []
        for j,name in enumerate(files):
            if group=="prior":
                row = old[name]
                target = arb(row["fine"][INDEX])+arb(0,"1e-18")
                key = row["index"]
            else:
                row = new["rows"][j]
                target = arb(row["values"][INDEX],row["radius"])/new["scale"]
                key = (11,13,14,16,17)[j]
            vals[key],v = thresholds(data[j0+j],target,*data[-2:],terms)
            comparisons.append(v)
        # For a given common shift use whichever clean endpoint shares its sign.
        small = max(y.upper() for _,y in comparisons)
        margin = min(max((sign*x).lower() for x,_ in comparisons) for sign in (1,-1))-small
        need(margin>0,"A signed population gain may fail")
        sets[group] = dict(by_id=vals,margin_units_1e12=int((margin*10**12).floor().unique_fmpz()))
        print(group,{i:(r["sign"],r["lower"]/1e7) for i,r in vals.items()},margin.str(6))
    save("crossover228.json",encoded(dict(inputs=src,groups=sets)),write)


if __name__=="__main__":
    run(mode())
