"""Count the prime powers that can reach the distant aliases and exhibit a failing transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

import json
from flint import arb, arb_mat, ctx
from bound228 import A,M,UNIT,abs_matrix,geometry,up
from joint228 import Q,HIGH,P
from peel227 import HERE, digest, encoded, mode, need, save

CUT = 87
TEST = (10000,13370)  # parts per billion of the reported ratio
FAIL = 13450
TARGET = 149


def blocks(j,s):
    """Both sidebands for powers above 2^j. See BOUND228.md for the binomial argument."""
    need(j>0 and s>1,"Invalid tail")
    r = arb(2)**(1-s)
    return 8*r**j/(j*(1-r))


def tail(s):
    need(s in ((9,7),(413,320)) and 7*s[0]>=9*s[1],"Exponent")
    # Distance to the alias lattice 66 Z, first at least 1.4, then 1/3.
    for low,high,d in ((1024,2**85,arb(7)/5),(2**85,2**87,arb(1)/3)):
        need((arb(low)/211).log()>d and A-(arb(high)*211).log()>d
             and A*(d/A).sin_pi()>3*d,"Distance")
    return arb(2)/42**6+14/(arb(2)**24*10**6)+blocks(CUT,arb(s[0])/s[1])


def witness(R,D,cap,sign):
    # Admissible finite product. Every local pair is i,-i, hence all a_p=0.
    # log |L(7/5+it)/L(5/2)| = sum_q log(1+q^-5) - log |1+q^(-14/5-2it)|.
    c = [(arb(q)**(-arb(14)/5),4*arb(q).log()/A) for q in Q[1:]]
    constant = sum((1+arb(q)**-5).log() for q in Q[1:])
    b = arb(FAIL*10-1)/10**10
    y = []
    for j,h in enumerate(sign):
        value = sum((1+v**2+2*v*(w*j).cos_pi()).log() for v,w in c)/2
        y.append([constant-value-(1+h*b).log()])
    linear = R*arb_mat(y)

    def clip(x,u):
        if x<-u:
            return -u
        if x>u:
            return u
        need(abs(x)<u,"Unresolved clip")
        return x

    def power(x,k):
        a,b = arb(2),x
        for _ in range(k-1):
            a,b = b,x*b-a
        return b/k
    v = linear
    for _ in range(5):
        x = [clip(v[i,0],u) for i,u in enumerate(cap)]
        v = linear-D*arb_mat([[power(x[i],k)] for i,k in HIGH])
    error = abs(clip(v[Q.index(TARGET),0],cap[Q.index(TARGET)]))
    return dict(limit_ppb=FAIL,bias_per_1e10=FAIL*10-1,prime=TARGET,
                lower=int((error.lower()*UNIT).floor().unique_fmpz()),upper=up(error))


def run(write):
    ctx.prec = 160
    ctx.threads = 1
    paths = ("tail228.py","bound228.py","bound228.json","joint228.py","PLAN228.md")
    src = {k:digest((HERE/k).read_bytes()) for k in paths}
    old = json.loads((HERE/"bound228.json").read_bytes())
    need(all(src[k]==h for k,h in old["inputs"].items()),"Source")
    cert = old["certificate"]
    need(tuple(cert["coordinates"])==Q[1:] and (A,M)==(66,10),"Coordinates")
    B,R,D,gains = geometry()
    E = arb_mat(len(Q),len(Q))
    rho = [arb(q)**(arb(7)/64) for q in Q]
    cap = [u+1/u for u in rho]
    for l,(j,k) in enumerate(HIGH):
        for i in range(1,len(Q)):
            E[i,j] += abs(D[i,l])*k*rho[j]**(k-1)
    r = Q.index(TARGET)
    sign = [1 if R[r,j]>0 else -1 for j in range(R.ncols())]
    need(all(h*R[r,j]>0 for j,h in enumerate(sign))
         and digest(bytes(x+1 for x in sign))==cert["signs"],"Changed noise row")
    # Reuse outward integers for terms unaffected by the improved argument.
    near = [arb(0)]+[arb(v)/UNIT for v in cert["near"]]
    noise = [arb(0)]+[arb(v)*99999/UNIT for v in cert["noise"]]
    def recalc(s,t):
        far = (abs_matrix(B)*arb_mat([[a*tail(s)] for a in gains])).entries()
        base = [a+b+c*t/(10**9-t) for a,b,c in zip(near,far,noise,strict=True)]
        y = [2*u for u in cap]
        for _ in range(5):
            z = (E*arb_mat([[a] for a in y])).entries()
            y = [(u+v).upper() for u,v in zip(base,z,strict=True)]
        return dict(limit_ppb=t,far=[up(v) for v in far[1:]],
                    radii=[up(v) for v in y[1:len(P)+1]])
    original_s = (9,7)
    actual_s = (413,320)
    rows = [recalc(original_s,TEST[0])]+[recalc(actual_s,t) for t in TEST]
    for case in rows:
        worst = max(case["radii"])
        print(case["limit_ppb"],worst,P[case["radii"].index(worst)],case["far"][r-1])
    bad = witness(R,D,cap,sign)
    print("Witness",bad)
    need(max(rows[-1]["radii"])<3*10**10<bad["lower"],"Noise bracket")
    out = dict(inputs=src,unit="1e-12",primes=P,count_only=rows[0],full=rows[1:],witness=bad)
    save("tail228.json",encoded(out),write)


if __name__=="__main__":
    run(mode())
