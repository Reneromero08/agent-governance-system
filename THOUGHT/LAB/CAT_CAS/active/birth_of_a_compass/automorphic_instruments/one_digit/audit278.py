"""Exact independent moment and countermodel audit. No wave generation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit278.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
"""
import json
from fractions import Fraction as F
from pathlib import Path
from statistics import median


def check(test):
    if not test:
        raise ValueError("audit failure")


def defects(points):
    # Raw Hankel determinant computed independently of the power basis.
    total,m,b,c,d = [sum(w*x**k for x,w in points) for k in range(5)]
    v = b-m*m
    check(total==1 and v>0)
    det = b*d-c*c-m*(m*d-b*c)+b*(m*c-b*b)
    return (d-4*m*c+6*m*m*b-3*m**4-v*v)/(v*v),det/v**3


def controls():
    pair = [(F(-1),F(1,4)),(F(1),F(3,4))]
    check(defects(pair)==(F(4,3),0))
    alt = [(F(-3,2),F(2,9)),(F(0),F(5,9)),(F(3,2),F(2,9))]
    check(defects(alt)==(F(5,4),F(5,4)))
    for case in (pair,alt):
        check(defects(case)==defects([(F(4,9)-F(5,17)*x,w) for x,w in case]))
    print("Unequal pair, three-point control and affine transformation passed")


def midpoint(z):
    return sum(z)/2


def feasible(c,z):
    return all(lo<=u<=hi for (lo,hi),u in zip(c,z,strict=True))


def model(c,m,v):
    # E[(m+Y)^j] with a symmetric centered Y. Compare every original
    # coefficient constraint, including all three measured mixed terms.
    h = v*v
    _,_,_,_,a,b,t,l,_,_,_ = map(midpoint,c)
    u,w = (t-m*a)/v,(l-m*b)/v
    def powers(fourth):
        raw2 = m*m+v
        raw3 = m**3+3*m*v
        raw4 = m**4+6*m*m*v+fourth
        return [m,raw2-1,raw3-2*m,raw4-3*raw2+1,a,b,m*a+u*v,
                m*b+w*v,a*b+u*w*v,a*a+u*u*v-1,b*b+w*w*v-1]
    two = powers(h)
    cap = (c[3][1]-two[3])/(h+c[3][1]-two[3])
    check(0<cap<1)
    # At the fourth box's upper endpoint the largest central mass
    # on this symmetric slice is attainable. Side points at
    # +/-sqrt(v/(1-cap)), each with mass (1-cap)/2.
    r2 = v/(1-cap)
    check((1-cap)*r2==v)
    three = powers((1-cap)*r2*r2)
    check(three[3]==c[3][1])
    check(feasible(c[:4],two[:4]) and feasible(c[:4],three[:4]))
    # Under the extra tempered assumption every coordinate lies in
    # [-2,2]. For symmetric satellites this gives an exact ceiling
    # along this particular midpoint line. Truncate the witness, not
    # the upper bound on general (possibly non-collinear) laws.
    means = (m,a,b)
    slopes = (1,u,w)
    need_room = [(2-abs(t))**2 for t in means]
    check(all(abs(t)<2 for t in means))
    bounded = min([cap]+[1-s*s*v/t for s,t in zip(slopes,need_room,strict=True)])
    check(bounded>0)
    width = v/(1-bounded)
    check(all(s*s*width<=t for s,t in zip(slopes,need_room,strict=True)))
    check(feasible(c,powers((1-bounded)*width**2)))
    if bounded>=F(1,100):
        check(feasible(c,powers(v*v*F(100,99))))
    return cap,feasible(c,two) and feasible(c,three),bounded,need_room[0]>=F(9,4)*v


def main():
    controls()
    score = json.loads(Path("score278.json").read_bytes())
    data = []
    for i in range(3):
        data.extend(json.loads(Path(f"powers278_{i}.json").read_bytes())["rows"])
    data.sort(key=lambda r:r["id"])
    check(len(data)==76)
    joint,cap,upper,rms,bounded = [],[],[],[],[]
    rival_support,excluded,possible = [],[],[]
    S = score["scale"]
    for row,res in zip(data,score["rows"],strict=True):
        i = row["id"]
        check(i==res["id"])
        c = [[F(x,S) for x in pair] for pair in row["coeff"]]
        u = F(res["D"][1],S)
        check(u>=0)
        # Cantelli for Y=1-Z^2. On |Z|<=1/4 we have Y>=15/16.
        H = F(res["H"][1],S)
        check(H>=0)
        if 99*H<F(15,16)**2:
            excluded.append(i)
        upper.append((float(u/(1+u)),i))
        if res["joint"]["rms_upper"] is not None:
            rms.append((res["joint"]["rms_upper"]/S,i))
        if res["witness"]:
            m,v,weight,radius = [F(res["witness"][k]) for k in
                                  ("mean","variance","third_mass","radius2")]
            lo,ok,limited,support = model(c,m,v)
            bounded.append((float(limited),i))
            if limited>=F(1,100):
                possible.append(i)
            if support:
                rival_support.append(i)
            check(0<weight<=lo<=u/(1+u) and radius*(1-weight)==v)
            cap.append((float(lo),i))
            if ok:
                joint.append(i)
    print("Two and three atoms fit four boxes",len(cap),"and eleven",len(joint))
    print("No joint midpoint witness",sorted(set(range(76))-set(joint)))
    for k,x in (("central feasible",cap),("central upper",upper),("joint RMS",rms)):
        if x:
            print(k,"min",min(x),"median",median(v for v,_ in x),"max",max(x))
            print("Counts at .01 .05 .10",*[sum(v<=t for v,_ in x) for t in (.01,.05,.10)])
    print("Large central upper bounds",sorted(upper,reverse=True)[:6])
    print("Bounded three-point witnesses",len(bounded),"largest",sorted(bounded,reverse=True)[:6])
    print("Scaled rival fits anchor support at midpoint",len(rival_support))
    print("Feasible at least 1% central mass",sum(x>=.01 for x,i in bounded))
    check(not set(possible).intersection(excluded))
    check(sorted(possible+excluded)==list(range(76)))
    print("Quarter-sigma band, 1% excluded",len(excluded),"compatible",possible)


if __name__=="__main__":
    main()
