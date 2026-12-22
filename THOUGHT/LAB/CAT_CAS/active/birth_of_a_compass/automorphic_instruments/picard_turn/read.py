"""Screen the angular frequency with paired gas values only.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from shared import *
from itertools import combinations
guard(["right"],"read")
gas=load("right")
def logpair(x,y):
    z=(decode(x)/decode(y)).log()
    a=2*R(gas["log_tail"])
    need(abs(z.imag)+a<pi and abs(z)>a,"unwrap")
    return z.arg(),(a/abs(z)).asin()+R(".23")
def allowed(readings,ix,sgn):
    pairs=[(freq[j]-freq[i],readings[j][0]-readings[i][0],
            readings[i][1]+readings[j][1]) for i,j in combinations(ix,2)]
    def close(t):
        # Distance to 2 pi Z via a circular chord. No winding input.
        return not abs((t/2).sin())>bound
    out=[]
    for q in range(2,485):
        f=R(q).log()/2
        for gap,d,e in pairs:
            bound=(e/2).sin()
            if not close(d+sgn*gap*f):
                break
        else:
            out.append(q)
    return out
def solve(h):
    observations=[logpair(x,y) for x,y in zip(gas["product"][str(h)],
                                               gas["product"][str(-h)],strict=True)]
    results={s:allowed(observations,ix,sign) for s,ix,sign in
             [("low",range(2),1),("high",range(2,7),1),("whole",range(7),1),("reverse",range(7),-1)]}
    print(h,[(s,len(v),v[:10]) for s,v in results.items()])
    return results
save("read",dict(orders={str(h):solve(h) for h in hs+[-i for i in hs]}))
