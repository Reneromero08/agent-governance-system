"""Score the fresh signed statistic against the secret and full complex coefficient.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct finite arithmetic from the location of spatial reflection and a selected Euler factor
OFF-FRAME: full Gaussian parent, prime quadratic twists trivial on units, height and prime access
"""
from bearing import *

def grade():
    records=[]
    costs=0
    for l,b,z,v in zip(get("secret"),get("bits"),get("bearing"),get("curves"),strict=True):
        a,d=[unrect(p["coefficient"]) for p in v]
        n=size(l)
        units=n-1
        costs+=units*96
        phase=acb(l[0],-l[1])**8/n**4
        need(not a.contains(0) and not d.contains(0),"zero")
        prod=a*d
        records.append(dict(n=n,hit=l==z,complex=d.overlaps(phase*a.conjugate()),
                   reversed=d.overlaps(phase.conjugate()*a.conjugate()),
                   unrotated=d.overlaps(a.conjugate()),measured=rect(d/a.conjugate()),
                   amplitude=box(abs(a)),sign=b,defect=box(abs(d-phase*a.conjugate())),
                   imaginary=box(prod.imag)))
    return dict(translates=costs,rows=records)

if __name__=="__main__":
    out=grade()
    for k in ["hit","complex","reversed","unrotated"]:
        print(k,sum(r[k] for r in out["rows"]))
    print("translations",out["translates"])
    record("angular",out)
