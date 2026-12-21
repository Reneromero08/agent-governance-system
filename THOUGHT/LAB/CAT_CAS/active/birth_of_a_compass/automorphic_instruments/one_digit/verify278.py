"""Fourth-order test on outward numerical intervals. No spectral search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify278.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
"""
from fractions import Fraction as F
from pathlib import Path
import json
from flint import arb,ctx
from grade251 import BOXES
from measure278 import SCALE, TARGETS, FILES, box, up
from sample242 import seeds
from peel227 import need, digest, encoded, save, mode

BANK = [f"powers278_{i}.json" for i in range(3)]
PR = (2+1j,3+2j,4+1j)


def index(z):
    return tuple(sorted([abs(int(z.real)),abs(int(z.imag))],reverse=True))


def ball(pair):
    a,b = pair
    need(a<=b,"invalid coefficient box")
    return (arb(a+b)+arb(0,b-a))/(2*SCALE)


def predict(a,b,c):
    v = 1+b-a*a
    need(v>0,"anchor variance unresolved")
    third = a*(1+3*b-2*a*a)
    fourth = b*b-b-1+4*a*a*v
    skew = c-third
    # Pearson lower bound translated back to the fourth prime power.
    minimum = fourth+4*a*skew+skew*skew/v
    return v,third,fourth,skew,minimum


def witness(coeff):
    # Exact marginal feasibility. Midpoints of C_p and C_(p^2)
    # predict both higher powers without consulting their values.
    a,b = [F(l+h,2*SCALE) for l,h in coeff[:2]]
    v,t,f,_,_ = predict(a,b,F(0))
    fit = all(l<SCALE*x<h for (l,h),x in zip(coeff[2:4],[t,f],strict=True))
    if not fit:
        return None
    # A positive symmetric three-point rival with the same first
    # three moments. Move half the available slack in C_(p^4).
    delta = min(v*v/2,(F(coeff[3][1],SCALE)-f)/2)
    w = delta/(v*v+delta)
    r2 = v/(1-w)
    need(0<w<1 and (1-w)*r2==v and (1-w)*r2*r2==v*v+delta,"third atom")
    need(f+delta<F(coeff[3][1],SCALE),"outside fourth")
    return dict(mean=str(a),variance=str(v),third_mass=str(w),radius2=str(r2))


def joint(c,v,H):
    # Centered covariance in the even normalization (K/4).
    a,b,_,_,u,z,t,l,q,h,k = c
    V = [v,1+h-u*u,1+k-z*z]
    cross = [t-a*u,l-a*z,q-u*z]
    f,g,j = cross
    need(all(i>0 for i in V),"zero variance")
    residual = [V[1]-f*f/v,V[2]-g*g/v,j-f*g/v]
    # Necessary rank-one check including signs of the off diagonals.
    # No PSD assumption is silently imposed on the measured intervals.
    pos = all(y.contains(0) for y in residual)
    rho = (residual[0]+residual[1]) / sum(V)
    # X-mu = b Z+e with Var Z=1. For a common positive law
    # E||e||^2/tr(Cov)=rho; E||b Z||^2/tr(Cov)<=1.
    limit = max(0,up(rho))
    rad = max(0,up(H))
    cost = up((arb(limit)/SCALE).sqrt()+(arb(rad)/SCALE).sqrt())
    return dict(compatible=pos,residual=list(map(box,residual)),rho=limit,
                rms_upper=cost if pos and H.contains(0) else None)


def test(row,other,old):
    # Frozen sham changes only the final coefficient. Restore both
    # integer endpoints and verify bytes before reporting any score.
    tape = row["coeff"]
    before = digest(encoded(tape))
    need(old["seed"]==row["seed"],"old seed")
    anchor = [max(a,c*10000)<=min(b,d*10000)
              for (a,b),(c,d) in zip(tape[:2],old["coefficients"][1:3],strict=True)]
    c = list(map(ball,tape))
    a,b,t = c[:3]
    v,third,fourth,skew,minimum = predict(a,b,t)
    symmetric_rival = fourth+5*v*v/4
    result = dict(id=row["id"],old_anchor=all(anchor),variance=box(v),
                  c3_equal=box(third),c4_equal=box(fourth),c4_min=box(minimum))
    word = tape[3]
    shift = [x-y for x,y in zip(other["coeff"][3],word,strict=True)]
    for i in (0,1):
        word[i] += shift[i]
    sham = ball(word)
    result["sham_equal"] = sham.overlaps(fourth)
    result["sham_positive"] = not (sham < minimum)
    for i in (0,1):
        word[i] -= shift[i]
    need(before==digest(encoded(tape)),"restore")
    d = ball(word)
    H = (d-fourth-4*a*skew)/(v*v)
    D = (d-minimum)/(v*v)
    result.update(H=box(H),D=box(D),skew=box(skew),
                  equal=t.overlaps(third) and d.overlaps(fourth) and H.contains(0),
                  any_two=D.contains(0),violates=bool(D<0),
                  rival_excluded=bool(d<symmetric_rival),
                  witness=witness(tape),joint=joint(c,v,H))
    return result


def run():
    ctx.threads,ctx.prec = 1,192
    p,u,z = PR
    need(list(map(index,[p,p**2,p**3,p**4,u,z,p*u,p*z,u*z,u*u,z*z]))
         ==TARGETS,"Gaussian products")
    pins = {k:digest(Path(k).read_bytes()) for k in (*FILES,*BANK,*BOXES,"verify278.py")}
    rows = []
    for name in BANK:
        s = json.loads(Path(name).read_bytes())
        need(s["inputs"]=={k:pins[k] for k in FILES},"changed source")
        need(s["targets"]==list(map(list,TARGETS)) and s["scale"]==SCALE,"schema")
        rows.extend(s["rows"])
    rows.sort(key=lambda r:r["id"])
    need([r["id"] for r in rows]==list(range(76)) and
         [r["seed"] for r in rows]==seeds(),"76 archived levels")
    old = sum((json.loads(Path(k).read_bytes())["rows"] for k in BOXES),[])
    need(len(old)==76,"archive length")
    out = [test(r,rows[(i+1)%76],old[i]) for i,r in enumerate(rows)]
    counts = {k:sum(bool(r[k]) for r in out) for k in
              ("old_anchor","equal","any_two","violates","witness",
               "rival_excluded","sham_equal","sham_positive")}
    counts["rank"] = sum(r["joint"]["compatible"] for r in out)
    counts["equations"] = sum(r["equations"] for r in rows)
    print(counts)
    return dict(inputs=pins,scale=SCALE,counts=counts,rows=out)


if __name__=="__main__":
    write = mode()
    save("score278.json",encoded(run()),write)
