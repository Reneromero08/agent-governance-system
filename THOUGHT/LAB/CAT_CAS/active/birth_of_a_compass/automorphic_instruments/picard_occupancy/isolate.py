"""Check simplicity across the tight window using Study 301 duals.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error isolate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Dirichlet spectral inclusion at the first frozen Study 301 location
OFF-FRAME: one existence proof, no search, optimization or new training data
"""
import hashlib
import json
from pathlib import Path
import sys

from verify import Fraction, arb, ball, ctx, initial, require, PIN

T = Path("../picard_tail301")
sys.path.insert(0, str(T.resolve()))
import proof301 as p


def lower(r):
    # Center anchor, slabs [1,2], [2,3], [3,4]. Ignore every other mode.
    def flux(y):
        q, f, g = initial(5, r, y)
        return ((y*g)**2+(r*r-(q*y)**2)*f*f)/2
    q2 = 20*arb.pi()**2
    return sum((flux(y)-flux(y+1))/(16*q2*(y+1)**2) for y in (1,2,3)).sqrt()


def isolate():
    ctx.prec, ctx.threads = 512, 1
    centers = (T/"centers301.json").read_bytes()
    require(hashlib.sha256(centers).hexdigest() == PIN, "centers")
    center = json.loads(centers)[0]
    archived = json.loads((T/"proof301.json").read_bytes())
    require(hashlib.sha256((T/"proof301.py").read_bytes()).hexdigest()
            == archived["inputs"]["proof301.py"], "301 producer drift")
    inputs, panels, der, fees, shell, pair = p.geometry()
    A, anchor = p.equations(center, inputs, panels)
    weights = p.proposal(A)
    duals = p.dual_fees(A, weights, der, pair)
    primary = p.close(duals, fees, shell, 10)
    row = archived["rows"][0]
    require(row["center"] == center and row["projection"] == anchor and
            primary == row["bounds"][0] and primary["power"] == 10 and
            primary["supBound"] <= 334 and primary["feedback"] < p.Q, "301 replay")
    # Subtract the template from the exact integer majorant. No cancellation
    # of upper bounds: remove precisely the sum of fees * |p_i|, rounded down.
    template = sum(c*abs(v) for c,v in zip(fees,duals[0],strict=True))//(p.Q*p.W)
    excess = primary["mass"] - template
    require(excess >= 0, "price accounting")
    # Bound |y f d_r K*| uniformly from the shifted contour.
    alpha = arb(6)/100
    y0 = 1/arb(2).sqrt()
    v = 2*arb.pi()*arb(5).sqrt()*y0*alpha.sin()
    derivative = 2*y0*(66*alpha-v).exp()*(alpha*(arb.pi()/(2*v)).sqrt()+1/v)
    require(v > arb(1)/2 and derivative < 85, "uniform derivative")
    scale = p.Q
    motion = 85*334*sum(p.CAP[:p.L])*(scale//10**10)
    radius = excess+334*primary["feedback"]+motion
    norm = lower(ball(Fraction(center)))
    require(norm > arb(58)/1000 and 85*1000 < 10**10, "anchor norm")
    require(0 <= radius < 6*scale//100 and 60**2 < 4*57**2, "orthogonal pair possible")
    return dict(center=center, power=10, scale=scale, excess=excess,
                tail_and_feedback=334*primary["feedback"], motion=motion,
                sup_radius=radius, anchor_norm_floor=57*scale//1000,
                ratios=primary["ratios"], multiplicity_upper=1)


if __name__ == "__main__":
    require(sys.argv[1:] in ([],["--check"]), "usage [--check]")
    result = isolate()
    print(json.dumps(result, indent=1))
    if sys.argv[1:]:
        require(result == json.loads(Path("isolation.json").read_bytes()), "result drift")
