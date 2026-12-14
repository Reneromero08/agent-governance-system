"""Synthesize a measurement plan for a single harmonic and keep rivals in the null space.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding
"""
from itertools import count
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"learning_the_hidden_sources"))
from apparatus import check,digest,parcel,open_record
from ledger import pack

WALL = ROOT.parents[2]/"c_wall_0_dihedral"/"wall0_split228_phase_bridge.py"
BASE = "87a96227e8837c2a3cb95b838b163392ddba1ffacf37e9947f978435a027e321"
KIND = "compass.one_sine.v1"


def signed_response(q,k):
    # On the q-grid twice the mean of sin(x) sin(kx) is the
    # difference of these two zero-frequency contributions.
    return int((k-1)%q==0)-int((k+1)%q==0)


def sites(q):
    return [j for j in range(q) if 2*j%q]


def synthesize(m):
    # No prescribed safe grid size. Inspect all grids that might
    # improve the current bill. At most two weights vanish per grid.
    failures = []
    best = None
    for q in count(2):
        if best is not None and q-2>=best[0]:
            break
        bad = next((k for k in range(1,m+1) if signed_response(q,k)!=int(k==1)),None)
        if bad is not None:
            failures.append([q,bad,signed_response(q,bad)])
            continue
        loc = sites(q)
        proposal = (len(loc),q,loc)
        if best is None or proposal<best:
            best = proposal
    cost,q,loc = best
    # On even grids the Nyquist sine vanishes. On odd grids the
    # Dirichlet kernel vanishes at all sites except the omitted origin.
    if q%2==0:
        invisible = dict(kind="sine",frequencies=[q//2])
    else:
        invisible = dict(kind="dirichlet",frequencies=list(range((q-1)//2+1)))
    return dict(m=m,q=q,cost=cost,sites=loc,rejected=failures,rival=invisible)


def collection():
    check(digest(WALL.read_bytes())==BASE,"Wall source changed")
    plans = [synthesize(m) for m in range(1,129)]
    # Store both exact closures without assuming them for the search.
    return dict(wall=BASE,frame="unfolded",plans=plans,
                query="sign of first sine",fixed_sites=["-pi/2","pi/2"],
                folded_pair=["theta","-theta"],multiplication="commutative",
                source={name:digest((ROOT/name).read_bytes()) for name in
                        ("one_sign.py","PROTOCOL.md","OneSign.lean")})


def keep(name,mode,raw):
    check(mode in ("record","check"),"Use record or check")
    f = ROOT/name
    if mode=="record" and not f.exists():
        with f.open("xb") as stream:
            stream.write(raw)
    check(f.read_bytes()==raw,"Record differs")
    print(name,digest(raw),len(raw),flush=True)
    return digest(raw)


def stored():
    data = collection()
    return parcel(KIND,data,"seek_sign_and_keep_rivals")


def reopen(pin):
    raw = (ROOT/"designs.holo").read_bytes()
    data = open_record(raw,pin,KIND)
    check(stored()==raw,"Unrestored design")
    return data


if __name__=="__main__":
    pin = keep("designs.holo",sys.argv[1],stored())
    print("First plans",[(r["m"],r["cost"],r["q"]) for r in reopen(pin)["plans"][:6]])
