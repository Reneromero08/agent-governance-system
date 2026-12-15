"""Bind the two formal line identities, ordered forecasts and adversarial checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify252.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer relative orientation to other split primes from odd magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
import subprocess

from bound235 import pins
from grade252 import BOXES,NEW,replay as regrade,summary
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
from transfer252 import TARGETS,angle,discover
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"split_transfer252"
NAMES = ("lines252","orient252")
IDS = tuple("picard_relative_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = ("depth single mixed connected decode companion conjugate alias obstruction".split(),
        "variation residual secant common nested".split())
SOURCE = ("verify252.py","SplitTransfer.lean","RelativeError.lean","PLAN252.md",
          "transfer252.py","sealed252.json","cosine252.py","grade252.py","grades252.json",
          "precision252.py","precision252.json","audit252.py","audit252.json","policy252.py",
          "policy252.json","refine252.py","refine252.json","delegate252.json","review252.json",
          "theory194.py","verify188.py","dense251.txt","waves251.json","even230.py",
          "curiosity251.py","quiet251.py","grade251.py","sample242.py","peel227.py")+BOXES+NEW


def proofs():
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Use the Lab Lean pin")
    return {name:proof(name,tuple(laws)) for name,laws in
            zip(("SplitTransfer","RelativeError"),LAWS,strict=True)}


def source_check():
    # Exhaust all possible nontrivial norms in the finite disk up to
    # the largest ratio. Products above it can never decrease.
    norms = sorted({a*a+b*b for a in range(2,13) for b in range(1,a)
                    if 5<a*a+b*b<=145})
    need(norms[0]==10,"Unexpected first ratio")
    seen = {}
    def visit(x,start,path):
        seen.setdefault(x,[]).append(path)
        for j in range(start,len(norms)):
            z = x*norms[j]/5
            if z>29:
                break
            visit(z,j,path+(norms[j],))
    visit(F(1),0,())
    need(seen[5]==[(25,)],"Wrong anchor")
    for p in TARGETS:
        need(seen[F(p,5)]==[(p,)] and
             set(seen[p])=={(p*5,),tuple(sorted((25,p)))},"Log collision")
    return len(seen)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        c = r.lean_certification
        need(r.accepted and c["scope"]=="equation_witness" and
             c["point_status"]==c["status"]=="lean_kernel_verified","Scope")
    rows = {}
    for n in (24,64):
        for p,z in TARGETS.items():
            c,s = angle((2,1),n)
            d,e = angle(z,n)
            h,k,l = discover(p,n)
            need((h,k,l)==(e/s,d,-c*e/s),"Fit disagrees with angular identity")
            # A rational test off the integer fitting grid.
            a,b,u,v = F(3,2),F(-1,2),F(-4,7),F(11,9)
            x,y = a-b,u-v
            f = y*e/(x*s)
            direct = ((a*u-b*v)*(s*d+c*e)+(a*v-b*u)*(s*d-c*e))/(x*s)
            g = direct-2*c*(a+b)*f
            src = dict(relative_line=str(f),mixed_line=str(g),anchor_sum=str(a+b),
                       anchor_gap=str(x),anchor_cos=str(c),target_cos=str(d),sine_ratio=str(h))
            mid = dict(target_total=str(u+v),target_gap=str(y))
            dst = dict(target_forward=str(u),target_reverse=str(v))
            out = pipe.certify_chain(IDS,initial_state=src)
            need(out["certified"] and out["equation_witness_verified"] and
                 out["scope"]=="equation_witness" and not out["opaque_laws"] and
                 not out["unresolved_conditions"] and not out["receipt_errors"],
                 out.get("reason","Witness"))
            need(out["chain_proof"]["exact_states"]==[src,mid,mid,dst],"Transfer")
            rows[f"{n}.{p}"] = dict(inputs=src,mid=mid,output=dst,
                point=out["point"]["certificate_sha256"],lock=out["bound_certificate_sha256"])
    return rows


def load(name):
    return json.loads((HERE/name).read_bytes())


def replay():
    lines = source_check()
    for name in ("sealed","grades","precision","refine","policy","audit"):
        src = load(name+"252.json")["inputs"]
        need(src==pins(*src),"Changed source for "+name)
    grades = load("grades252.json")
    rows = regrade()
    need(grades["rows"]==rows and grades["summary"]==summary(rows),"Regrading")
    policy = load("policy252.json")["rows"]
    costs = load("audit252.json")["rows"]
    masks = []
    for p in ("17","29"):
        hazard = [j for j,x in enumerate(costs) if x["scores"][p]["stress"]["full"]>30000000000]
        need(hazard==load("precision252.json")["summary"][p]["anchor"],"Attack set")
        masks.extend(hazard)
    order = sorted(range(76),key=lambda i:policy[i]["anchor"])
    need(set(masks)==set(order[:6]),"Archive observation")
    return lines,rows,policy,costs,masks


def seal(replayed,mechanisms,direct,connection):
    lines,rows,policy,costs,masks = replayed
    def issue(i,values,previous=None,**extra):
        tests = tuple(fg.NumericalTestSpec(key,"Replay "+key,lambda x=x:x,y,rel_tol=0)
                      for key,(x,y) in values.items())
        record = fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                                    upstream_receipt_hash=previous)
        cert = record["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Unverified test")
        return record
    def count(tag,label):
        return sum(r[p]["grades"][tag]["state"]==label for r in rows for p in ("17","29"))
    first = issue(0,dict(clean=(count("primary","pass"),152),chains=(len(connection),6),
                          raw_open=(count("primary_noise","open"),17),
                          shifted=(count("shifted","miss"),152)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,ratios=lines,
                  scope="Conditional log identities and a prospective test of new targets on old levels.")
    second = issue(1,dict(failures=(len(masks),11),affected=(len(set(masks)),6),
                           floor=(sum(x["extra"] for x in costs),14),
                           policy=(sum(x["choice"] for x in policy),23),
                           covered=(sum(x["upper"]<=30000000000 for x in policy),76)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Rational transfers. Noise and precision claims are retrospective numerical checks.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=proofs,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("14 conditional lemmas, 6 rational transfers and both receipts verified.")


if __name__=="__main__":
    run(mode())
