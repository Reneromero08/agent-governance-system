"""Bind two ordered numerical checks and the conditional algebra for Study 254.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
import json
import subprocess

from bound235 import pins
from grade254 import BASE,load,check,summary,references
from replay254 import summarize
from peel227 import HERE,need,encoded,mode
from theory194 import find_lean_binary,proof
import formalgen as fg
from formalgen.paired import verify_pair

ROOT = HERE.parent/"precision_limits254"
NAMES = ("gain254","spread254")
IDS = tuple("primon_"+s for s in NAMES)
FILES = tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS = tuple("shift cancel product paired gain spread angular cost blind resolve reuse total fixed split removal same".split())
SOURCE = ("PLAN254.md","observer254.py","collect254.py","prices254.json","sealed254.json",
          "cosine254.py","cosine254_0.json","cosine254_1.json","grade254.py","cube254.py",
          "grades254.json","guard254.py","guard254.json","replay254.py","replay254.json",
          "design254.py","design254.json","minimax254.py","minimax254.json","bounded254.py",
          "bounded254.json","product254.py","product254.json","joint254.py","joint254.json",
          "DualPrice.lean","verify254.py","delegate254.json","dense251.txt","transfer252.py",
          "precision252.py","envelope253.py","coverage253.py","predict253.py","repair253.py",
          "emit253.py","grade252.py","quiet251.py","curiosity251.py","cosine252.py",
          "refine252.py","even230.py","peel227.py","grade230.py","sample242.py",
          "theory194.py","verify188.py")


def theorem():
    v = subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in v,"Lean version")
    return proof("DualPrice",LAWS)


def chain(mechanisms):
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        r = pipe.register_mechanism(m)
        c = r.lean_certification
        need(r.accepted and c["scope"]=="equation_witness" and
             c["point_status"]==c["status"]=="lean_kernel_verified","Scope")
    rows = []
    data = load("bounded254.json")
    for p,tests in data["tests"].items():
        for b,w in tests.items():
            # Lower endpoints on a failure, upper endpoints on a success.
            # The two arithmetic witnesses do not claim to derive signs.
            i = int(w["passes"])
            a,h = (F(w[k][i],data["scale"]) for k in ("noise","nuisance"))
            need((a+h<=F(3,100))==w["passes"],"Direction of rounding")
            src = dict(measured=str(a),prior=str(h))
            mid = dict(radius=str(a+h))
            dst = dict(separation=str(2*(a+h)))
            out = pipe.certify_chain(IDS,initial_state=src)
            need(out["certified"] and out["equation_witness_verified"] and
                 out["scope"]=="equation_witness" and not out["opaque_laws"] and
                 not out["unresolved_conditions"] and not out["receipt_errors"],
                 out.get("reason","Witness"))
            need(out["chain_proof"]["exact_states"]==[src,mid,mid,dst],"Transfer")
            rows.append(dict(p=p,b=b,inputs=src,mid=mid,output=dst,
                             point=out["point"]["certificate_sha256"],
                             lock=out["bound_certificate_sha256"]))
    return rows


def replay():
    for k in ("sealed","grades","design","minimax","bounded","product","guard","replay","joint"):
        check(load(k+"254.json")["inputs"])
    orig,fix = load("grades254.json"),load("replay254.json")
    need([r["ref"] for r in orig["rows"]]==references(),"Reference mutation")
    for key,span in (("summary",slice(None)),("earlier",slice(43)),("later",slice(43,None))):
        need(json.loads(encoded(summary(orig["rows"][span])))==orig[key],"Grade replay")
    need(json.loads(encoded(summarize(fix["rows"])))==fix["summary"],"Repair replay")
    for a,b in zip(orig["rows"],fix["rows"],strict=True):
        need(a["prices"]==b["prices"] and a["id"]==b["id"],"Different budget")
        for pat,trial in b["trials"].items():
            need(all(y[0]==a["trials"][pat][k][0] for k,y in trial.items()),"Repurchase")
        t = b["cost"]
        need(t["lower"]==t["upper"] and t["tiers"][-1]["upper"]<=30000000000 and
             (not t["lower"] or t["tiers"][-2]["witness"]["lower"]>30000000000),"Minimum")
    prices = load("minimax254.json")["rows"]
    need(sorted(map(int,prices))==[13,17,29,37,41,53,61],"Missing split prime")
    need(all(len(set(v["active"]))==151 for v in prices.values()),"Basis size")
    product = load("product254.json")
    w = product["proof"]
    need(len(set(w["active"]))==150 and
         w["lower25"][0]*100>3*product["scale"]>w["upper26"][1]*100,"Bracket")
    union = load("joint254.json")
    need(len(union["rows"])==76 and all(len(r["tests"])==5 for r in union["rows"]),"Joint scope")
    for line in union["rows"]:
        spans = list(line["tests"].values())
        need(all(x["upper"] is not None for x in spans),"Open joint upper")
        lo,hi = (max(x[k] for x in spans) for k in ("lower","upper"))
        need(lo==hi==line["lower"]==line["upper"] and hi<=line["prices"][0],"Joint price")
        need(all(x["safe_error"]<=30000000000 for x in spans),"Joint safety")
        need(not lo or any(x["lower"]==lo and x["prior_failure"]["lower"]>30000000000
                           for x in spans),"Missing joint attack")
    return orig,fix,prices,union


def seal(replayed,mechanisms,direct,connection):
    orig,fix,prices,union = replayed
    def issue(i,values,previous=None,**extra):
        tests = tuple(fg.NumericalTestSpec(k,"Replay "+k,lambda x=x:x,y,rel_tol=0)
                      for k,(x,y) in values.items())
        record = fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                                    upstream_receipt_hash=previous)
        cert = record["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Unverified test")
        return record
    t,z = orig["summary"],fix["summary"]
    first = issue(0,dict(trials=(len(load("prices254.json")["rows"]),380),
                         original_robust=(t["trials"]["random"][BASE]["robust"]["pass"],35),
                         clean_misses=(t["modes"]["full"]["clean"]["miss"],9),
                         revised=(z["all_local"]["switch"]["pass"],76),
                         revised_min=(sum(a["cost"]["upper"] for a in fix["rows"]),8)),
                  sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                  proof=direct,scope="Blind norm-41 failure and subsequent fixed-ticket repair.")
    second = issue(1,dict(transfers=(len(connection),4),
                          free53=(prices["53"]["depth"],19),free61=(prices["61"]["depth"],30),
                          constrained=(len(load("product254.json")["proof"]["active"]),150),
                          joint=(len(union["rows"]),76),
                          joint_depth=(sum(x["upper"] for x in union["rows"]),17)),
                   first["receipt"]["receipt_hash"],transfers=connection,
                   scope="Bounds from interval witnesses in separate controlled models. Lean verifies conditional algebra.")
    return first,second


def run(create):
    before = pins(*SOURCE)
    r = verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                    seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("16 conditional lemmas, four transfers, original failure and controls verified.")


if __name__=="__main__":
    run(mode())
