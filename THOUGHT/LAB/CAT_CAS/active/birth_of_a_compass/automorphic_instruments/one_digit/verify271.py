"""Verify both observation charges, ambiguous witnesses and controller decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE,need,encoded,mode
from theory194 import proof,find_lean_binary
import formalgen as fg
from formalgen.paired import verify_pair

ROOT=HERE.parent/"precision_limits271"
NAMES=("double271","pair271")
IDS=tuple("primon_"+s for s in NAMES)
FILES=tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS=("doubleFee","pairFee","commonGain","commonObservation","differentAnswer","separate","forcedAnswer")
SOURCE=tuple("""
PLAN271.md trials271.py trials271.json wall271.py wall271.json field271.py field271.json
tight271.py tight271.json arcs271.py arcs271.json returns271.py returns271.json
energy271.py energy271.json shell271.json grade271.py grade271.json compass271.py compass271.json
invariant271.py invariant271.json CompassContrast271.lean verify271.py delegate271.json
wall270.py field270.py posterior260.py posterior260.json truth260.json grade269.json
sample242.py scan239.json levels240.json levels241.json levels242.json
bridge256.py transfer252.py spatial269.py frame257.py peel227.py
levels240.py picard230.py grade254.py bound235.py theory194.py
""".split())


def theorem():
    version=subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassContrast271",LAWS)


def chain(mechanisms):
    pipe=fg.FormalGenPipeline()
    for m in mechanisms:
        r=pipe.register_mechanism(m)
        cert=r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows=[]
    g=load("compass271.json")
    gap=g["comparisons"][g["selected"]]["margin"]
    for x in (1,10**8,g["per"],(gap-1)//4):
        src=dict(per=x)
        mid=dict(both=2*x)
        end=dict(width=4*x)
        need(0<x and end["width"]<gap,"Insufficient separation")
        r=pipe.certify_chain(IDS,initial_state=src)
        need(r["certified"] and r["equation_witness_verified"] and
             r["scope"]=="equation_witness" and not r["opaque_laws"] and
             not r["unresolved_conditions"] and not r["receipt_errors"],"Transfer")
        states=[{k:str(v) for k,v in z.items()} for z in (src,mid,mid,end)]
        need(r["chain_proof"]["exact_states"]==states,"Charges")
        rows.append(dict(arm="selected",initial=src,mid=mid,final=end,gap=gap,
                         point=r["point"]["certificate_sha256"],lock=r["bound_certificate_sha256"]))
    return rows


def replay():
    # The quick check replays selection and grading on pinned wave enclosures.
    # --full additionally rebuilds each enclosure from the rational trials.
    if FULL:
        for k in ("wall271","field271","tight271","energy271","arcs271","returns271"):
            subprocess.run([sys.executable,"-B",k+".py","--check"],cwd=HERE,check=True)
    for k in ("grade271","compass271","invariant271"):
        subprocess.run([sys.executable,"-B",k+".py","--check"],cwd=HERE,check=True)
    return load("grade271.json"),load("compass271.json"),load("invariant271.json")


def seal(replayed,mechanisms,direct,connection):
    g,c,a=replayed
    def issue(i,values,previous=None,**extra):
        tests=tuple(fg.NumericalTestSpec(k,"Replay "+k,lambda x=x:x,y,rel_tol=0)
                    for k,(x,y) in values.items())
        out=fg.certify_mechanism_with_evidence(FILES[i],extra,numerical_tests=tests,
                                               upstream_receipt_hash=previous)
        cert=out["formalgen_certification"]
        need(cert["record_sha256"]==mechanisms[i].sha256() and
             len(cert["numerical_results"])==len(tests) and
             all(t["passed"] and t["actual"]==t["predicted"] for t in cert["numerical_results"]),
             "Unverified test")
        return out
    fixed=g["scores"]["archive_fixed"]
    first=issue(0,dict(direction=(fixed["nominal"]["10"][0],72),
                        size=(fixed["nominal"]["13"][0],39),
                        best=(g["best"],40),budget=(c["per"],12000000000),
                        common=(a["common"],75)),
                sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                proof=direct,scope="Integer inequalities and answer uniqueness. Analytic bounds separate.")
    conf=c["comparisons"][0]["conflicts"]
    pick=c["comparisons"][c["selected"]]
    second=issue(1,dict(transfers=(len(connection),4),corners=(c["replay"]["trials"],128),
                        collisions=(sum(x["common"] is not None for x in conf),2),
                        remaining=(len(pick["conflicts"]),0),margin=(pick["margin"],60173041968),
                        late=(g["scores"]["late"]["noisy"]["both"][0],62),
                        mistakes=(len(c["outside"]["wrong"]),13)),
                 first["receipt"]["receipt_hash"],transfers=connection,
                 scope="Pay the two contrast radii. Each tick represents 1e-12 log units.")
    return first,second


if __name__=="__main__":
    FULL="--full" in sys.argv
    if FULL:
        sys.argv.remove("--full")
    create=mode()
    before=pins(*SOURCE)
    r=verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                  seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Seven Lean lemmas. Two linked receipts. Four exact transfers.")
