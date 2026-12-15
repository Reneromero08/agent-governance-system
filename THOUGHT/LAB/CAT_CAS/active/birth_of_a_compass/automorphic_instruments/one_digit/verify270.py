"""Replay the analytic checks and certify the two integer noise charges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE,need,encoded,mode
from theory194 import proof,find_lean_binary
import formalgen as fg
from formalgen.paired import verify_pair

ROOT=HERE.parent/"precision_limits270"
NAMES=("double270","strict270")
IDS=tuple("primon_"+s for s in NAMES)
FILES=tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS=("doubleFee","strictFee","neutral","stableSide","window","incompatible")
SOURCE=tuple("""
PLAN270.md trial270.py trial270.json wall270.py wall270.json field270.py field270.json
simple270.py simple270.json read270.py read270.json CompassContrast270.lean verify270.py
sample242.py scan239.json levels240.json levels241.json levels242.json
bridge256.py transfer252.py spatial269.py frame257.py peel227.py
levels240.py picard230.py grade254.py bound235.py theory194.py
""".split())


def theorem():
    version=subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassContrast270",LAWS)


def chain(mechanisms):
    pipe=fg.FormalGenPipeline()
    for m in mechanisms:
        r=pipe.register_mechanism(m)
        cert=r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows=[]
    g=load("read270.json")
    for name in ("least_sign","least_size"):
        gap=g[name]
        for x in (1,g["per_log"]):
            src=dict(per=x)
            mid=dict(both=2*x)
            end=dict(guard=2*x+1)
            need(x>0 and end["guard"]<=gap,"Guard exceeds gap")
            r=pipe.certify_chain(IDS,initial_state=src)
            need(r["certified"] and r["equation_witness_verified"] and
                 r["scope"]=="equation_witness" and not r["opaque_laws"] and
                 not r["unresolved_conditions"] and not r["receipt_errors"],"Transfer")
            states=[{k:str(v) for k,v in z.items()} for z in (src,mid,mid,end)]
            need(r["chain_proof"]["exact_states"]==states,"Charges")
            rows.append(dict(arm=name,initial=src,mid=mid,final=end,gap=gap,
                             point=r["point"]["certificate_sha256"],lock=r["bound_certificate_sha256"]))
    return rows


def replay():
    stages=("wall270","field270","simple270","read270")
    for stem in stages:
        subprocess.run([sys.executable,"-B",stem+".py","--check"],cwd=HERE,check=True)
    return tuple(load(s+".json") for s in stages)


def seal(replayed,mechanisms,direct,connection):
    w,d,s,g=replayed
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
    first=issue(0,dict(levels=(len(d["rows"]),4),per=(g["per_log"],1200),
                       existence=(sum(x["inside"] for x in w["rows"]),4),
                       separation=(min(x["separation"] for x in s["rows"]),9502),
                       simple=(sum(x["simple"] for x in s["rows"]),4),
                       damage=(sum(x["damaged_rejected"] for x in w["rows"]),4)),
                sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                proof=direct,scope="Integer inequalities. The spectral argument is written separately.")
    second=issue(1,dict(transfers=(len(connection),4),corners=(g["tests"],96),
                        onebit=(g["one_bit_recover_both"],0),split=(g["threshold"],13073),
                        leastsign=(g["least_sign"],6780),leastsize=(g["least_size"],2402)),
                 first["receipt"]["receipt_hash"],transfers=connection,
                 scope="Strict gap in units of 1e-5. Wave enclosures replayed in Python.")
    return first,second


if __name__=="__main__":
    create=mode()
    before=pins(*SOURCE)
    r=verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                  seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Six Lean lemmas. Two linked receipts. Four exact transfers.")
