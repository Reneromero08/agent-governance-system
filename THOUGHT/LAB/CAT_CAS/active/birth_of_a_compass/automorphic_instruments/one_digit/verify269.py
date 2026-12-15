"""Check the spatial disks, common gain subtraction and two linked error charges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state
"""
import subprocess
import sys
from bound235 import pins
from grade254 import load
from peel227 import HERE,need,encoded,mode
from theory194 import proof,find_lean_binary
import formalgen as fg
from formalgen.paired import verify_pair

ROOT=HERE.parent/"precision_limits269"
NAMES=("double269","strict269")
IDS=tuple("primon_"+s for s in NAMES)
FILES=tuple(ROOT/(i+".mechanism.json") for i in IDS)
LAWS=("doubleFee","strictFee","oneSite","neutral","incompatible","allExcluded")
SOURCE=tuple("""
PLAN269.md pair269.py pair269.json spatial269.py disks269.py disks269.json
grade269.py grade269.json CompassContrast269.lean verify269.py delegate269.json
off267.json aim267.json judge267.json truth260.json posterior260.json posterior260.py
sample242.py scan239.json levels240.json levels241.json levels242.json
bridge256.py transfer252.py thin256.py atlas256.py frame257.py peel227.py
observer258.py thin258.py limits257.py grade254.py bound235.py
""".split())


def theorem():
    version=subprocess.check_output([find_lean_binary(),"--version"],text=True)
    need("version 4.35.0," in version,"Lean toolchain")
    return proof("CompassContrast269",LAWS)


def chain(mechanisms):
    pipe=fg.FormalGenPipeline()
    for m in mechanisms:
        r=pipe.register_mechanism(m)
        cert=r.lean_certification
        need(r.accepted and cert["scope"]=="equation_witness" and
             cert["point_status"]==cert["status"]=="lean_kernel_verified",str(cert)[:650])
    rows=[]
    g=load("grade269.json")
    for name in ("finite","infinite"):
        records=g[name]["verdicts"]
        gap=min(t["gap"] for t in records)
        need(len(records)==10 and all(t["excluded"]==76 for t in records),"Unresolved seed")
        for x in (1,(gap-1)//2):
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
    for stem in ("disks269","grade269"):
        subprocess.run([sys.executable,"-B",stem+".py","--check"],cwd=HERE,check=True)
    return load("disks269.json"),load("grade269.json")


def seal(replayed,mechanisms,direct,connection):
    d,g=replayed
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
    first=issue(0,dict(levels=(len(d["rows"]),76),noise=(g["infinite"]["noise"],2),
                       paid=(d["remaining_infinite"],1067864345),
                       original=(g["finite"]["verdicts"][7]["excluded"],76)),
                sources={"../one_digit/"+k:v for k,v in pins(*SOURCE).items()},
                proof=direct,scope="Integer contrast arithmetic. Spatial and analytic bounds are separate.")
    c=g["controls"]
    second=issue(1,dict(transfers=(len(connection),4),observed=(c["correct"],76),
                        kept=(c["matched"],76),unique=(c["unique"],44),
                        shifted=(c["shifted_rejected"],75),wrong=(c["wrong_kept"],63),
                        gap=(min(v["gap"] for v in g["infinite"]["verdicts"]),78370831397)),
                 first["receipt"]["receipt_hash"],transfers=connection,
                 scope="Charge a strict gap on fixed tick intervals. Disk enclosures replayed in Python.")
    return first,second


if __name__=="__main__":
    create=mode()
    before=pins(*SOURCE)
    r=verify_pair(ROOT,NAMES,FILES,proof=theorem,bridge=chain,replay=replay,
                  seal=seal,encode=encoded,create=create)
    need(before==pins(*SOURCE) and r["evidence_custody"]["resolved_upstream"]==1,"Custody")
    print("Six Lean lemmas. Two linked receipts. Four exact transfers.")
