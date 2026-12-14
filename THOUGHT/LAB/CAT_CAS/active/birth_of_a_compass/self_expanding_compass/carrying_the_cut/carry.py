"""Recover both instructions, run on public wiring and seal all residual families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
import sys

from wiring import (ROOT,PARENT,GRAPH_PIN,WEIGHTS,RECEIPT,queries,graph,
                    extract,translate,pinned,require)
from exchange import controls,parity,run
from family import Family
from policy_memory import reopen
from depth_model import digest,ident,envelope,transition,open_record
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "3c94c8cf37da116578819ebdc721df355a88366a72e05717b7dc959fef1dcd44"
KIND = "compass.closed_cut_family.v1"
SOURCES = ("PROTOCOL.md","wiring.py","exchange.py","family.py","carry.py",
           "Residual.lean","../joint_capacity/path_rules.py")


def lock():
    src = pinned(ROOT/"Residual.lean",PROOF).decode()
    frozen,key = extract_locked_skeleton(src)
    require(frozen.count("PROOF_SLOT:")==3 and verify_repair_preserves_lock(frozen,src)[0],
            "Altered statements")
    result = certify_lean_source(src,original_locked_source=frozen)
    reports = [f"'Residual.{t}' depends on axioms: [propext, Quot.sound]" for t in ("zero","entire")]
    reports.append("'Residual.restrict' does not depend on any axioms")
    require(result.passed and result.certificate_sha256==PROOF and result.lock_sha256==key and
            result.status=="lean_kernel_verified" and result.compiler_output.splitlines()==reports,
            "Unverified "+result.compiler_output[:250])
    return dict(proof=PROOF,lock=key,status=result.status,reports=reports)


def save(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    require(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)


def carry(i,key,sites,codes):
    g = graph(*key)
    jobs,legs = translate(g,sites)
    fixed,internal,_,_ = legs
    prior,first,short,_,_ = run(jobs,codes[0])
    full,again,long,stalled,calls = run(jobs,codes[1])
    require(first==again,"Different start")
    scarce,restart = controls(jobs,first,calls,310005+i)
    reachable = set(stalled)
    bound = len(stalled)+len({v for j,row in enumerate(jobs) if j not in reachable for v in row})
    signed = extract(legs,full)
    limits = Family(g,sites,signed).condition()
    return dict(query=i,flow=signed,pins=None if limits is None else list(map(hex,limits)),
                counts=[first,scarce,restart,len(prior),len(full)],attempts=calls+1,
                hops=[short,long],bound=bound,base=[len(internal),len(fixed)])


def seal(body):
    return envelope(KIND,body,[transition({},body,"carry_implications",0)],
                    "intersect with additional pins and keep every closed source side")


def main(mode):
    require(mode in ("record","check"),"Bad mode")
    pinned(PARENT/"scores.json",RECEIPT)
    native,codes = reopen(1,WEIGHTS)
    require(len(codes)==2,"Incomplete inheritance")
    proof = lock()
    tests = parity(codes)
    grid = queries()
    rows = []
    for i,(key,sites) in enumerate(grid):
        rows.append(carry(i,key,sites,codes))
        if (i+1)%1000==0:
            print("carried",i+1,flush=True)
    body = dict(native=native["native"],ancestor=WEIGHTS,receipt=RECEIPT,codes=codes,
                graphs=GRAPH_PIN,grid=ident(list(grid)),parity=tests,proof=proof,
                sources={f:digest((ROOT/f).read_bytes()) for f in SOURCES},rows=rows)
    raw = seal(body)
    require(open_record(raw,digest(raw),KIND)==body,"Record mismatch")
    save("families.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
