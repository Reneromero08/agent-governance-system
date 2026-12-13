"""Check the exact score transfer at every measured extremum using the installed Lab engine.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
DATA = HERE.parent/"one_digit"
sys.path.insert(0, str(DATA))
from band210 import check, require
from choose210 import LENGTHS
from game210 import read_lower, signature
from verify188 import KERNEL
import formalgen as fg

NAMES = ("span", "pivot")
IDS = tuple("maass_probe_"+k for k in NAMES)
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = [f"{name}:ProbeGame.{tag}" for name, tag in zip(IDS, NAMES, strict=True)]


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == LAB/"FORMALGEN/formalgen", "Different FormalGen library")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Different mechanism order")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((DATA/"ProbeGame.lean").relative_to(LAB)), "Wrong source")
        rec = pipe.register_mechanism(m)
        c = rec.lean_certification
        require(rec.accepted and c["status"] == c["point_status"] == KERNEL
                and c["scope"] == "equation_witness" and c["evaluated_laws"] == [m.mechanism_id]
                and not (c["opaque_laws"] or c["unresolved_conditions"]), "Failed record equations")
    return pipe


def wire(v):
    return {k: str(x) for k, x in v.items()}


def execute(pipe, a, b):
    require(0 <= a <= b, "Inverted extrema")
    src = dict(blind=a, informed=b)
    mid = dict(total=a+b, gap=b-a)
    dst = dict(pivotValue=(a+b)/2, radius=(b-a)/2)
    r = pipe.certify_chain(IDS, initial_state=wire(src))
    require(r["certified"] and r["scope"] == "equation_witness" and r["equation_witness_verified"]
            and r["evaluated_laws"] == list(IDS) and r["lean"]["status"] == r["point"]["status"] == KERNEL
            and not (r["opaque_laws"] or r["unresolved_conditions"] or r["receipt_errors"]
                     or r.get("model_conflicts") or r["opaque_steps"]), (r.get("reason"), r.get("point")))
    chain = r["chain_proof"]
    require(not chain["interface_steps"] and chain["reused_proof_ids"] == PROOFS
            and chain["exact_states"] == list(map(wire, (src, mid, mid, dst)))
            and chain["exact_transfers"] == [{"d:"+k: str(v) for k, v in mid.items()}]
            and r["computed_output"] == wire(dst), "Transfer or final result mismatch")
    return dict(inputs=wire(src), output=r["computed_output"], point_sha256=r["point"]["certificate_sha256"],
                bound_sha256=r["bound_certificate_sha256"], receipt_hash=r["canonical_receipt"]["receipt_hash"])


def controls(pipe):
    # A synthetic crossing and a tie, followed by an inverted interval and an out-of-domain entry.
    for a, b in ((Q(1, 4), Q(9, 4)), (Q(1), Q(1))):
        z = execute(pipe, a, b)
        require(Q(z["output"]["radius"]) == (b-a)/2, "Test value mismatch")
    for bad in (dict(blind=2, informed=1), dict(blind=-1, informed=0)):
        rejected = pipe.certify_chain(IDS, initial_state=bad)
        require(not rejected["certified"] and rejected.get("computed_output") is None, "Domain bypass")


def bridge(mechanisms):
    pipe = pipeline(mechanisms)
    controls(pipe)
    rows = []
    for j, (item, rec, decision) in enumerate(zip(check("proof.json")["rows"], check("gas_gap.json")["rows"],
                                                  check("decisions.json")["rows"], strict=True)):
        h = signature(read_lower(rec, LENGTHS))
        require(h == item["lower"] == decision["game"] and item["index"] == rec["index"] == decision["index"]
                and j == item["packet"] == decision["packet"], "Different table")
        v = execute(pipe, Q(h["a"]), Q(h["b"]))
        require(v["output"] == dict(pivotValue=h["pivot"], radius=h["radius"]), "Incorrect radius")
        rows.append(dict(packet=j, index=rec["index"], **v))
        if len(rows)%8 == 0:
            print("Verified", len(rows), "score tables", flush=True)
    require(len({r["bound_sha256"] for r in rows}) == len({tuple(r["inputs"].values()) for r in rows}),
            "Point binding")
    return dict(rows=rows, proofs=PROOFS, checked_tie=True, checked_negative=True, checked_reversal=True,
                scope="Exact point checks at max-min and min-max values of the certified lower score tables.")
