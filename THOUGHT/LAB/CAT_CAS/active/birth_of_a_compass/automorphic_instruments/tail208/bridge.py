"""Replay the separation of two weights and the attaining error vectors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certify.py --check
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
sys.path.insert(0, str(HERE.parent/"one_digit"))
from band208 import check, require
from pairbox206 import dot
from missing208 import composites, norm, recover, unpack
from verify188 import KERNEL
import formalgen as fg

IDS = ("maass_tail_contrast", "maass_tail_solve")
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = [f"{k}:Tail.{t}" for k, t in zip(IDS, ("contrast", "solve"), strict=True)]


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == LAB/"FORMALGEN/formalgen", "Wrong package")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Unexpected pair")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((HERE.parent/"one_digit/Tail.lean").relative_to(LAB)),
                "Wrong theorem source")
        rec = pipe.register_mechanism(m)
        c = rec.lean_certification
        require(rec.accepted and c["status"] == c["point_status"] == KERNEL
                and c["scope"] == "equation_witness" and c["evaluated_laws"] == [m.mechanism_id]
                and not (c["opaque_laws"] or c["unresolved_conditions"]), c)
    return pipe


def wire(v):
    return {k: str(value) for k, value in v.items()}


def expected(src):
    x, y, s, t = (src[k] for k in ("readA", "readB", "gainA", "gainB"))
    d = s-t
    require(d, "Coincident gains")
    a, b = s*y-t*x, x-y
    return dict(numU=a, numV=b, delta=d), dict(weight89=a/d, weight97=b/d)


def exercise(pipe, src):
    mid, dst = expected(src)
    result = pipe.certify_chain(IDS, initial_state=wire(src))
    require(result["certified"] and result["scope"] == "equation_witness"
            and result["equation_witness_verified"] and result["evaluated_laws"] == list(IDS)
            and result["lean"]["status"] == result["point"]["status"] == KERNEL
            and not (result["opaque_laws"] or result["unresolved_conditions"] or result["receipt_errors"]
                     or result.get("model_conflicts") or result["opaque_steps"]),
            (result.get("reason"), result.get("point")))
    chain = result["chain_proof"]
    require(not chain["interface_steps"] and chain["reused_proof_ids"] == PROOFS
            and chain["exact_states"] == list(map(wire, (src, mid, mid, dst)))
            and chain["exact_transfers"] == [{"d:"+k: str(v) for k, v in mid.items()}]
            and result["computed_output"] == wire(dst), "Unverified input, transfer or output")
    return dict(output=result["computed_output"], point_sha256=result["point"]["certificate_sha256"],
                bound_sha256=result["bound_certificate_sha256"],
                receipt_hash=result["canonical_receipt"]["receipt_hash"])


def inputs():
    packets = check("eleven.json")["packets"]
    for i, (packet, d) in enumerate(zip(packets, check("extension.json")["rows"], strict=True)):
        if not d:
            continue
        small, large = (d["fits"][str(k)] for k in (10, 11))
        r = d["repair"]
        require(r == recover(packet, small, large), "Correction drift")
        if not r["valid"]:
            continue
        cells = composites(packet)
        x, a, p, s, left = unpack(small, cells)
        y, b, q, t, right = unpack(large, cells)
        src = dict(readA=x-p, readB=y-q, gainA=s, gainB=t)
        _, dst = expected(src)
        u, v = dst["weight89"], dst["weight97"]
        require(len(a) == len(b) == 57 and len(left) == len(right) == 63, "Noise dimension")
        require(u == Q(r["u"]) and v == Q(r["v"]) and u+s*v == x-p and u+t*v == y-q,
                "Incorrect separation")
        for j, name in enumerate(("89", "97")):
            endpoint = r["extreme"][name]
            z = list(map(Q, endpoint["signs"]))
            eu, ev = map(Q, endpoint["errors"])
            require(len(z) == 63 and all(abs(val) <= 1 for val in z), "Bad witness")
            require(eu+s*ev == dot(left, z) and eu+t*ev == dot(right, z), "Incompatible witness")
            delta = [s*h-t*g if j == 0 else g-h for g, h in zip(left, right, strict=True)]
            require(norm(delta)/abs(s-t) == Q(r["radii"][j]) == (eu, ev)[j], "Endpoint drift")
        yield i, src


def bridge(mechanisms):
    pipe = pipeline(mechanisms)
    rows = []
    for i, src in inputs():
        if not rows:
            mid, dst = expected(src)
            for m, x, y in zip(mechanisms, (src, mid), (mid, dst), strict=True):
                obj = m.object_map()
                require(dict(obj[m.entry_object].witness) == x and dict(obj[m.exit_object].witness) == y,
                        "Default domain example is not the first feasible case")
            for bad in (dict(src, readA=17), dict(src, gainB=src["gainA"])):
                invalid = pipe.certify_chain(IDS, initial_state=wire(bad))
                require(not invalid["certified"] and invalid.get("computed_output") is None, "Domain bypass")
        rows.append(dict(packet=i, inputs=wire(src), **exercise(pipe, src)))
        if len(rows)%8 == 0:
            print("Verified", len(rows), "separations", flush=True)
    require(len({row["bound_sha256"] for row in rows}) == len({tuple(row["inputs"].values()) for row in rows}),
            "Input binding")
    return dict(rows=rows, proofs=PROOFS, out_of_bounds_rejected=True, coincident_rejected=True,
                scope="Two weights from two corrected readings. The support checks are conditional on the model.")
