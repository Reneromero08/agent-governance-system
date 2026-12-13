"""Bind the two nominal variance equations to each chosen and independent design.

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
from band204 import check, require
from shape204 import CHOICES
from verify188 import KERNEL
import formalgen as fg

IDS = ("maass_profile_gram", "maass_profile_inverse")
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = [f"{k}:Profile.{t}" for k, t in zip(IDS, ("gram", "variance"), strict=True)]
SCALE = 2**40
METHODS = ("worst", "independent")


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == LAB/"FORMALGEN/formalgen", "Wrong package")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Unexpected pair")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((HERE.parent/"one_digit/Profile.lean").relative_to(LAB)),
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
    a, b, c = (src[k] for k in ("aa", "bb", "cc"))
    # Compute the references by eliminating the other column first.
    l = a-c*c/b
    r = b-c*c/a
    require(min(a, b, l, r) > 0, "Nonpositive Gram")
    return (dict(left=a, right=b, product=a*b, determinant=b*l),
            dict(var59=1/l, var61=1/r, penalty=a/l))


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
    plans = check("plans.json")
    for i, t in zip(plans["active"], plans["rows"], strict=True):
        for k in METHODS:
            pair = tuple(t["selected"][k])
            row = t["table"][CHOICES.index(pair)]
            yield i, k, list(pair), dict(zip(("aa", "cc", "bb"), (Q(v)/SCALE for v in row[:3]), strict=True))


def bridge(mechanisms):
    pipe = pipeline(mechanisms)
    rows = []
    for i, k, pair, src in inputs():
        if not rows:
            mid, dst = expected(src)
            for m, x, y in zip(mechanisms, (src, mid), (mid, dst), strict=True):
                obj = m.object_map()
                require(dict(obj[m.entry_object].witness) == x and dict(obj[m.exit_object].witness) == y,
                        "Default witness differs from first primary case")
            for bad in (dict(aa=1, cc=1, bb=1), dict(src, aa=17)):
                invalid = pipe.certify_chain(IDS, initial_state=wire(bad))
                require(not invalid["certified"] and invalid.get("computed_output") is None,
                        "Singular or out of domain")
        rows.append(dict(packet=i, rule=k, offsets=pair, inputs=wire(src), **exercise(pipe, src)))
        if len(rows)%10 == 0:
            print("Verified", len(rows), "equation witnesses", flush=True)
    require(len({row["bound_sha256"] for row in rows}) == len({tuple(row["inputs"].values()) for row in rows}),
            "Witnesses do not bind distinct inputs")
    return dict(rows=rows, proofs=PROOFS, singular_rejected=True, out_of_bounds_rejected=True, scale=SCALE,
                scope="Exact nominal variances on frozen binary64 Gram entries scaled by 2^-40.")
