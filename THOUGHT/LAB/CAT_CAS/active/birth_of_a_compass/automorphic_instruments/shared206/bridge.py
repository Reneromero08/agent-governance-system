"""Check exact support cuts, their attainability and the computed center and radius.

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
from band206 import check, require
from pairbox206 import FLOORS
from verify188 import KERNEL
import formalgen as fg

IDS = ("maass_shared_cut", "maass_shared_center")
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = [f"{k}:Shared.{t}" for k, t in zip(IDS, ("interval", "midpoint"), strict=True)]


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == LAB/"FORMALGEN/formalgen", "Wrong package")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Unexpected pair")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((HERE.parent/"one_digit/Shared.lean").relative_to(LAB)),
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
    x, y = src["obsA"], src["obsB"]
    low = src["leftSlope"]*x-src["leftSlope"]*y-src["leftSupport"]
    high = src["rightSlope"]*x-src["rightSlope"]*y+src["rightSupport"]
    return (dict(base=x, low=low, high=high),
            dict(center=((x-high)+(x-low))/2, radius=((x-low)-(x-high))/2))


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


def sources(second):
    a, b = second["A"], second["B"]
    x, y = Q(a["raw"][8]), Q(b["raw"][8])
    def response(method):
        v = list(map(Q, method["response"]))
        require(len(v) == 51, "Noise dimension")
        return v[:16]+[z*Q(3, 1000) for z in v[16:]]

    s, t = response(a), response(b)
    q = second["intervals"]["primary"]
    require(FLOORS["primary"] == Q(3, 1000) and Q(q["delta"]) == x-y, "Measurement drift")
    if q["decision"] == "inconsistent":
        require(abs(x-y) > sum(abs(u-v) for u, v in zip(s, t, strict=True)), "Spurious rejection")
        return None
    src = dict(obsA=x, obsB=y)
    for j, name in (("left", "lower"), ("right", "upper")):
        item = q[name]
        world = list(map(Q, item["world"]))
        require(all(abs(z) <= 1 for z in world), "Outside unit box")
        u = sum(k*z for k, z in zip(s, world, strict=True))
        v = sum(k*z for k, z in zip(t, world, strict=True))
        require(u == Q(item["error"]) and x-u == y-v, "Unattained endpoint")
        lam = Q(item["multiplier"])
        radius = sum(abs((1-lam)*f+lam*g) for f, g in zip(s, t, strict=True))
        require(radius == Q(item["support"]), "Support drift")
        src[j+"Slope"], src[j+"Support"] = lam, radius
    mid, dst = expected(src)
    require((mid["low"], mid["high"]) == tuple(Q(q[k]["error"]) for k in ("lower", "upper"))
            and dst["radius"] >= 0 and dst["center"] == Q(q["midpoint"]), "Endpoint discrepancy")
    return src


def inputs():
    for i, d in enumerate(check("predictions.json")["details"]):
        if d["estimates"] is not None:
            src = sources(d["estimates"]["second"])
            if src:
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
            for bad in (dict(src, obsA=17), dict(src, leftSupport=-1)):
                invalid = pipe.certify_chain(IDS, initial_state=wire(bad))
                require(not invalid["certified"] and invalid.get("computed_output") is None, "Domain bypass")
        rows.append(dict(packet=i, inputs=wire(src), **exercise(pipe, src)))
        if len(rows)%8 == 0:
            print("Verified", len(rows), "intervals", flush=True)
    require(len({row["bound_sha256"] for row in rows}) == len({tuple(row["inputs"].values()) for row in rows}),
            "Input binding")
    return dict(rows=rows, proofs=PROOFS, out_of_bounds_rejected=True,
                scope="Exact conditional endpoints, centers and radii for saved responses. No coverage guarantee.")
