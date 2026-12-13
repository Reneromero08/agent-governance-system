"""Bind the two error equations to each frozen correction on both catalogue grids.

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
from band202 import check, require
from score198 import align
from verify188 import KERNEL
import formalgen as fg

IDS = ("maass_monitor_errors", "maass_monitor_losses")
FILES = tuple(HERE/(k+".mechanism.json") for k in IDS)
PROOFS = [f"{k}:Monitor.{t}" for k, t in zip(IDS, ("errors", "squares"), strict=True)]


def pipeline(mechanisms):
    require(Path(fg.__file__).resolve().parent == LAB/"FORMALGEN/formalgen", "Wrong package")
    require(tuple(m.mechanism_id for m in mechanisms) == IDS, "Unexpected pair")
    pipe = fg.FormalGenPipeline()
    for m in mechanisms:
        require(m.source_ref == "THOUGHT/LAB/"+str((HERE.parent/"one_digit/Monitor.lean").relative_to(LAB)),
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
    e = src["outer47"]-src["grid47"]
    d = src["delta47"]
    mid = dict(baseerr=e, minuserr=e-d, pluserr=e+d)
    return mid, dict(basems=e*e, minusms=e*e-2*e*d+d*d, plusms=e*e+2*e*d+d*d)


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
    forms = align(check("catalogue.json")["forms"], check("eleven.json")["packets"], 11)
    bank = check("predictions.json")["details"]
    for i, (f, d) in enumerate(zip(forms, bank, strict=True)):
        est = d["estimates"]
        for side in ("second", "first"):
            raw, shift = Q(est["values"]["outer"][3]), Q(est["shift"][3])
            require([float(raw-shift), float(raw+shift)] ==
                    [est["values"][k][3] for k in ("monitor", "reverse")], "Forecast drift")
            yield i, f["index"], side, dict(outer47=raw, grid47=Q(f[side][46]), delta47=shift)


def bridge(mechanisms):
    pipe = pipeline(mechanisms)
    rows = []
    for i, idx, side, src in inputs():
        if not rows:
            mid, dst = expected(src)
            for m, x, y in zip(mechanisms, (src, mid), (mid, dst), strict=True):
                obj = m.object_map()
                require(dict(obj[m.entry_object].witness) == x and dict(obj[m.exit_object].witness) == y,
                        "Default witness differs from first primary case")
            invalid = pipe.certify_chain(IDS, initial_state=wire(dict(src, outer47=Q(17))))
            require(not invalid["certified"] and invalid.get("computed_output") is None, "Out of domain")
        rows.append(dict(packet=i, index=idx, grid=side, inputs=wire(src), **exercise(pipe, src)))
        if len(rows)%10 == 0:
            print("Verified", len(rows), "equation witnesses", flush=True)
    require(len({row["bound_sha256"] for row in rows}) == len({tuple(row["inputs"].values()) for row in rows}),
            "Witnesses do not bind distinct inputs")
    return dict(rows=rows, proofs=PROOFS, out_of_bounds_rejected=True,
                scope="Exact errors and squares before final float rounding on two numerical grids.")
